"""Leakage-safe preprocessing: ColumnTransformer + Pipeline, parametrised by model family.

Every transformer below is *fitted inside* a scikit-learn ``Pipeline``; when
the pipeline is passed to ``cross_validate``/``GridSearchCV`` the imputers,
scalers, encoders, discretisers and selectors are re-fitted on the training
fold only. Outside CV the pipeline is fitted on the training split only.

Families
--------
``linear``          median imputation + StandardScaler | mode imputation + one-hot   (LogReg)
``knn``             as ``linear`` but dense output (distance-based models need comparable scales)
``tree``            median imputation, *no scaling*    | mode imputation + one-hot or ordinal
``nb_gaussian``     as ``linear`` but dense output (GaussianNB does not accept sparse input)
``nb_discrete``     every column binary (BernoulliNB / MultinomialNB / ComplementNB):
                    quantile bins (one-hot) for ordinary numerics; for the zero-inflated
                    capital-gain / capital-loss a zero indicator + quantile bins of the
                    non-zero values; categorical one-hot
``nb_categorical``  the same discretisation as integer codes (CategoricalNB); categorical
                    levels as integer codes with code 0 reserved for levels unseen in training
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from .config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, SEED

FAMILIES = ("linear", "knn", "tree", "nb_gaussian", "nb_discrete", "nb_categorical")
ZERO_INFLATED_FEATURES = ("capital-gain", "capital-loss")

FAMILY_DESCRIPTION = {
    "linear": ("Logistic Regression (and other linear models)",
               "SimpleImputer(median) → StandardScaler",
               "SimpleImputer(most_frequent) → OneHotEncoder(handle_unknown='ignore')"),
    "knn": ("k-Nearest Neighbours",
            "SimpleImputer(median) → StandardScaler (dense)",
            "SimpleImputer(most_frequent) → OneHotEncoder(handle_unknown='ignore') (dense)"),
    "tree": ("Decision Tree, Random Forest, AdaBoost, Gradient Boosting",
             "SimpleImputer(median) (no scaling)",
             "SimpleImputer(most_frequent) → OneHotEncoder(handle_unknown='ignore')"),
    "nb_gaussian": ("Gaussian Naive Bayes",
                    "SimpleImputer(median) → StandardScaler (dense)",
                    "SimpleImputer(most_frequent) → OneHotEncoder(handle_unknown='ignore') (dense)"),
    "nb_discrete": ("Bernoulli / Multinomial / Complement Naive Bayes",
                    "SimpleImputer(median) → KBinsDiscretizer(quantile, one-hot); "
                    "capital-gain/-loss: zero indicator + quantile bins of non-zero values (one-hot)",
                    "SimpleImputer(most_frequent) → OneHotEncoder(handle_unknown='ignore')"),
    "nb_categorical": ("Categorical Naive Bayes",
                       "SimpleImputer(median) → KBinsDiscretizer(quantile, ordinal); "
                       "capital-gain/-loss: code 0 = zero, codes 1..k = quantile bins of non-zero values",
                       "SimpleImputer(most_frequent) → integer codes (0 reserved for unseen levels)"),
}


# ---------------------------------------------------------------------------
# Custom transformers
# ---------------------------------------------------------------------------
class ZeroInflatedBinner(TransformerMixin, BaseEstimator):
    """Discretise zero-inflated, non-negative features.

    Code 0 marks ``x <= 0``; codes ``1..k`` are quantile bins of the strictly
    positive values *seen during fit* (training rows only). Duplicate quantile
    edges (ties) are merged, so ``k <= n_bins``. Values outside the training
    range fall into the first/last positive bin.

    encode : ``"onehot"`` (sparse indicator columns: ``is_zero``, ``bin_1``..``bin_k``)
             or ``"ordinal"`` (one integer code per feature).
    """

    def __init__(self, n_bins: int = 5, encode: str = "onehot", dense: bool = False):
        self.n_bins = n_bins
        self.encode = encode
        self.dense = dense

    def fit(self, X, y=None):
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        self.bin_edges_, self.n_codes_ = [], []
        for j in range(X.shape[1]):
            pos = X[:, j][X[:, j] > 0]
            if pos.size == 0:
                edges = np.array([0.0, np.inf])
            else:
                edges = np.unique(np.quantile(pos, np.linspace(0, 1, self.n_bins + 1)))
                if edges.size == 1:  # a single distinct positive value
                    edges = np.array([edges[0], edges[0]])
            self.bin_edges_.append(edges)
            self.n_codes_.append(1 + max(1, edges.size - 1))
        return self

    def _codes(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        codes = np.zeros(X.shape, dtype=np.int64)
        for j, edges in enumerate(self.bin_edges_):
            k = self.n_codes_[j] - 1
            inner = edges[1:-1]
            pos = X[:, j] > 0
            codes[pos, j] = 1 + np.clip(np.searchsorted(inner, X[pos, j], side="right"), 0, k - 1)
        return codes

    def transform(self, X):
        check_is_fitted(self, "bin_edges_")
        codes = self._codes(X)
        if self.encode == "ordinal":
            return codes.astype(float)
        offsets = np.concatenate([[0], np.cumsum(self.n_codes_)[:-1]])
        rows = np.repeat(np.arange(codes.shape[0]), codes.shape[1])
        cols = (codes + offsets).ravel()
        out = sp.csr_matrix((np.ones(cols.size), (rows, cols)), shape=(codes.shape[0], int(sum(self.n_codes_))))
        return out.toarray() if self.dense else out

    def get_feature_names_out(self, input_features=None):
        names = input_features if input_features is not None else [f"x{j}" for j in range(self.n_features_in_)]
        if self.encode == "ordinal":
            return np.asarray(names, dtype=object)
        out = []
        for name, n_codes in zip(names, self.n_codes_):
            out.append(f"{name}_is_zero")
            out.extend(f"{name}_bin{b}" for b in range(1, n_codes))
        return np.asarray(out, dtype=object)


class UnknownAwareOrdinalEncoder(TransformerMixin, BaseEstimator):
    """Ordinal codes ``1..L`` for the levels seen in fit and ``0`` for unseen levels.

    Reserving code 0 keeps every transformed value inside the range that
    ``CategoricalNB`` learns during fit (a code larger than the training maximum
    would raise an error at prediction time). With Laplace/Lidstone smoothing an
    unseen level receives the smoothed probability of an empty category.
    """

    def fit(self, X, y=None):
        self._enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(X)
        self.categories_ = self._enc.categories_
        self.n_features_in_ = self._enc.n_features_in_
        if hasattr(self._enc, "feature_names_in_"):
            self.feature_names_in_ = self._enc.feature_names_in_
        return self

    def transform(self, X):
        return self._enc.transform(X) + 1.0

    def get_feature_names_out(self, input_features=None):
        return self._enc.get_feature_names_out(input_features)


def _cat_imputer(strategy: str) -> SimpleImputer:
    if strategy == "constant":
        return SimpleImputer(strategy="constant", fill_value="Missing")
    return SimpleImputer(strategy=strategy)


def _kbins(n_bins: int, encode: str) -> KBinsDiscretizer:
    return KBinsDiscretizer(n_bins=n_bins, encode=encode, strategy="quantile",
                            quantile_method="averaged_inverted_cdf", subsample=None, random_state=SEED)


def build_preprocessor(
    family: str = "linear",
    numeric_features: Iterable[str] | None = None,
    categorical_features: Iterable[str] | None = None,
    drop_features: Iterable[str] = (),
    num_impute: str = "median",
    cat_impute: str = "most_frequent",
    scale: bool | None = None,
    cat_encoding: str = "onehot",
    n_bins: int = 5,
    ohe_min_frequency: float | int | None = None,
    dense: bool | None = None,
) -> ColumnTransformer:
    """Return an *unfitted* ``ColumnTransformer`` for the given model family.

    Parameters
    ----------
    family : one of ``FAMILIES``.
    drop_features : columns removed before preprocessing (e.g. ``["fnlwgt"]``).
    num_impute / cat_impute : ``SimpleImputer`` strategies; ``cat_impute="constant"``
        creates an explicit ``"Missing"`` category instead of the mode.
    scale : override the family default (scaling is on for linear/knn/nb_gaussian).
    cat_encoding : ``"onehot"`` (default) or ``"ordinal"`` (only sensible for trees).
    n_bins : number of quantile bins for ``nb_discrete`` / ``nb_categorical``.
    ohe_min_frequency : passed to ``OneHotEncoder(min_frequency=...)`` to pool rare levels.
    dense : force dense output (default: dense for ``knn`` and ``nb_gaussian``).
    """
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; choose from {FAMILIES}")
    drop = set(drop_features)
    num = [c for c in (numeric_features or NUMERIC_FEATURES) if c not in drop]
    cat = [c for c in (categorical_features or CATEGORICAL_FEATURES) if c not in drop]
    if scale is None:
        scale = family in ("linear", "knn", "nb_gaussian")
    if dense is None:
        dense = family in ("knn", "nb_gaussian", "nb_categorical")

    transformers = []
    discrete = family in ("nb_discrete", "nb_categorical")

    # ---- numeric branch(es) ----
    if discrete:
        ordinal = family == "nb_categorical"
        zi = [c for c in num if c in ZERO_INFLATED_FEATURES]
        regular = [c for c in num if c not in ZERO_INFLATED_FEATURES]
        kb_encode = "ordinal" if ordinal else ("onehot-dense" if dense else "onehot")
        transformers.append(("num", Pipeline([
            ("impute", SimpleImputer(strategy=num_impute)),
            ("bin", _kbins(n_bins, kb_encode))]), regular))
        if zi:
            transformers.append(("num_zi", Pipeline([
                ("impute", SimpleImputer(strategy=num_impute)),
                ("bin", ZeroInflatedBinner(n_bins=n_bins, encode="ordinal" if ordinal else "onehot",
                                           dense=dense))]), zi))
    else:
        num_steps = [("impute", SimpleImputer(strategy=num_impute))]
        if scale:
            num_steps.append(("scale", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), num))

    # ---- categorical branch ----
    cat_steps = [("impute", _cat_imputer(cat_impute))]
    if family == "nb_categorical":
        cat_steps.append(("encode", UnknownAwareOrdinalEncoder()))
    elif cat_encoding == "ordinal":
        cat_steps.append(("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)))
    else:
        cat_steps.append(("encode", OneHotEncoder(
            handle_unknown="infrequent_if_exist" if ohe_min_frequency else "ignore",
            min_frequency=ohe_min_frequency,
            sparse_output=not dense)))
    transformers.append(("cat", Pipeline(cat_steps), cat))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0 if dense else 0.3,
        verbose_feature_names_out=True,
    )


def make_model_pipeline(family: str, estimator, selector=None, **prep_kwargs) -> Pipeline:
    """``Pipeline([preprocess, (select), model])`` – the unit that is cross-validated."""
    steps = [("preprocess", build_preprocessor(family, **prep_kwargs))]
    if selector is not None:
        steps.append(("select", selector))
    steps.append(("model", estimator))
    return Pipeline(steps)
