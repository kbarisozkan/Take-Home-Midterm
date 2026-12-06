"""Q1c – Leakage-safe preprocessing pipelines per model family.

Every variant from ``src.preprocessing`` is fitted on the *training split only*
and applied to the validation split. The module records:
  q1c_pipeline_variants      steps, output dimensionality and representation per family
  q1c_transform_matrix       which transformation is applied in which family (configuration)
  q1c_unseen_categories      validation categories never seen in training (handled by
                             OneHotEncoder(handle_unknown='ignore'))
  q1c_fit_checks             checks that fitted statistics come from the training split only
The test split is not touched here.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB, CategoricalNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from .config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, SEED
from .preprocessing import FAMILIES, FAMILY_DESCRIPTION, build_preprocessor, make_model_pipeline
from .splits import get_split_data
from .utils import save_table

SMOKE_MODELS = {
    "linear": lambda: LogisticRegression(max_iter=2000, random_state=SEED),
    "knn": lambda: KNeighborsClassifier(n_neighbors=15),
    "tree": lambda: DecisionTreeClassifier(max_depth=8, random_state=SEED),
    "nb_gaussian": lambda: GaussianNB(),
    "nb_discrete": lambda: BernoulliNB(),
    "nb_categorical": lambda: CategoricalNB(),
}


def discrete_bins_table(Xtr: pd.DataFrame, n_bins: int = 5) -> pd.DataFrame:
    """Learned bins of the discrete NB representation (training split only)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Bins whose width are too small")
        prep = build_preprocessor("nb_categorical", n_bins=n_bins).fit(Xtr)
    rows = []
    for name, pipe, cols in prep.transformers_:
        if not name.startswith("num"):
            continue
        binner = pipe.named_steps["bin"]
        codes = pipe.transform(Xtr[cols]).astype(int)
        for j, col in enumerate(cols):
            counts = np.bincount(codes[:, j])
            if name == "num_zi":
                method = "zero indicator + quantile bins of non-zero values"
                n_eff = binner.n_codes_[j] - 1
                edges = binner.bin_edges_[j]
                edge_txt = "0 | " + ", ".join(f"{e:g}" for e in edges)
            else:
                method = "quantile bins (KBinsDiscretizer)"
                n_eff = int(binner.n_bins_[j])
                edge_txt = ", ".join(f"{e:g}" for e in binner.bin_edges_[j])
            rows.append({"Numeric feature": col, "Method": method, "Requested bins": n_bins,
                         "Effective bins (excl. zero code)": n_eff,
                         "Bin edges (training split)": edge_txt,
                         "Training rows per code": ", ".join(str(int(v)) for v in counts)})
    return pd.DataFrame(rows)


def variants_table(Xtr, ytr, Xva) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Zero-inflated capital-gain/-loss make quantile bins collapse (documented in q1c_nb_discrete_bins)
    warnings.filterwarnings("ignore", message="Bins whose width are too small")
    rows, checks = [], []
    for fam in FAMILIES:
        models, num_steps, cat_steps = FAMILY_DESCRIPTION[fam]
        prep = build_preprocessor(fam)
        t0 = time.perf_counter()
        Ztr = prep.fit_transform(Xtr)
        fit_s = time.perf_counter() - t0
        Zva = prep.transform(Xva)
        # end-to-end smoke test: preprocessing + a default model of this family
        pipe = make_model_pipeline(fam, SMOKE_MODELS[fam]())
        t0 = time.perf_counter()
        pipe.fit(Xtr, ytr)
        pipe.predict(Xva)
        smoke_s = time.perf_counter() - t0
        rows.append({
            "Family": fam,
            "Intended models": models,
            "Numeric branch": num_steps,
            "Categorical branch": cat_steps,
            "Output columns": Ztr.shape[1],
            "Representation": "sparse" if sp.issparse(Ztr) else "dense",
            "Fit time train (s)": round(fit_s, 3),
            "Smoke test fit+predict (s)": round(smoke_s, 3),
        })
        assert Zva.shape[1] == Ztr.shape[1]

        # ---- checks that statistics are learned from the training split only ----
        for name, num_pipe, cols in prep.transformers_:
            if not name.startswith("num"):
                continue
            imp = num_pipe.named_steps["impute"]
            checks.append({"Family": fam, "Check": f"[{name}] numeric imputer medians == training-split medians",
                           "Max |difference|": float(np.max(np.abs(imp.statistics_ - Xtr[cols].median().to_numpy())))})
            if "scale" in num_pipe.named_steps:
                sc = num_pipe.named_steps["scale"]
                checks.append({"Family": fam, "Check": "scaler mean == training-split mean",
                               "Max |difference|": float(np.max(np.abs(sc.mean_ - Xtr[cols].mean().to_numpy())))})
                ztr_num = np.asarray(num_pipe.transform(Xtr[cols]))
                zva_num = np.asarray(num_pipe.transform(Xva[cols]))
                checks.append({"Family": fam, "Check": "scaled numeric columns: max |mean| on train (≈0 expected)",
                               "Max |difference|": float(np.max(np.abs(ztr_num.mean(axis=0))))})
                checks.append({"Family": fam, "Check": "scaled numeric columns: max |mean| on validation (not forced to 0)",
                               "Max |difference|": float(np.max(np.abs(zva_num.mean(axis=0))))})
        cat_pipe = prep.named_transformers_["cat"]
        enc = cat_pipe.named_steps["encode"]
        n_train_levels = sum(Xtr[c].nunique() for c in CATEGORICAL_FEATURES)
        checks.append({"Family": fam, "Check": "encoder categories == observed training levels (count difference)",
                       "Max |difference|": float(abs(sum(len(c) for c in enc.categories_) - n_train_levels))})
    return pd.DataFrame(rows), pd.DataFrame(checks)


def transform_matrix() -> pd.DataFrame:
    rows = []
    for fam in FAMILIES:
        prep = build_preprocessor(fam)
        steps = {name: dict(pipe.steps) for name, pipe, _ in prep.transformers}
        num_steps = steps["num"]
        if "bin" in num_steps:
            enc = "ordinal codes" if fam == "nb_categorical" else "one-hot"
            disc = (f"quantile bins (5), {enc}; capital-gain/-loss: zero vs. non-zero + "
                    f"quantile bins of non-zero values, {enc}")
        else:
            disc = "none"
        cat_enc = steps["cat"]["encode"]
        cat_desc = ("integer codes, 0 = unseen level" if fam == "nb_categorical"
                    else f"{type(cat_enc).__name__}(handle_unknown='{getattr(cat_enc, 'handle_unknown', '')}')")
        rows.append({
            "Family": fam,
            "Numeric imputation": "median",
            "Numeric scaling": "StandardScaler" if "scale" in num_steps else "none",
            "Numeric discretisation": disc,
            "Categorical imputation": "most frequent",
            "Categorical encoding": cat_desc,
            "Output": "sparse" if prep.sparse_threshold > 0 else "dense",
        })
    return pd.DataFrame(rows)

def unseen_categories(Xtr, Xva) -> pd.DataFrame:
    rows = []
    for c in CATEGORICAL_FEATURES:
        tr_levels = set(Xtr[c].dropna().unique())
        va = Xva[c].dropna()
        unseen = sorted(set(va.unique()) - tr_levels)
        rows.append({"Feature": c, "Train levels": len(tr_levels), "Validation levels": va.nunique(),
                     "Unseen levels in validation": len(unseen),
                     "Validation rows affected": int(va.isin(unseen).sum()),
                     "Unseen level names": ", ".join(unseen) if unseen else "--"})
    return pd.DataFrame(rows)


def run() -> dict:
    data = get_split_data()
    (Xtr, ytr), (Xva, _yva) = data["train"], data["val"]
    variants, checks = variants_table(Xtr, ytr, Xva)
    save_table(variants, "q1c_pipeline_variants",
               "Q1c preprocessing variants (ColumnTransformer inside a Pipeline), fitted on the training split only.",
               col_format="lp{0.16\\linewidth}p{0.17\\linewidth}p{0.2\\linewidth}rlrr", float_fmt="{:.3f}")
    tm = transform_matrix()
    save_table(tm, "q1c_transform_matrix", "Q1c transformations applied in each model-family variant.",
               col_format="l" * 7)
    un = unseen_categories(Xtr, Xva)
    save_table(un, "q1c_unseen_categories",
               "Q1c categorical levels present in the validation split but absent from the training split.",
               col_format="lrrrrp{0.25\\linewidth}")
    save_table(checks, "q1c_fit_checks", "Q1c checks that fitted preprocessing statistics come from the training split.",
               col_format="lp{0.55\\linewidth}r", float_fmt="{:.3g}")
    bins = discrete_bins_table(Xtr)
    save_table(bins, "q1c_nb_discrete_bins",
               "Q1c discretisation learned on the training split for the nb\\_discrete / nb\\_categorical variants "
               "(capital-gain/-loss: code 0 = zero, codes 1..k = quantile bins of the non-zero training values).",
               col_format="lp{0.2\\linewidth}rrp{0.27\\linewidth}p{0.2\\linewidth}")
    return {"variants": variants, "unseen": un, "checks": checks, "matrix": tm, "nb_bins": bins}


if __name__ == "__main__":
    out = run()
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        for k, v in out.items():
            print(f"\n== {k} ==\n{v}")
