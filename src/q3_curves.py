"""Q3c – Complexity and learning curves (train vs. CV vs. validation RMSE, USD).

  (1) OLS on polynomial features, degree 1–4 (StandardScaler → PolynomialFeatures → StandardScaler → OLS)
  (2) DecisionTreeRegressor, max_depth 1–25 (min_samples_leaf = 1, all other settings default)
  (3) Random forest with the CV-selected hyperparameters: learning curve over training-set size
CV = the saved 5-fold KFold of the Q3 training split; validation = model refitted on
the full training split. Outputs: q3c_complexity_curves (CSV + LaTeX), figure q3c_complexity_curves.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import learning_curve, validation_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from .config import SEED, TABLES_DIR
from .plotting import SERIES, TEXT_SECONDARY, apply_style, plt, save_figure
from .q3_data import USD_PER_UNIT, load_cv, load_q3
from .q3_models import N_JOBS, build_model, metrics_usd
from .utils import save_table

DEGREES = [1, 2, 3, 4]
DEPTHS = list(range(1, 26))
TRAIN_SIZES = np.linspace(0.1, 1.0, 8)


def _poly(d):
    return Pipeline([("scale", StandardScaler()), ("poly", PolynomialFeatures(d, include_bias=False)),
                     ("scale2", StandardScaler()), ("model", LinearRegression())])


def _curve(estimator, param_name, values, Xtr, ytr, Xva, yva, cv, make):
    tr, te = validation_curve(estimator, Xtr, ytr, param_name=param_name, param_range=values, cv=cv,
                              scoring="neg_root_mean_squared_error", n_jobs=N_JOBS)
    rows = []
    for k, v in enumerate(values):
        val_rmse = metrics_usd(yva, make(v).fit(Xtr, ytr).predict(Xva))["RMSE"]
        rows.append({"value": v, "train_rmse": -tr[k].mean() * USD_PER_UNIT, "train_rmse_sd": tr[k].std() * USD_PER_UNIT,
                     "cv_rmse": -te[k].mean() * USD_PER_UNIT, "cv_rmse_sd": te[k].std() * USD_PER_UNIT,
                     "val_rmse": val_rmse})
    return pd.DataFrame(rows)


def run(configs: dict) -> dict:
    data = load_q3()
    Xtr, ytr = data["train"]
    Xva, yva = data["val"]
    cv = load_cv()

    poly = _curve(_poly(1), "poly__degree", DEGREES, Xtr, ytr, Xva, yva, cv, _poly)
    poly["n_features"] = [PolynomialFeatures(d, include_bias=False).fit(Xtr).n_output_features_ for d in DEGREES]
    tree_est = DecisionTreeRegressor(random_state=SEED)
    tree = _curve(Pipeline([("model", tree_est)]), "model__max_depth", DEPTHS, Xtr, ytr, Xva, yva, cv,
                  lambda d: Pipeline([("model", DecisionTreeRegressor(max_depth=d, random_state=SEED))]))

    rf = build_model("rf", configs["rf"]["params"])
    sizes, tr, te = learning_curve(rf, Xtr, ytr, train_sizes=TRAIN_SIZES, cv=cv,
                                   scoring="neg_root_mean_squared_error", n_jobs=N_JOBS, shuffle=False)
    lc = pd.DataFrame({"value": sizes, "train_rmse": -tr.mean(axis=1) * USD_PER_UNIT,
                       "train_rmse_sd": tr.std(axis=1) * USD_PER_UNIT, "cv_rmse": -te.mean(axis=1) * USD_PER_UNIT,
                       "cv_rmse_sd": te.std(axis=1) * USD_PER_UNIT})
    lc["val_rmse"] = np.nan
    lc.loc[lc.index[-1], "val_rmse"] = configs["rf"]["validation"]["RMSE"]  # refit on full training split

    long = pd.concat([poly.assign(curve="OLS polynomial degree"), tree.assign(curve="tree max_depth"),
                      lc.assign(curve="RF training-set size (rows)")], ignore_index=True)
    long.to_csv(TABLES_DIR / "q3c_complexity_curves_full.csv", index=False)
    tbl = long[long["curve"] != "tree max_depth"].copy()
    tbl = pd.concat([tbl, long[(long["curve"] == "tree max_depth") & long["value"].isin([1, 2, 4, 6, 8, 10, 12, 15, 20, 25])]])
    tbl = tbl[["curve", "value", "train_rmse", "cv_rmse", "cv_rmse_sd", "val_rmse"]].rename(columns={
        "curve": "Curve", "value": "Setting", "train_rmse": "Train RMSE (USD)", "cv_rmse": "CV RMSE (USD)",
        "cv_rmse_sd": "CV RMSE SD (USD)", "val_rmse": "Validation RMSE (USD)"})
    tbl["Setting"] = tbl["Setting"].map(lambda v: f"{v:g}")
    save_table(tbl, "q3c_complexity_curves",
               "Q3c train, 5-fold CV and validation RMSE (USD) along the complexity curves (tree: selected depths; "
               "all depths in q3c_complexity_curves_full.csv). Train RMSE = mean over the CV training folds.",
               col_format="llrrrr", float_fmt="{:,.0f}")
    plot(poly, tree, lc)
    return {"poly": poly, "tree": tree, "rf_learning": lc}


def plot(poly, tree, lc):
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    panels = [(axes[0], poly, "polynomial degree (OLS)", "OLS + polynomial features", True),
              (axes[1], tree, "max_depth", "Decision tree (min_samples_leaf=1)", False),
              (axes[2], lc, "training rows", "Random forest learning curve (CV-selected params)", False)]
    for ax, df, xlabel, title, logy in panels:
        ax.plot(df["value"], df["train_rmse"], color=SERIES[0], marker="o", markersize=4, label="train")
        ax.fill_between(df["value"], df["cv_rmse"] - df["cv_rmse_sd"], df["cv_rmse"] + df["cv_rmse_sd"],
                        color=SERIES[1], alpha=0.15, linewidth=0)
        ax.plot(df["value"], df["cv_rmse"], color=SERIES[1], marker="o", markersize=4, label="5-fold CV (± SD)")
        v = df.dropna(subset=["val_rmse"])
        ax.plot(v["value"], v["val_rmse"], color=SERIES[2], marker="s", markersize=5,
                ls="--" if len(v) > 1 else "none", lw=1.5, label="validation")
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("RMSE (USD" + (", log scale)" if logy else ")"))
        ax.set_title(title)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda val, _: f"{val/1000:,.0f}k"))
        ax.legend(loc="upper right" if ax is not axes[1] else "upper center", fontsize=8)
    axes[0].set_xticks([1, 2, 3, 4])
    fig.suptitle("Q3c – Underfitting / overfitting: train vs. CV vs. validation RMSE", color=TEXT_SECONDARY)
    fig.tight_layout()
    return save_figure(fig, "q3c_complexity_curves")


# ---------------------------------------------------------------------------
# Q3c diagnostic variants of the polynomial curve (added after the frozen Q3f
# evaluation; they do not change the selection and never load the test split)
# ---------------------------------------------------------------------------
from joblib import Parallel, delayed  # noqa: E402
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin, clone  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402

CLIP_Q = (0.01, 0.99)
POLY_RIDGE_ALPHAS = np.logspace(-3, 6, 19)


class QuantileClipper(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Clip every column to [q_low, q_high] quantiles learned on the data passed to ``fit``."""

    def __init__(self, q_low: float = 0.01, q_high: float = 0.99):
        self.q_low = q_low
        self.q_high = q_high

    def fit(self, X, y=None):
        A = np.asarray(X, dtype=float)
        self.lower_ = np.quantile(A, self.q_low, axis=0)
        self.upper_ = np.quantile(A, self.q_high, axis=0)
        self.n_features_in_ = A.shape[1]
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)


def _poly_ridge(d):
    inner = KFold(n_splits=5, shuffle=True, random_state=SEED)
    return Pipeline([("scale", StandardScaler()), ("poly", PolynomialFeatures(d, include_bias=False)),
                     ("scale2", StandardScaler()),
                     ("model", RidgeCV(alphas=POLY_RIDGE_ALPHAS, cv=inner, scoring="neg_root_mean_squared_error"))])


def _poly_clip(d):
    return Pipeline([("clip", QuantileClipper(*CLIP_Q)), ("scale", StandardScaler()),
                     ("poly", PolynomialFeatures(d, include_bias=False)), ("scale2", StandardScaler()),
                     ("model", LinearRegression())])


VARIANTS = {
    "OLS (original curve)": _poly,
    "Ridge, alpha by inner 5-fold CV": _poly_ridge,
    "OLS + 1%/99% clipping (train-fold quantiles)": _poly_clip,
}


def _rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)) * USD_PER_UNIT)


def _fold_fit(est, Xtr, ytr, tr, te):
    m = clone(est).fit(Xtr.iloc[tr], ytr[tr])
    alpha = getattr(m[-1], "alpha_", np.nan)
    return _rmse(ytr[tr], m.predict(Xtr.iloc[tr])), _rmse(ytr[te], m.predict(Xtr.iloc[te])), alpha


def run_polynomial_variants() -> pd.DataFrame:
    """Train / CV (mean, SD, median over the 5 saved folds) / validation RMSE for the three
    polynomial variants, degree 1–4. Writes q3c_polynomial_variants (CSV + LaTeX),
    q3c_clip_bounds.csv and figure q3c_polynomial_variants."""
    data = load_q3()
    Xtr, ytr = data["train"]
    Xva, yva = data["val"]
    folds = list(load_cv().split(Xtr))
    rows = []
    for vname, make in VARIANTS.items():
        for d in DEGREES:
            res = Parallel(n_jobs=N_JOBS)(delayed(_fold_fit)(make(d), Xtr, ytr, tr, te) for tr, te in folds)
            tr_r, cv_r, alphas = map(np.array, zip(*res))
            full = make(d).fit(Xtr, ytr)
            full_alpha = getattr(full[-1], "alpha_", np.nan)
            rows.append({"variant": vname, "degree": d,
                         "n_features": PolynomialFeatures(d, include_bias=False).fit(Xtr).n_output_features_,
                         "train_rmse": tr_r.mean(), "cv_rmse": cv_r.mean(), "cv_rmse_sd": cv_r.std(),
                         "cv_rmse_median": float(np.median(cv_r)), "cv_rmse_max_fold": cv_r.max(),
                         "val_rmse": _rmse(yva, full.predict(Xva)),
                         "alpha_full_train": full_alpha,
                         "alpha_per_fold": ";".join(f"{a:.3g}" for a in alphas) if np.isfinite(alphas).all() else "",
                         "alpha_at_grid_edge": (("lower edge" if np.isclose(full_alpha, POLY_RIDGE_ALPHAS[0]) else
                                                 "upper edge" if np.isclose(full_alpha, POLY_RIDGE_ALPHAS[-1]) else
                                                 "no (interior)") if np.isfinite(full_alpha) else "")})
            print(f"[Q3c+] {vname} d={d}: CV mean {cv_r.mean():,.0f}, median {np.median(cv_r):,.0f}, "
                  f"val {rows[-1]['val_rmse']:,.0f}")
    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "q3c_polynomial_variants_full.csv", index=False)
    clip = QuantileClipper(*CLIP_Q).fit(Xtr)
    pd.DataFrame({"feature": Xtr.columns, "lower_1pct": clip.lower_, "upper_99pct": clip.upper_,
                  "train_min": Xtr.min().to_numpy(), "train_max": Xtr.max().to_numpy()}).to_csv(
        TABLES_DIR / "q3c_clip_bounds.csv", index=False)
    tbl = pd.DataFrame({
        "Variant": df["variant"], "Degree": df["degree"], "Features": df["n_features"],
        "Train RMSE": df["train_rmse"], "CV RMSE mean": df["cv_rmse"], "CV RMSE SD": df["cv_rmse_sd"],
        "CV RMSE median": df["cv_rmse_median"], "Validation RMSE": df["val_rmse"],
        "alpha (full train)": [f"{a:.3g}" if np.isfinite(a) else "--" for a in df["alpha_full_train"]],
        "alpha at grid edge": [e or "--" for e in df["alpha_at_grid_edge"]]})
    save_table(tbl, "q3c_polynomial_variants",
               "Q3c polynomial degree 1–4: original OLS curve and two diagnostic variants (Ridge with alpha chosen by "
               "an inner 5-fold CV inside each outer training fold, grid logspace(-3, 6, 19); OLS after clipping each "
               "feature to the 1%/99% quantiles of the training fold). RMSE in USD; train = mean over the 5 outer "
               "training folds; CV mean/SD/median over the 5 saved folds; validation = refit on the full training split. "
               "Per-fold alphas in q3c_polynomial_variants_full.csv.",
               col_format="lrr" + "r" * 5 + "ll", float_fmt="{:,.0f}")
    plot_polynomial_variants(df)
    return df


def plot_polynomial_variants(df):
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for ax, (vname, g) in zip(axes, df.groupby("variant", sort=False)):
        x = g["degree"]
        lines = pd.concat([g["train_rmse"], g["cv_rmse"], g["cv_rmse_median"], g["val_rmse"]])
        floor = 0.8 * lines.min()
        ax.plot(x, g["train_rmse"], color=SERIES[0], marker="o", markersize=4, label="train (mean of folds)")
        ax.fill_between(x, np.maximum(g["cv_rmse"] - g["cv_rmse_sd"], floor), g["cv_rmse"] + g["cv_rmse_sd"],
                        color=SERIES[1], alpha=0.15, linewidth=0)
        ax.plot(x, g["cv_rmse"], color=SERIES[1], marker="o", markersize=4, label="5-fold CV mean (± SD)")
        ax.plot(x, g["cv_rmse_median"], color=SERIES[1], ls=":", marker="^", markersize=5, label="5-fold CV median")
        ax.plot(x, g["val_rmse"], color=SERIES[2], ls="--", marker="s", markersize=5, label="validation")
        vals = pd.concat([g["train_rmse"], g["cv_rmse"] + g["cv_rmse_sd"], g["val_rmse"]])
        logy = vals.max() / vals.min() > 10
        if logy:
            ax.set_yscale("log")
            ax.yaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_ylim(bottom=floor)
        ax.set_xticks(DEGREES)
        ax.set_xlabel("polynomial degree")
        ax.set_ylabel("RMSE (USD" + (", log scale)" if logy else ")"))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v/1000:,.0f}k"))
        ax.set_title(vname, fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8.5, frameon=False)
    fig.suptitle("Q3c – Polynomial degree: original OLS curve and diagnostic variants "
                 "(band: CV mean ± SD, lower edge cut at the axis floor)", color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return save_figure(fig, "q3c_polynomial_variants")
