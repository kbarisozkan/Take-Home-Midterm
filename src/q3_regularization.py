"""Q3d – Ridge and Lasso: alpha tuning curves, coefficient paths, sparsity, correlated pairs.

Coefficients refer to standardised features (StandardScaler fitted on the data the
model is fitted on) and are reported in USD per one standard deviation of the
feature (coefficient × 100,000).

Outputs (CSV + LaTeX unless noted):
  q3d_alpha_selection           selected alpha, CV RMSE, non-zero coefficients
  q3d_coefficients              OLS / Ridge / Lasso coefficients (full training split)
  q3d_lasso_nonzero             number of non-zero Lasso coefficients per alpha
  q3d_pair_coefficients_alpha   AveRooms/AveBedrms/Latitude/Longitude coefficients along alpha
  q3d_pair_bootstrap            bootstrap summary of the same coefficients (B resamples)
  q3d_coefficient_paths.csv, q3d_bootstrap_coefficients.csv (raw)
Figures: q3d_alpha_cv_curves, q3d_coefficient_paths, q3d_correlated_pairs
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

from .config import SEED, TABLES_DIR
from .plotting import SERIES, TEXT_SECONDARY, NEUTRAL, apply_style, plt, save_figure
from .q3_data import FEATURES, USD_PER_UNIT, load_q3
from .q3_models import LASSO_ALPHAS, RIDGE_ALPHAS
from .utils import save_table

PALETTE8 = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
PAIR_FEATURES = ["AveRooms", "AveBedrms", "Latitude", "Longitude"]
N_BOOT = 200


def _fit_coefs(model, Xs, y):
    return model.fit(Xs, y).coef_ * USD_PER_UNIT


def run(configs: dict, results: dict) -> dict:
    Xtr, ytr = load_q3()["train"]
    scaler = StandardScaler().fit(Xtr)
    Xs = scaler.transform(Xtr)
    a_ridge = configs["ridge"]["params"]["model__alpha"]
    a_lasso = configs["lasso"]["params"]["model__alpha"]

    # ---------------- coefficient paths ----------------
    paths = []
    for a in RIDGE_ALPHAS:
        paths += [{"model": "Ridge", "alpha": a, "feature": f, "coef_usd_per_sd": c}
                  for f, c in zip(FEATURES, _fit_coefs(Ridge(alpha=a), Xs, ytr))]
    for a in LASSO_ALPHAS:
        paths += [{"model": "Lasso", "alpha": a, "feature": f, "coef_usd_per_sd": c}
                  for f, c in zip(FEATURES, _fit_coefs(Lasso(alpha=a, max_iter=200_000, tol=1e-6), Xs, ytr))]
    paths = pd.DataFrame(paths)
    paths.to_csv(TABLES_DIR / "q3d_coefficient_paths.csv", index=False)

    nz = (paths[paths["model"] == "Lasso"].assign(nonzero=lambda d: d["coef_usd_per_sd"].abs() > 1e-10)
          .groupby("alpha")["nonzero"].sum().reset_index())
    lasso_cv = results["lasso"][["param_model__alpha", "mean_test_rmse", "std_test_rmse"]].copy()
    lasso_cv["alpha"] = lasso_cv["param_model__alpha"].astype(float)
    nz = nz.merge(lasso_cv[["alpha", "mean_test_rmse"]], on="alpha")
    nz_tbl = pd.DataFrame({"alpha": nz["alpha"].map(lambda v: f"{v:.3g}"),
                           "Non-zero coefficients": nz["nonzero"].astype(int),
                           "CV RMSE (USD)": -nz["mean_test_rmse"] * USD_PER_UNIT})
    save_table(nz_tbl, "q3d_lasso_nonzero",
               "Q3d Lasso: number of non-zero coefficients (of 8) and 5-fold CV RMSE along the alpha grid.",
               col_format="lrr", float_fmt="{:,.0f}")

    # ---------------- coefficient table ----------------
    ols = LinearRegression().fit(Xs, ytr)
    ridge = Ridge(alpha=a_ridge).fit(Xs, ytr)
    lasso = Lasso(alpha=a_lasso, max_iter=200_000, tol=1e-6).fit(Xs, ytr)
    coef = pd.DataFrame({"Feature": FEATURES + ["(intercept)"],
                         "OLS": list(ols.coef_ * USD_PER_UNIT) + [ols.intercept_ * USD_PER_UNIT],
                         f"Ridge (alpha={a_ridge:.3g})": list(ridge.coef_ * USD_PER_UNIT) + [ridge.intercept_ * USD_PER_UNIT],
                         f"Lasso (alpha={a_lasso:.3g})": list(lasso.coef_ * USD_PER_UNIT) + [lasso.intercept_ * USD_PER_UNIT]})
    coef["Ridge − OLS"] = coef.iloc[:, 2] - coef["OLS"]
    coef["Lasso − OLS"] = coef.iloc[:, 3] - coef["OLS"]
    save_table(coef, "q3d_coefficients",
               "Q3d coefficients fitted on the full Q3 training split (standardised features; USD per 1 SD; "
               "intercept in USD).", col_format="lrrrrr", float_fmt="{:,.0f}")

    sel = pd.DataFrame([
        {"Model": "Ridge", "Grid": f"{len(RIDGE_ALPHAS)} values, {RIDGE_ALPHAS[0]:.0e} … {RIDGE_ALPHAS[-1]:.0e}",
         "Selected alpha": f"{a_ridge:.4g}", "CV RMSE (USD)": configs["ridge"]["cv"]["rmse_mean"],
         "Non-zero coefficients": int((np.abs(ridge.coef_) > 1e-10).sum()),
         "At grid boundary": _edge(a_ridge, RIDGE_ALPHAS)},
        {"Model": "Lasso", "Grid": f"{len(LASSO_ALPHAS)} values, {LASSO_ALPHAS[0]:.0e} … {LASSO_ALPHAS[-1]:.0e}",
         "Selected alpha": f"{a_lasso:.4g}", "CV RMSE (USD)": configs["lasso"]["cv"]["rmse_mean"],
         "Non-zero coefficients": int((np.abs(lasso.coef_) > 1e-10).sum()),
         "At grid boundary": _edge(a_lasso, LASSO_ALPHAS)},
    ])
    save_table(sel, "q3d_alpha_selection",
               "Q3d alpha selected by 5-fold CV RMSE (log-spaced grids) and the resulting number of non-zero coefficients.",
               col_format="llrrrl", float_fmt="{:,.0f}")

    # ---------------- correlated pairs along alpha ----------------
    pick_r = _pick(RIDGE_ALPHAS, a_ridge)
    pick_l = _pick(LASSO_ALPHAS, a_lasso)
    pa = paths[paths["feature"].isin(PAIR_FEATURES)]
    pa = pa[((pa["model"] == "Ridge") & pa["alpha"].isin(pick_r)) | ((pa["model"] == "Lasso") & pa["alpha"].isin(pick_l))]
    pa_tbl = pa.pivot_table(index=["model", "alpha"], columns="feature", values="coef_usd_per_sd").reset_index()
    pa_tbl = pa_tbl[["model", "alpha"] + PAIR_FEATURES]
    pa_tbl["alpha"] = [f"{a:.3g}" + (" (selected)" if np.isclose(a, a_ridge if m == "Ridge" else a_lasso) else "")
                       for m, a in zip(pa_tbl["model"], pa_tbl["alpha"])]
    pa_tbl = pa_tbl.rename(columns={"model": "Model"})
    save_table(pa_tbl, "q3d_pair_coefficients_alpha",
               "Q3d coefficients of the correlated pairs AveRooms/AveBedrms and Latitude/Longitude along alpha "
               "(USD per 1 SD; full training split).", col_format="llrrrr", float_fmt="{:,.0f}")

    # ---------------- bootstrap ----------------
    rng = np.random.default_rng(SEED)
    boots = []
    n = len(ytr)
    models = {"OLS": lambda: LinearRegression(), "Ridge": lambda: Ridge(alpha=a_ridge),
              "Lasso": lambda: Lasso(alpha=a_lasso, max_iter=200_000, tol=1e-6)}
    Xtr_np = Xtr.to_numpy()
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        sc = StandardScaler().fit(Xtr_np[idx])
        Xb = sc.transform(Xtr_np[idx])
        for name, mk in models.items():
            c = _fit_coefs(mk(), Xb, ytr[idx])
            boots.append({"boot": b, "model": name, **dict(zip(FEATURES, c))})
    boots = pd.DataFrame(boots)
    boots.to_csv(TABLES_DIR / "q3d_bootstrap_coefficients.csv", index=False)
    full = {"OLS": ols.coef_ * USD_PER_UNIT, "Ridge": ridge.coef_ * USD_PER_UNIT, "Lasso": lasso.coef_ * USD_PER_UNIT}
    rows = []
    for name in models:
        g = boots[boots["model"] == name]
        for f in PAIR_FEATURES:
            fc = full[name][FEATURES.index(f)]
            partner = {"AveRooms": "AveBedrms", "AveBedrms": "AveRooms", "Latitude": "Longitude",
                       "Longitude": "Latitude"}[f]
            rows.append({"Model": name, "Feature": f, "Full-data coef": fc, "Bootstrap mean": g[f].mean(),
                         "Bootstrap SD": g[f].std(), "2.5%": g[f].quantile(0.025), "97.5%": g[f].quantile(0.975),
                         "Sign differs from full fit (%)": 100 * (np.sign(g[f]) != np.sign(fc)).mean(),
                         "Exactly zero (%)": 100 * (g[f].abs() < 1e-10).mean(),
                         f"Corr. with partner coef": g[f].corr(g[partner])})
    bt = pd.DataFrame(rows)
    save_table(bt, "q3d_pair_bootstrap",
               f"Q3d bootstrap ({N_BOOT} resamples of the training rows, seed 42) of the correlated-pair coefficients "
               "(USD per 1 SD); last column: correlation across resamples with the partner feature's coefficient.",
               col_format="ll" + "r" * 8, float_fmt="{:,.2f}")

    plot_alpha_cv(results, a_ridge, a_lasso)
    plot_paths(paths, a_ridge, a_lasso, nz)
    plot_pairs(paths, boots, a_ridge, a_lasso)
    return {"alpha_ridge": a_ridge, "alpha_lasso": a_lasso, "coef": coef, "bootstrap": bt,
            "lasso_nonzero_selected": int((np.abs(lasso.coef_) > 1e-10).sum())}


def _edge(a, grid):
    return "lower edge" if np.isclose(a, grid[0]) else ("upper edge" if np.isclose(a, grid[-1]) else "no (interior)")


def _pick(grid, best, k=6):
    idx = np.unique(np.round(np.linspace(0, len(grid) - 1, k)).astype(int))
    vals = set(grid[idx]) | {best}
    return sorted(vals)


def plot_alpha_cv(results, a_ridge, a_lasso):
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for ax, name, best, color in ((axes[0], "ridge", a_ridge, SERIES[0]), (axes[1], "lasso", a_lasso, SERIES[1])):
        r = results[name]
        a = r["param_model__alpha"].astype(float).to_numpy()
        m = -r["mean_test_rmse"].to_numpy() * USD_PER_UNIT
        s = r["std_test_rmse"].to_numpy() * USD_PER_UNIT
        tr = -r["mean_train_rmse"].to_numpy() * USD_PER_UNIT
        o = np.argsort(a)
        ax.fill_between(a[o], (m - s)[o], (m + s)[o], color=color, alpha=0.15, lw=0)
        ax.plot(a[o], m[o], color=color, marker="o", markersize=3, label="5-fold CV RMSE (± SD)")
        ax.plot(a[o], tr[o], color=NEUTRAL, ls="--", lw=1.5, label="training-fold RMSE")
        ax.axvline(best, color=TEXT_SECONDARY, ls=":", lw=1)
        ax.text(best, ax.get_ylim()[1], f" selected α={best:.3g}", va="top", fontsize=8, color=TEXT_SECONDARY)
        ax.set_xscale("log")
        ax.set_xlabel("alpha")
        ax.set_ylabel("RMSE (USD)")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v/1000:,.0f}k"))
        ax.set_title("Ridge" if name == "ridge" else "Lasso")
        ax.legend(loc="center left", fontsize=8)
    fig.suptitle("Q3d – Regularisation strength selected by 5-fold CV (training split)", color=TEXT_SECONDARY)
    fig.tight_layout()
    return save_figure(fig, "q3d_alpha_cv_curves")


def plot_paths(paths, a_ridge, a_lasso, nz):
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for ax, model, best in ((axes[0], "Ridge", a_ridge), (axes[1], "Lasso", a_lasso)):
        p = paths[paths["model"] == model]
        for f, color in zip(FEATURES, PALETTE8):
            q = p[p["feature"] == f].sort_values("alpha")
            ax.plot(q["alpha"], q["coef_usd_per_sd"], color=color, lw=1.8, label=f)
        ax.axvline(best, color=TEXT_SECONDARY, ls=":", lw=1)
        ax.axhline(0, color=NEUTRAL, lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("alpha")
        ax.set_ylabel("coefficient (USD per 1 SD)")
        ax.set_title(f"{model} coefficient path (selected α={best:.3g})")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v/1000:,.0f}k"))
    handles, labels = axes[0].get_legend_handles_labels()
    ax = axes[2]
    ax.step(nz["alpha"], nz["nonzero"], where="mid", color=SERIES[1], lw=2)
    ax.axvline(a_lasso, color=TEXT_SECONDARY, ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("alpha")
    ax.set_ylabel("non-zero coefficients (of 8)")
    ax.set_ylim(-0.3, 8.5)
    ax.set_title("Lasso sparsity")
    fig.suptitle("Q3d – Coefficient shrinkage (standardised features, full training split)", color=TEXT_SECONDARY)
    fig.legend(handles, labels, loc="lower center", ncol=8, fontsize=8.5, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return save_figure(fig, "q3d_coefficient_paths")


def plot_pairs(paths, boots, a_ridge, a_lasso):
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, model, best in ((axes[0, 0], "Ridge", a_ridge), (axes[0, 1], "Lasso", a_lasso)):
        p = paths[(paths["model"] == model) & paths["feature"].isin(PAIR_FEATURES)]
        for f, color, ls in zip(PAIR_FEATURES, SERIES, ["-", "--", "-", "--"]):
            q = p[p["feature"] == f].sort_values("alpha")
            ax.plot(q["alpha"], q["coef_usd_per_sd"], color=color, ls=ls, lw=1.8, label=f)
        ax.axvline(best, color=TEXT_SECONDARY, ls=":", lw=1)
        ax.axhline(0, color=NEUTRAL, lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("alpha")
        ax.set_ylabel("coefficient (USD per 1 SD)")
        ax.set_title(f"{model}: correlated-pair coefficients along alpha")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v/1000:,.0f}k"))
        ax.legend(loc="best", fontsize=8)
    for ax, (f1, f2) in ((axes[1, 0], ("AveRooms", "AveBedrms")), (axes[1, 1], ("Latitude", "Longitude"))):
        for model, color in zip(("OLS", "Ridge", "Lasso"), SERIES):
            g = boots[boots["model"] == model]
            ax.scatter(g[f1], g[f2], s=10, color=color, alpha=0.45, edgecolor="none",
                       label=f"{model} (r={g[f1].corr(g[f2]):.2f})")
        ax.set_xlabel(f"{f1} coefficient (USD per 1 SD)")
        ax.set_ylabel(f"{f2} coefficient (USD per 1 SD)")
        ax.set_title(f"Bootstrap ({N_BOOT} resamples): {f1} vs. {f2}")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v/1000:,.0f}k"))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v/1000:,.0f}k"))
        ax.legend(loc="best", fontsize=8)
    fig.suptitle("Q3d – Correlated pairs: coefficients along alpha (top) and across bootstrap resamples (bottom)",
                 color=TEXT_SECONDARY)
    fig.tight_layout()
    return save_figure(fig, "q3d_correlated_pairs")
