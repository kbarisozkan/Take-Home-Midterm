"""Q5b – Robustness of the fitted candidates on perturbed copies of the validation split.

The models are fitted once on the untouched training split; only the validation inputs are
perturbed, and the same perturbed copies are given to every model.

  * MCAR missing values in all 14 columns at rates 0, 10, 20, 30, 40 %. For repetition j
    (j = 0..4) one matrix U ~ Uniform(0, 1) of the validation shape is drawn with seed 42 + j;
    a cell is set missing if U < rate. The masks are therefore nested across rates (a cell
    missing at 20 % is also missing at 30 %) and identical for all models.
  * Gaussian noise on the 6 numeric columns: x + s · σ_train · Z with s ∈ {0, 0.1, 0.25, 0.5, 1.0},
    σ_train the training-split SD of the column and Z ~ N(0, 1) drawn with seed 42 + j
    (same Z for every s and every model).

Macro-F1 is computed at threshold 0.5 and at each model's OOF threshold (primary). The
test split is not loaded.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .config import NUMERIC_FEATURES, SEED, TABLES_DIR
from .plotting import TEXT_SECONDARY, apply_style, plt, save_figure
from .q5_candidates import COLORS, MARKERS
from .utils import save_table

MCAR_RATES = [0.0, 0.1, 0.2, 0.3, 0.4]
NOISE_LEVELS = [0.0, 0.1, 0.25, 0.5, 1.0]
N_REPS = 5


def mcar(Xva: pd.DataFrame, rate: float, rep: int) -> pd.DataFrame:
    U = np.random.default_rng(SEED + rep).random(Xva.shape)
    X = Xva.astype({c: float for c in NUMERIC_FEATURES})
    return X.mask(U < rate)


def gaussian_noise(Xva: pd.DataFrame, sd_train: pd.Series, level: float, rep: int) -> pd.DataFrame:
    Z = np.random.default_rng(SEED + rep).standard_normal((len(Xva), len(NUMERIC_FEATURES)))
    X = Xva.astype({c: float for c in NUMERIC_FEATURES})
    X[NUMERIC_FEATURES] = X[NUMERIC_FEATURES].to_numpy() + level * Z * sd_train[NUMERIC_FEATURES].to_numpy()
    return X


def run(cands: dict, fitted: dict, Xtr, Xva, yva) -> dict:
    sd_train = Xtr[NUMERIC_FEATURES].astype(float).std(ddof=1)
    for m in fitted.values():                       # faster prediction; does not change the predictions
        if "n_jobs" in m[-1].get_params():
            m[-1].set_params(n_jobs=4)
    rows = []
    scenarios = [("MCAR missing values", MCAR_RATES, lambda lv, j: mcar(Xva, lv, j)),
                 ("Gaussian noise (numeric)", NOISE_LEVELS, lambda lv, j: gaussian_noise(Xva, sd_train, lv, j))]
    for scen, levels, make in scenarios:
        for lv in levels:
            reps = [0] if lv == 0 else range(N_REPS)
            for j in reps:
                X = make(lv, j)
                if scen.startswith("MCAR"):
                    frac = float(X.isna().to_numpy().mean() - Xva.isna().to_numpy().mean())
                else:
                    frac = np.nan
                for name, model in fitted.items():
                    p = model.predict_proba(X)[:, 1]
                    t = cands[name]["threshold"]
                    rows.append({"scenario": scen, "severity": lv, "rep": j, "model": name,
                                 "macro_f1_at_0.5": f1_score(yva, (p >= 0.5).astype(int), average="macro"),
                                 "macro_f1_at_oof_t": f1_score(yva, (p >= t).astype(int), average="macro"),
                                 "injected_missing_fraction": frac})
            print(f"[Q5b] {scen} {lv:g} done")
    for m in fitted.values():
        if "n_jobs" in m[-1].get_params():
            m[-1].set_params(n_jobs=1)
    long = pd.DataFrame(rows)
    # severity 0 is deterministic: replicate the single evaluation for the 5 repetitions
    zero = long[long["severity"] == 0]
    long = pd.concat([long[long["severity"] > 0]] + [zero.assign(rep=j) for j in range(N_REPS)], ignore_index=True)
    long = long.sort_values(["scenario", "model", "severity", "rep"]).reset_index(drop=True)
    long.to_csv(TABLES_DIR / "q5b_robustness_long.csv", index=False)
    agg = (long.groupby(["scenario", "model", "severity"])[["macro_f1_at_0.5", "macro_f1_at_oof_t"]]
           .agg(["mean", lambda s: s.std(ddof=0)]))
    agg.columns = ["f05_mean", "f05_sd", "ft_mean", "ft_sd"]
    agg = agg.reset_index()
    agg.to_csv(TABLES_DIR / "q5b_robustness_summary.csv", index=False)
    drops = {}
    tables = {}
    for scen, levels, _ in scenarios:
        key = "mcar" if scen.startswith("MCAR") else "noise"
        rows_t = []
        for name, cand in cands.items():
            g = agg[(agg["scenario"] == scen) & (agg["model"] == name)].set_index("severity")
            base, worst = g.at[0.0, "ft_mean"], g.at[levels[-1], "ft_mean"]
            base05, worst05 = g.at[0.0, "f05_mean"], g.at[levels[-1], "f05_mean"]
            rel = (base - worst) / base
            drops.setdefault(key, {})[name] = {"relative_drop_at_oof_t": rel,
                                               "relative_drop_at_0.5": (base05 - worst05) / base05,
                                               "absolute_drop_at_oof_t": base - worst}
            lab = (lambda v: f"{v:.0%}") if key == "mcar" else (lambda v: f"{v:g}·σ")
            r = {"Model": cand["display_name"]}
            for lv in levels:
                r[lab(lv)] = f"{g.at[lv, 'ft_mean']:.4f} ± {g.at[lv, 'ft_sd']:.4f}"
            r[f"Relative drop at {lab(levels[-1])}"] = f"{100 * rel:.1f}%"
            r["Rel. drop @0.5"] = f"{100 * (base05 - worst05) / base05:.1f}%"
            rows_t.append(r)
        df = pd.DataFrame(rows_t)
        tables[key] = df
        what = ("MCAR missing values injected into all 14 columns of the validation split (5 nested masks per rate, "
                "seeds 42–46)" if key == "mcar" else
                "Gaussian noise added to the 6 numeric validation columns, scaled by the training-split SD "
                "(5 noise draws per level, seeds 42–46)")
        save_table(df, f"q5b_{key}",
                   f"Q5b robustness: {what}. Validation Macro-F1 at each model's OOF threshold (mean ± SD over the 5 "
                   "repetitions; models fitted on the untouched training split). Relative drop = (F1 at 0 − F1 at the "
                   "highest severity) / F1 at 0; last column: the same at threshold 0.5.",
                   col_format="l" + "r" * (len(levels) + 2))
    plot(agg, cands)
    return {"long": long, "summary": agg, "drops": drops, "tables": tables}


def plot(agg: pd.DataFrame, cands: dict):
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, scen, xlab in ((axes[0], "MCAR missing values", "MCAR rate (all 14 columns)"),
                           (axes[1], "Gaussian noise (numeric)", "noise SD (multiples of the training SD)")):
        for name, cand in cands.items():
            g = agg[(agg["scenario"] == scen) & (agg["model"] == name)].sort_values("severity")
            ax.errorbar(g["severity"], g["ft_mean"], yerr=g["ft_sd"], color=COLORS[name], marker=MARKERS[name],
                        markersize=5, lw=1.5, capsize=2, label=cand["display_name"])
        ax.set_xlabel(xlab)
        ax.set_title(scen, color=TEXT_SECONDARY)
    axes[0].set_xticks([0, 0.1, 0.2, 0.3, 0.4], ["0%", "10%", "20%", "30%", "40%"])
    axes[1].set_xticks(NOISE_LEVELS, [f"{v:g}" for v in NOISE_LEVELS])
    axes[0].set_ylabel("validation Macro-F1 at the OOF threshold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, fontsize=8, frameon=False)
    fig.suptitle("Q5b – Macro-F1 vs. severity on perturbed validation copies (mean ± SD over 5 repetitions; "
                 "models fitted on the untouched training split)", color=TEXT_SECONDARY, fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return save_figure(fig, "q5b_robustness")
