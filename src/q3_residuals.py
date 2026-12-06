"""Q3e – Residual analysis on the Q3 validation split (residual = actual − predicted, USD).

Models: the selected model (frozen rule: lowest validation RMSE) and OLS, both refitted
on the training split. Outputs:
  figure q3e_residual_plots (predicted vs. actual, residual vs. predicted)
  q3e_largest_residuals      15 validation rows with the largest |residual| of the selected model
  q3e_residuals_by_group     residual summary by capped target, region cell and income bin
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import TABLES_DIR
from .plotting import SERIES, TEXT_SECONDARY, NEUTRAL, apply_style, plt, save_figure
from .q3_data import FEATURES, TARGET_CAP, USD_PER_UNIT, load_q3
from .q3_models import build_model
from .utils import df_to_latex, save_table

N_LARGEST = 15
LAT_BINS = [32, 34, 36, 38, 40, 42]
LON_BINS = [-125, -122, -120, -118, -116, -114]
INC_BINS = [0, 2, 3, 4, 5, 6, 8, 16]   # MedInc in units of 10,000 USD


def _summ(res_sel, res_ols, mask):
    return {"n": int(mask.sum()),
            "Mean residual, selected (USD)": res_sel[mask].mean(), "MAE, selected (USD)": np.abs(res_sel[mask]).mean(),
            "RMSE, selected (USD)": np.sqrt((res_sel[mask] ** 2).mean()),
            "Mean residual, OLS (USD)": res_ols[mask].mean(), "MAE, OLS (USD)": np.abs(res_ols[mask]).mean()}


def run(configs: dict, selected: str) -> dict:
    data = load_q3()
    Xtr, ytr = data["train"]
    Xva, yva = data["val"]
    pred = {name: build_model(name, configs[name]["params"]).fit(Xtr, ytr).predict(Xva) for name in (selected, "ols")}
    y_usd = yva * USD_PER_UNIT
    res = {k: y_usd - v * USD_PER_UNIT for k, v in pred.items()}
    pd.DataFrame({"row_index": Xva.index, "actual_usd": y_usd,
                  **{f"pred_{k}_usd": v * USD_PER_UNIT for k, v in pred.items()}}).to_csv(
        TABLES_DIR / "q3e_validation_predictions.csv", index=False)

    # ---------------- largest residuals ----------------
    df = Xva.copy()
    df.insert(0, "row_index", Xva.index)
    df["Actual (USD)"] = y_usd
    df["Predicted (USD)"] = pred[selected] * USD_PER_UNIT
    df["Residual (USD)"] = res[selected]
    df["Residual OLS (USD)"] = res["ols"]
    df["Capped target"] = np.where(yva >= TARGET_CAP - 1e-9, "yes", "no")
    top = df.reindex(df["Residual (USD)"].abs().sort_values(ascending=False).index).head(N_LARGEST)
    top.to_csv(TABLES_DIR / "q3e_largest_residuals.csv", index=False)
    tex = top.copy()
    for c in FEATURES:
        tex[c] = tex[c].map(lambda v: f"{v:.3g}" if abs(v) < 1000 else f"{v:,.0f}")
    for c in ("Actual (USD)", "Predicted (USD)", "Residual (USD)", "Residual OLS (USD)"):
        tex[c] = tex[c].map(lambda v: f"{v:,.0f}")
    (TABLES_DIR / "q3e_largest_residuals.tex").write_text(df_to_latex(
        tex, caption=f"Q3e the {N_LARGEST} validation rows with the largest absolute residual of the selected model "
                     f"({configs[selected]['display_name']}); residual = actual − predicted. OLS residual for comparison.",
        label="tab:q3e_largest_residuals", col_format="r" + "r" * 8 + "rrrrl"), encoding="utf-8")

    # ---------------- grouped residual summaries ----------------
    rows = []
    capped = yva >= TARGET_CAP - 1e-9
    for lvl, m in (("no", ~capped), ("yes (= 500,001 USD)", capped)):
        rows.append({"Grouping": "capped target", "Level": lvl, **_summ(res[selected], res["ols"], m)})
    lat = pd.cut(Xva["Latitude"], LAT_BINS)
    lon = pd.cut(Xva["Longitude"], LON_BINS)
    cell = lat.astype(str) + " × " + lon.astype(str)
    for lvl in sorted(cell.unique()):
        m = (cell == lvl).to_numpy()
        if m.sum() >= 20:
            rows.append({"Grouping": "region (lat × long)", "Level": lvl, **_summ(res[selected], res["ols"], m)})
    small = cell.map(cell.value_counts()) < 20
    if small.any():
        rows.append({"Grouping": "region (lat × long)", "Level": "cells with < 20 rows (pooled)",
                     **_summ(res[selected], res["ols"], small.to_numpy())})
    inc = pd.cut(Xva["MedInc"], INC_BINS)
    for lvl in inc.cat.categories:
        m = (inc == lvl).to_numpy()
        if m.sum():
            lo, hi = lvl.left * 10, lvl.right * 10
            rows.append({"Grouping": "MedInc (×10k USD)", "Level": f"({lo:g}k, {hi:g}k] USD",
                         **_summ(res[selected], res["ols"], m)})
    rows.append({"Grouping": "all rows", "Level": "all", **_summ(res[selected], res["ols"], np.ones(len(yva), bool))})
    grp = pd.DataFrame(rows)
    save_table(grp, "q3e_residuals_by_group",
               f"Q3e validation residuals (actual − predicted, USD) by group for the selected model "
               f"({configs[selected]['display_name']}) and OLS. Region cells: 2° latitude × 2–3° longitude.",
               col_format="ll" + "r" * 6, float_fmt="{:,.0f}", longtable=True)
    plot(y_usd, pred, res, configs, selected)
    return {"largest": top, "groups": grp}


def plot(y_usd, pred, res, configs, selected):
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for col, (name, color) in enumerate(((selected, SERIES[0]), ("ols", SERIES[1]))):
        p = pred[name] * USD_PER_UNIT
        r = res[name]
        ax = axes[0, col]
        ax.scatter(y_usd, p, s=5, alpha=0.3, color=color, edgecolor="none")
        lim = [min(y_usd.min(), p.min()), max(y_usd.max(), p.max())]
        ax.plot(lim, lim, color=NEUTRAL, ls="--", lw=1)
        ax.axvline(TARGET_CAP * USD_PER_UNIT, color=TEXT_SECONDARY, ls=":", lw=1)
        ax.set_xlabel("actual (USD)")
        ax.set_ylabel("predicted (USD)")
        ax.set_title(f"{configs[name]['display_name']}: predicted vs. actual")
        ax2 = axes[1, col]
        ax2.scatter(p, r, s=5, alpha=0.3, color=color, edgecolor="none")
        ax2.axhline(0, color=NEUTRAL, ls="--", lw=1)
        ax2.set_xlabel("predicted (USD)")
        ax2.set_ylabel("residual = actual − predicted (USD)")
        ax2.set_title(f"{configs[name]['display_name']}: residual vs. predicted")
        for a in (ax, ax2):
            a.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v/1000:,.0f}k"))
            a.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v/1000:,.0f}k"))
    fig.suptitle(f"Q3e – Validation split (n={len(y_usd):,}); dotted line: target cap 500,001 USD",
                 color=TEXT_SECONDARY)
    fig.tight_layout()
    return save_figure(fig, "q3e_residual_plots")
