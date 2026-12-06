"""Q3a – Audit of California Housing (computed on the Q3 TRAINING split only, so that
neither validation nor test values influence any decision).

Tables (CSV + LaTeX): q3a_audit_overview, q3a_feature_summary, q3a_target_summary,
q3a_high_corr_pairs, q3a_vif, q3a_extreme_rows, q3a_extreme_counts.
Figures (PNG + PDF): q3a_target_distribution, q3a_correlation_heatmap, q3a_feature_boxplots.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from sklearn.linear_model import LinearRegression

from .config import TABLES_DIR
from .plotting import SERIES, TEXT_PRIMARY, TEXT_SECONDARY, apply_style, plt, save_figure
from .q3_data import FEATURES, TARGET, TARGET_CAP, USD_PER_UNIT, create_split, load_full, load_q3
from .utils import save_table

CORR_THRESHOLD = 0.7
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#257de0", "#f0f0f0", "#ec4647"])


def vif_table(X: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in X.columns:
        others = X.drop(columns=col)
        r2 = LinearRegression().fit(others, X[col]).score(others, X[col])
        rows.append({"Feature": col, "R² on other features": r2, "VIF": 1.0 / max(1e-12, 1 - r2)})
    return pd.DataFrame(rows).sort_values("VIF", ascending=False)


def run() -> dict:
    full = load_full()
    splits = create_split()
    Xtr, ytr = load_q3()["train"]
    df = Xtr.assign(**{TARGET: ytr})
    n = len(df)

    # ---------------- overview ----------------
    overview = pd.DataFrame([
        ("Domain", "Housing / census: 1990 U.S. census, one row per California block group (Pace & Barry, 1997)"),
        ("Source", "sklearn.datasets.fetch_california_housing (StatLib)"),
        ("Task", "Regression"),
        ("Target", f"{TARGET}: median house value of the block group, stored in units of 100,000 USD; "
                   "reported in USD (×100,000)"),
        ("Samples", f"{len(full)} in total; split 60/20/20 (seed 42): train {len(splits['train'])}, "
                    f"validation {len(splits['val'])}, test {len(splits['test'])}"),
        ("Features", f"{len(FEATURES)} numeric: " + ", ".join(FEATURES)),
        ("Audit rows", f"training split only (n = {n}); validation/test values are not inspected"),
        ("Missing values (train)", f"{int(df.isna().sum().sum())} cells"),
        ("Duplicate rows (train)", f"{int(df.duplicated().sum())}"),
    ], columns=["Property", "Value"])
    save_table(overview, "q3a_audit_overview", "Q3a dataset overview (California Housing).",
               col_format="p{0.25\\linewidth}p{0.69\\linewidth}")

    # ---------------- feature summary ----------------
    rows = []
    for col in FEATURES:
        s = df[col]
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        out = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        rows.append({"Feature": col, "Missing": int(s.isna().sum()), "Min": s.min(), "Q1": q1,
                     "Median": s.median(), "Q3": q3, "Max": s.max(), "Mean": s.mean(), "SD": s.std(),
                     "Skewness": stats.skew(s), "IQR outliers (n)": out, "IQR outliers (%)": 100 * out / n,
                     "Rows at max (n)": int((s == s.max()).sum())})
    feat = pd.DataFrame(rows)
    save_table(feat, "q3a_feature_summary",
               "Q3a feature summary on the training split (IQR outliers: outside [Q1−1.5·IQR, Q3+1.5·IQR]).",
               col_format="l" + "r" * 12, float_fmt="{:.3f}")

    # ---------------- target summary (USD) ----------------
    yusd = df[TARGET] * USD_PER_UNIT
    capped = int((df[TARGET] >= TARGET_CAP - 1e-9).sum())
    ge5 = int((df[TARGET] >= 5.0).sum())
    at_min = int((df[TARGET] == df[TARGET].min()).sum())
    target = pd.DataFrame([
        ("n", f"{n}"), ("Mean (USD)", f"{yusd.mean():,.0f}"), ("Median (USD)", f"{yusd.median():,.0f}"),
        ("SD (USD)", f"{yusd.std():,.0f}"), ("Min (USD)", f"{yusd.min():,.0f}"), ("Max (USD)", f"{yusd.max():,.0f}"),
        ("Skewness", f"{stats.skew(df[TARGET]):.3f}"), ("Excess kurtosis", f"{stats.kurtosis(df[TARGET]):.3f}"),
        (f"Rows at the upper cap {TARGET_CAP} (= {TARGET_CAP*USD_PER_UNIT:,.0f} USD)", f"{capped} ({100*capped/n:.2f}%)"),
        ("Rows with target ≥ 5.0", f"{ge5} ({100*ge5/n:.2f}%)"),
        (f"Rows at the minimum value {df[TARGET].min():g}", f"{at_min}"),
    ], columns=["Statistic", "Value"])
    save_table(target, "q3a_target_summary", "Q3a target (median house value) on the training split, in USD.",
               col_format="p{0.55\\linewidth}l")

    # ---------------- correlations ----------------
    corr = df.corr(method="pearson")
    spear = df.corr(method="spearman")
    pairs = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr.iloc[i, j]
            if abs(r) > CORR_THRESHOLD:
                pairs.append({"Variable 1": cols[i], "Variable 2": cols[j], "Pearson r": r,
                              "Spearman rho": spear.iloc[i, j]})
    pairs = pd.DataFrame(pairs).sort_values("Pearson r", key=np.abs, ascending=False)
    save_table(pairs, "q3a_high_corr_pairs",
               f"Q3a variable pairs with |Pearson r| > {CORR_THRESHOLD} on the training split.",
               col_format="llrr")
    corr.round(4).to_csv(TABLES_DIR / "q3a_correlation_matrix.csv")
    vif = vif_table(df[FEATURES])
    save_table(vif, "q3a_vif", "Q3a variance inflation factors (features only, training split).",
               col_format="lrr", float_fmt="{:.3f}")

    # ---------------- extreme AveOccup / AveRooms / AveBedrms / Population ----------------
    ext_rows = []
    for col in ("AveOccup", "AveRooms", "AveBedrms"):
        top = df.nlargest(5, col)
        for ridx, r in top.iterrows():
            ext_rows.append({"Ranked by": col, "row_index": int(ridx),
                             **{c: r[c] for c in FEATURES}, "Target (USD)": r[TARGET] * USD_PER_UNIT})
    extremes = pd.DataFrame(ext_rows)
    save_table(extremes, "q3a_extreme_rows",
               "Q3a the five training rows with the largest AveOccup, AveRooms and AveBedrms.",
               col_format="lr" + "r" * 9, float_fmt="{:.2f}")
    counts = pd.DataFrame([
        {"Condition": c, "Rows (n)": int(m.sum()), "Rows (%)": 100 * m.mean()} for c, m in [
            ("AveOccup > 10", df["AveOccup"] > 10), ("AveOccup > 50", df["AveOccup"] > 50),
            ("AveRooms > 10", df["AveRooms"] > 10), ("AveRooms > 50", df["AveRooms"] > 50),
            ("AveBedrms > 5", df["AveBedrms"] > 5), ("Population > 10,000", df["Population"] > 10_000),
            ("HouseAge = 52 (maximum)", df["HouseAge"] == 52), ("MedInc = 15.0001 (maximum)", df["MedInc"] >= 15.0),
            (f"MedHouseVal = {TARGET_CAP} (cap)", df[TARGET] >= TARGET_CAP - 1e-9)]])
    save_table(counts, "q3a_extreme_counts", "Q3a counts of extreme or capped values on the training split.",
               col_format="lrr", float_fmt="{:.2f}")

    plot_target(df, capped)
    plot_heatmap(corr)
    plot_boxplots(df)
    return {"n_train": n, "capped": capped, "pairs": pairs, "vif": vif, "target_skew": float(stats.skew(df[TARGET])),
            "splits": {k: len(v) for k, v in splits.items()}, "n_total": len(full)}


def plot_target(df, capped):
    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8))
    yusd = df[TARGET] * USD_PER_UNIT
    ax1.hist(yusd, bins=60, color=SERIES[0], edgecolor="white", linewidth=0.4)
    ax1.axvline(TARGET_CAP * USD_PER_UNIT, color=SERIES[1], lw=1.5, ls="--")
    ax1.text(TARGET_CAP * USD_PER_UNIT, ax1.get_ylim()[1] * 0.95, f"cap 500,001 USD\n{capped} rows  ",
             ha="right", va="top", fontsize=8, color=TEXT_SECONDARY)
    ax1.set_xlabel("median house value (USD)")
    ax1.set_ylabel("block groups")
    ax1.set_title(f"Target distribution (skewness {stats.skew(df[TARGET]):.2f})")
    ax1.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
    stats.probplot(df[TARGET], dist="norm", plot=ax2)
    ax2.get_lines()[0].set(color=SERIES[0], markersize=2, alpha=0.5)
    ax2.get_lines()[1].set(color=SERIES[1], lw=1.5)
    ax2.set_title("Normal Q–Q plot of the target (100k USD units)")
    ax2.set_xlabel("theoretical quantiles")
    ax2.set_ylabel("ordered target values")
    fig.suptitle("Q3a – Target distribution (training split)", color=TEXT_SECONDARY)
    fig.tight_layout()
    return save_figure(fig, "q3a_target_distribution")


def plot_heatmap(corr):
    apply_style()
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    im = ax.imshow(corr.to_numpy(), cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(v) > 0.75 else TEXT_PRIMARY,
                    fontweight="bold" if (abs(v) > CORR_THRESHOLD and i != j) else "normal")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
    ax.set_title(f"Q3a – Pearson correlations (training split; bold: |r| > {CORR_THRESHOLD})", color=TEXT_SECONDARY)
    fig.tight_layout()
    return save_figure(fig, "q3a_correlation_heatmap")


def plot_boxplots(df):
    apply_style()
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.2))
    for ax, col in zip(axes.ravel(), FEATURES):
        ax.boxplot(df[col], orientation="vertical", widths=0.5, patch_artist=True, whis=1.5,
                   boxprops=dict(facecolor="#e3effc", edgecolor=SERIES[0]),
                   medianprops=dict(color=SERIES[0], lw=1.5), whiskerprops=dict(color=SERIES[0]),
                   capprops=dict(color=SERIES[0]),
                   flierprops=dict(marker="o", markersize=2, markerfacecolor=SERIES[1], markeredgecolor="none",
                                   alpha=0.4))
        if col in ("AveRooms", "AveBedrms", "AveOccup", "Population"):
            ax.set_yscale("log")
            ax.set_title(f"{col} (log scale)")
        else:
            ax.set_title(col)
        ax.set_xticks([])
    fig.suptitle("Q3a – Feature distributions and IQR outliers (training split; whiskers 1.5·IQR)",
                 color=TEXT_SECONDARY)
    fig.tight_layout()
    return save_figure(fig, "q3a_feature_boxplots")
