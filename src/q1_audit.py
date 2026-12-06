"""Q1a – Dataset audit of UCI Adult.

Produces (CSV + LaTeX):
  q1a_audit_overview        domain, target, feature types, n, class distribution, duplicates
  q1a_audit_columns         per-column type, missingness, ranges, zeros, IQR outliers, levels
  q1a_audit_anomalies       targeted anomaly / consistency checks with counts
  q1a_problematic_predictors measured evidence for potentially problematic predictors
and figure q1a_numeric_distributions (PNG + PDF).

The audit is descriptive and uses all rows (it precedes splitting); no
transformation is fitted here.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from .config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    PROCESSED_DIR,
    TARGET,
)
from .data import load_adult
from .plotting import SERIES, TEXT_SECONDARY, apply_style, plt, save_figure
from .utils import save_table


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    """Bias-corrected Cramér's V (Bergsma, 2013) on rows where both are observed."""
    mask = a.notna() & b.notna()
    table = pd.crosstab(a[mask], b[mask]).to_numpy()
    n = table.sum()
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    phi2 = chi2 / n
    r, k = table.shape
    phi2c = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rc = r - (r - 1) ** 2 / (n - 1)
    kc = k - (k - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2c / max(1e-12, min(kc - 1, rc - 1))))


def _iqr_outliers(s: pd.Series) -> tuple[int, float, float]:
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return int(((s < lo) | (s > hi)).sum()), float(lo), float(hi)


def build_overview(X: pd.DataFrame, y: pd.Series, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    n = len(df)
    n_pos = int(y.sum())
    n_neg = n - n_pos
    full = df[ALL_FEATURES + [TARGET]]
    dup_full = int(full.duplicated(keep="first").sum())
    dup_groups = int(full[full.duplicated(keep=False)].groupby(list(full.columns), dropna=False).ngroups)
    feat_groups = X.astype(object).fillna("<NA>").astype(str).groupby(ALL_FEATURES).agg(n=(ALL_FEATURES[0], "size"))
    labels_per_x = (
        pd.concat([X.astype(object).fillna("<NA>").astype(str), y], axis=1).groupby(ALL_FEATURES)[TARGET].nunique()
    )
    conflicting_groups = int((labels_per_x > 1).sum())
    conflicting_rows = int(feat_groups.loc[labels_per_x[labels_per_x > 1].index, "n"].sum())
    dup_feat = int(X.astype(object).fillna("<NA>").astype(str).duplicated(keep="first").sum())
    rows_missing = int(X.isna().any(axis=1).sum())
    cells_missing = int(X.isna().sum().sum())

    facts = {
        "n_rows": n, "n_features": len(ALL_FEATURES), "n_numeric": len(NUMERIC_FEATURES),
        "n_categorical": len(CATEGORICAL_FEATURES), "n_pos": n_pos, "n_neg": n_neg,
        "pos_rate": n_pos / n, "imbalance_ratio": n_neg / n_pos,
        "dup_full_rows": dup_full, "dup_full_groups": dup_groups,
        "dup_feature_rows": dup_feat, "conflicting_groups": conflicting_groups,
        "conflicting_rows": conflicting_rows, "rows_missing": rows_missing,
        "rows_missing_pct": 100 * rows_missing / n, "cells_missing": cells_missing,
    }
    rows = [
        ("Domain", "Socio-economic / census: 1994 US Current Population Survey extract (Kohavi & Becker, 1996)"),
        ("Source", "UCI ML Repository 'Adult' (id 2) via OpenML id 1590, version 2 (train+test files combined)"),
        ("Task", "Binary classification"),
        ("Target", "income_gt_50k = 1 if annual income >50K USD ('class' = '>50K'), else 0"),
        ("Samples (n)", f"{n}"),
        ("Features", f"{len(ALL_FEATURES)} ({len(NUMERIC_FEATURES)} numeric, {len(CATEGORICAL_FEATURES)} categorical)"),
        ("Numeric features", ", ".join(NUMERIC_FEATURES)),
        ("Categorical features", ", ".join(CATEGORICAL_FEATURES)),
        ("Class distribution", f"<=50K: {n_neg} ({100*n_neg/n:.2f}%); >50K: {n_pos} ({100*n_pos/n:.2f}%)"),
        ("Imbalance ratio (neg:pos)", f"{n_neg/n_pos:.2f} : 1"),
        ("Missing values", f"{cells_missing} cells in {rows_missing} rows ({100*rows_missing/n:.2f}%); "
                           "only workclass, occupation, native-country ('?' recoded to NaN)"),
        ("Exact duplicate rows (features + target)", f"{dup_full} redundant rows in {dup_groups} duplicate groups"),
        ("Duplicate feature vectors", f"{dup_feat} redundant rows; {conflicting_groups} groups ({conflicting_rows} rows) "
                                      "share identical features but carry different labels"),
    ]
    return pd.DataFrame(rows, columns=["Property", "Value"]), facts


def build_column_table(X: pd.DataFrame) -> pd.DataFrame:
    n = len(X)
    rows = []
    for col in ALL_FEATURES:
        s = X[col]
        miss = int(s.isna().sum())
        row = {
            "Feature": col,
            "Type": "numeric (int)" if col in NUMERIC_FEATURES else "categorical",
            "Unique": int(s.nunique(dropna=True)),
            "Missing (n)": miss,
            "Missing (%)": round(100 * miss / n, 2),
        }
        if col in NUMERIC_FEATURES:
            n_out, lo, hi = _iqr_outliers(s)
            row.update({
                "Min": s.min(), "Median": s.median(), "Max": s.max(),
                "Skewness": round(float(stats.skew(s)), 2),
                "Zeros (%)": round(100 * float((s == 0).mean()), 2),
                "IQR outliers (n)": n_out,
                "Most frequent level (%)": "--",
                "Levels <1% (n)": "--",
            })
        else:
            vc = s.value_counts(normalize=True)
            row.update({
                "Min": "--", "Median": "--", "Max": "--", "Skewness": "--", "Zeros (%)": "--",
                "IQR outliers (n)": "--",
                "Most frequent level (%)": f"{vc.index[0]} ({100*vc.iloc[0]:.1f})",
                "Levels <1% (n)": int((vc < 0.01).sum()),
            })
        rows.append(row)
    out = pd.DataFrame(rows)
    for c in ("Min", "Median", "Max"):
        out[c] = out[c].map(lambda v: v if isinstance(v, str) else f"{v:g}")
    return out


def build_anomaly_table(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, dict]:
    n = len(X)
    checks = []

    def add(name, mask_or_count, detail):
        cnt = int(mask_or_count.sum()) if hasattr(mask_or_count, "sum") else int(mask_or_count)
        checks.append({"Check": name, "Rows (n)": cnt, "Rows (%)": round(100 * cnt / n, 3), "Detail": detail})
        return cnt

    facts = {}
    facts["cg_99999"] = add("capital-gain = 99999 (maximum, repeated value)", X["capital-gain"] == 99999,
                            f"next-largest value = {X.loc[X['capital-gain'] < 99999, 'capital-gain'].max()}; "
                            f">50K rate in these rows = {100*y[X['capital-gain'] == 99999].mean():.1f}%")
    facts["cg_cl_both"] = add("capital-gain > 0 and capital-loss > 0", (X["capital-gain"] > 0) & (X["capital-loss"] > 0),
                              "both non-zero in the same record")
    facts["age_90"] = add("age = 90 (maximum value)", X["age"] == 90,
                          f"count at age 89 = {(X['age'] == 89).sum()}, at 88 = {(X['age'] == 88).sum()}")
    facts["hpw_99"] = add("hours-per-week = 99 (maximum value)", X["hours-per-week"] == 99,
                          f"count at 98 = {(X['hours-per-week'] == 98).sum()}")
    facts["hpw_lt5"] = add("hours-per-week < 5", X["hours-per-week"] < 5, "very low weekly hours")
    facts["husband_female"] = add("relationship = Husband and sex = Female",
                                  (X["relationship"] == "Husband") & (X["sex"] == "Female"),
                                  "relationship/sex inconsistency")
    facts["wife_male"] = add("relationship = Wife and sex = Male",
                             (X["relationship"] == "Wife") & (X["sex"] == "Male"),
                             "relationship/sex inconsistency")
    spouse_rel = X["relationship"].isin(["Husband", "Wife"])
    not_married = ~X["marital-status"].isin(["Married-civ-spouse", "Married-AF-spouse"])
    facts["spouse_not_married"] = add("relationship in {Husband, Wife} but marital-status not Married-*-spouse",
                                      spouse_rel & not_married, "relationship/marital-status inconsistency")
    occ_only = X["occupation"].isna() & X["workclass"].notna()
    facts["occ_missing_wc_present"] = add("occupation missing but workclass observed", occ_only,
                                          "workclass values: " + ", ".join(
                                              f"{k}={v}" for k, v in X.loc[occ_only, "workclass"].value_counts().items()))
    both = X["occupation"].isna() & X["workclass"].isna()
    facts["wc_occ_both_missing"] = add("workclass and occupation both missing", both,
                                       f"workclass missing total = {X['workclass'].isna().sum()}")
    facts["edu_young"] = add("age < 20 and education-num ≥ 13 (Bachelors or higher)",
                             (X["age"] < 20) & (X["education-num"] >= 13), "rare age/education combination (flagged for review)")
    return pd.DataFrame(checks), facts


def build_problematic_predictors(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, dict]:
    n = len(X)
    rows = []
    facts = {}

    # fnlwgt
    rho, _ = stats.spearmanr(X["fnlwgt"], y)
    pb, _ = stats.pointbiserialr(y, X["fnlwgt"])
    nu = X["fnlwgt"].nunique()
    facts.update(fnlwgt_unique=nu, fnlwgt_unique_pct=100 * nu / n, fnlwgt_spearman=rho)
    rows.append(("fnlwgt",
                 "CPS final sampling weight (survey-design variable, not a personal attribute)",
                 f"{nu} unique values ({100*nu/n:.1f}% of rows); Spearman rho with target = {rho:.4f}; "
                 f"point-biserial r = {pb:.4f}; skewness = {stats.skew(X['fnlwgt']):.2f}"))

    # education vs education-num
    pairs = X[["education", "education-num"]].drop_duplicates()
    n_edu, n_num = X["education"].nunique(), X["education-num"].nunique()
    one_to_one = (len(pairs) == n_edu == n_num)
    facts.update(edu_pairs=len(pairs), edu_levels=n_edu, edu_num_levels=n_num, edu_one_to_one=one_to_one)
    rows.append(("education / education-num",
                 "Redundant encodings of the same variable",
                 f"{n_edu} education levels, {n_num} education-num values, {len(pairs)} distinct pairs "
                 f"→ {'exact 1:1 mapping' if one_to_one else 'not 1:1'}"))

    # capital-gain / capital-loss
    for col in ("capital-gain", "capital-loss"):
        s = X[col]
        z = 100 * (s == 0).mean()
        pos_rate_nz = 100 * y[s > 0].mean()
        pos_rate_z = 100 * y[s == 0].mean()
        facts[f"{col}_zero_pct"] = z
        extra = f"; value 99999 in {(s == 99999).sum()} rows" if col == "capital-gain" else ""
        rows.append((col,
                     "Zero-inflated, heavy right tail",
                     f"{z:.2f}% zeros; skewness = {stats.skew(s):.2f}; max = {s.max()}{extra}; "
                     f">50K rate: {pos_rate_nz:.1f}% if >0 vs {pos_rate_z:.1f}% if 0"))

    # native-country
    vc = X["native-country"].value_counts()
    rare30 = int((vc < 30).sum())
    single = vc[vc < 30].index.tolist()
    facts.update(nc_levels=len(vc), nc_rare30=rare30, nc_top_pct=100 * vc.iloc[0] / vc.sum())
    rows.append(("native-country",
                 "High cardinality with rare levels",
                 f"{len(vc)} levels; '{vc.index[0]}' = {100*vc.iloc[0]/vc.sum():.1f}% of observed values; "
                 f"{rare30} levels with <30 rows (smallest: {vc.index[-1]} = {vc.iloc[-1]}); "
                 f"{X['native-country'].isna().sum()} missing"))

    # relationship / marital-status / sex associations
    v_rel_mar = cramers_v(X["relationship"], X["marital-status"])
    v_rel_sex = cramers_v(X["relationship"], X["sex"])
    v_edu = cramers_v(X["education"], X["education-num"].astype(str))
    facts.update(v_rel_mar=v_rel_mar, v_rel_sex=v_rel_sex, v_edu=v_edu)
    rows.append(("relationship / marital-status / sex",
                 "Strongly associated categorical predictors",
                 f"Cramér's V: relationship×marital-status = {v_rel_mar:.3f}; relationship×sex = {v_rel_sex:.3f}"))

    # workclass / occupation missingness
    miss = X["workclass"].isna() | X["occupation"].isna()
    r_m, r_o = 100 * y[miss].mean(), 100 * y[~miss].mean()
    facts.update(miss_pos_rate=r_m, obs_pos_rate=r_o)
    rows.append(("workclass / occupation (missingness)",
                 "Missingness associated with the target",
                 f"{miss.sum()} rows with either missing; >50K rate {r_m:.1f}% (missing) vs {r_o:.1f}% (observed)"))

    # sensitive attributes
    sex_rates = (100 * y.groupby(X["sex"]).mean()).round(1).to_dict()
    race_counts = (100 * X["race"].value_counts(normalize=True)).round(1).to_dict()
    facts.update(sex_rates=sex_rates)
    rows.append(("sex, race",
                 "Protected/sensitive attributes",
                 ">50K rate by sex: " + ", ".join(f"{k} {v}%" for k, v in sex_rates.items())
                 + "; race shares: " + ", ".join(f"{k} {v}%" for k, v in race_counts.items())))
    return pd.DataFrame(rows, columns=["Predictor(s)", "Issue", "Measured evidence"]), facts


def plot_numeric_distributions(X: pd.DataFrame, y: pd.Series):
    apply_style()
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6))
    for ax, col in zip(axes.ravel(), NUMERIC_FEATURES):
        s = X[col].astype(float)
        log = col in ("capital-gain", "capital-loss")
        if log:
            s = np.log1p(s)
            xlabel = f"log(1 + {col})"
            bins = np.linspace(0, s.max() + 1e-9, 41)
        elif col in ("age", "education-num", "hours-per-week"):
            step = 1 if col == "education-num" else 2
            bins = np.arange(s.min() - 0.5, s.max() + step + 0.5, step)
            xlabel = col
        else:
            bins = 40
            xlabel = col
        for cls, name, color in ((0, "<=50K", SERIES[0]), (1, ">50K", SERIES[1])):
            ax.hist(s[y == cls], bins=bins, density=True, histtype="step", linewidth=1.4,
                    color=color, label=f"{name} (n={int((y == cls).sum())})")
        if log:
            ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("density (log)" if log else "density")
        ax.set_title(col)
    axes[0, 0].legend(loc="upper right")
    fig.suptitle(f"Q1a – Numeric feature distributions by class (density, all {len(X):,} rows)",
                 color=TEXT_SECONDARY)
    fig.tight_layout()
    return save_figure(fig, "q1a_numeric_distributions")


def run() -> dict:
    X, y, df = load_adult()
    overview, f_over = build_overview(X, y, df)
    columns = build_column_table(X)
    anomalies, f_anom = build_anomaly_table(X, y)
    problematic, f_prob = build_problematic_predictors(X, y)

    save_table(overview, "q1a_audit_overview", "Q1a dataset audit: overview of UCI Adult.",
               col_format="p{0.32\\linewidth}p{0.62\\linewidth}")
    save_table(columns, "q1a_audit_columns", "Q1a dataset audit: per-column summary (all rows).",
               col_format="ll" + "r" * 3 + "r" * 6 + "lr", float_fmt="{:.2f}")
    save_table(anomalies, "q1a_audit_anomalies", "Q1a anomaly and consistency checks (all rows).",
               col_format="p{0.38\\linewidth}rrp{0.38\\linewidth}", float_fmt="{:.3f}")
    save_table(problematic, "q1a_problematic_predictors", "Q1a potentially problematic predictors with measured evidence.",
               col_format="p{0.18\\linewidth}p{0.25\\linewidth}p{0.52\\linewidth}")
    plot_numeric_distributions(X, y)

    meta = json.loads((PROCESSED_DIR / "adult_meta.json").read_text(encoding="utf-8"))
    facts = {**f_over, **f_anom, **f_prob,
             "missing_by_col": {c: int(X[c].isna().sum()) for c in ALL_FEATURES if X[c].isna().any()},
             "raw_target_values": meta.get("raw_target_values")}
    return facts


if __name__ == "__main__":
    from pprint import pprint
    pprint(run())
