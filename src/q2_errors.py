"""Q2e – Misclassified validation examples and subgroup error rates (facts only).

The analysed model is the finalized non-dummy candidate with the highest mean
CV Macro-F1 (selection uses training-split CV only). Predictions use the
default threshold 0.5. Only validation labels are used; the test split is not loaded.

Outputs:
  q2e_misclassified_all.csv         every misclassified validation row (features, y, ŷ, P(>50K), type)
  q2e_misclassified_examples        24 rows: the 12 most confident FP and the 12 most confident FN
  q2e_subgroup_errors               error / FP / FN rates by subgroup
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ALL_FEATURES, TABLES_DIR
from .q2_common import load_train_val
from .utils import df_to_latex, save_table

N_PER_TYPE = 12
AGE_BINS = [16, 25, 35, 45, 55, 65, 120]
AGE_LABELS = ["17-25", "26-35", "36-45", "46-55", "56-65", "66+"]
HOURS_BINS = [0, 34, 40, 50, 200]
HOURS_LABELS = ["<35", "35-40", "41-50", ">50"]
LATEX_COLS = ["row_index", "age", "workclass", "education", "marital-status", "occupation", "relationship",
              "sex", "capital-gain", "capital-loss", "hours-per-week", "true", "pred", "P(>50K)", "type"]


def select_model(configs: dict) -> str:
    cands = {k: v for k, v in configs.items() if k != "dummy"}
    return max(cands, key=lambda k: cands[k]["cv"]["macro_f1_mean"])


def _subgroup_rows(var: str, groups: pd.Series, y: np.ndarray, pred: np.ndarray) -> list[dict]:
    rows = []
    for level in groups.dropna().unique().tolist():
        m = (groups == level).to_numpy()
        yt, yp = y[m], pred[m]
        fp = int(((yp == 1) & (yt == 0)).sum())
        fn = int(((yp == 0) & (yt == 1)).sum())
        neg, pos = int((yt == 0).sum()), int((yt == 1).sum())
        rows.append({"Variable": var, "Level": str(level), "n": int(m.sum()),
                     ">50K share (%)": 100 * yt.mean(),
                     "Error rate (%)": 100 * (yt != yp).mean(),
                     "FP": fp, "FN": fn,
                     "FPR (%)": 100 * fp / neg if neg else np.nan,
                     "FNR (%)": 100 * fn / pos if pos else np.nan})
    return rows


def run(configs: dict, val_proba: dict) -> dict:
    _, _, Xva, yva = load_train_val()
    name = select_model(configs)
    proba = val_proba[name]
    pred = (proba >= 0.5).astype(int)

    df = Xva.copy()
    df.insert(0, "row_index", Xva.index)
    df["true"] = np.where(yva == 1, ">50K", "<=50K")
    df["pred"] = np.where(pred == 1, ">50K", "<=50K")
    df["P(>50K)"] = proba
    df["type"] = np.where((pred == 1) & (yva == 0), "FP", np.where((pred == 0) & (yva == 1), "FN", "correct"))
    wrong = df[df["type"] != "correct"].copy()
    wrong["confidence_of_error"] = np.where(wrong["type"] == "FP", wrong["P(>50K)"], 1 - wrong["P(>50K)"])
    wrong.sort_values("confidence_of_error", ascending=False).to_csv(
        TABLES_DIR / "q2e_misclassified_all.csv", index=False, encoding="utf-8-sig")

    fp = wrong[wrong["type"] == "FP"].nlargest(N_PER_TYPE, "P(>50K)")
    fn = wrong[wrong["type"] == "FN"].nsmallest(N_PER_TYPE, "P(>50K)")
    ex = pd.concat([fp, fn])[["row_index"] + ALL_FEATURES + ["true", "pred", "P(>50K)", "type"]]
    ex.to_csv(TABLES_DIR / "q2e_misclassified_examples.csv", index=False, encoding="utf-8-sig")
    ex_tex = ex[LATEX_COLS].copy()
    ex_tex["P(>50K)"] = ex_tex["P(>50K)"].map(lambda v: f"{v:.3f}")
    ex_tex = ex_tex.fillna("NaN")
    (TABLES_DIR / "q2e_misclassified_examples.tex").write_text(df_to_latex(
        ex_tex, caption=f"Q2e misclassified validation examples of {configs[name]['display_name']} "
                        f"(threshold 0.5): the {N_PER_TYPE} false positives with the highest and the {N_PER_TYPE} false "
                        "negatives with the lowest P(>50K). fnlwgt, race and native-country are in the CSV.",
        label="tab:q2e_misclassified_examples", col_format="r" + "l" * (len(LATEX_COLS) - 1)), encoding="utf-8")

    # ---------------- subgroup error rates ----------------
    rows = _subgroup_rows("all rows", pd.Series("all", index=Xva.index), yva, pred)
    rows += _subgroup_rows("capital-gain > 0", pd.Series(np.where(Xva["capital-gain"] > 0, "yes", "no"),
                                                         index=Xva.index), yva, pred)
    rows += _subgroup_rows("any missing value", pd.Series(np.where(Xva.isna().any(axis=1), "yes", "no"),
                                                          index=Xva.index), yva, pred)
    rows += _subgroup_rows("occupation", Xva["occupation"].fillna("(missing)"), yva, pred)
    rows += _subgroup_rows("marital-status", Xva["marital-status"].fillna("(missing)"), yva, pred)
    rows += _subgroup_rows("hours-per-week", pd.cut(Xva["hours-per-week"], HOURS_BINS, labels=HOURS_LABELS)
                           .astype(str), yva, pred)
    rows += _subgroup_rows("age", pd.cut(Xva["age"], AGE_BINS, labels=AGE_LABELS).astype(str), yva, pred)
    sub = pd.DataFrame(rows)
    order = {"hours-per-week": HOURS_LABELS, "age": AGE_LABELS, "capital-gain > 0": ["no", "yes"],
             "any missing value": ["no", "yes"]}
    sub["_o"] = [order[v].index(l) if v in order else 0 for v, l in zip(sub["Variable"], sub["Level"])]
    sub["_n"] = -sub["n"]
    var_order = {v: i for i, v in enumerate(sub["Variable"].unique())}
    sub["_v"] = sub["Variable"].map(var_order)
    sub = sub.sort_values(["_v", "_o", "_n"]).drop(columns=["_o", "_n", "_v"]).reset_index(drop=True)
    save_table(sub, "q2e_subgroup_errors",
               f"Q2e validation error rates by subgroup for {configs[name]['display_name']} (threshold 0.5). "
               "FPR = share of true <=50K predicted >50K; FNR = share of true >50K predicted <=50K.",
               col_format="llrrrrrrr", float_fmt="{:.2f}", longtable=True)
    facts = {"model": name, "n_wrong": int(len(wrong)), "n_fp": int((wrong["type"] == "FP").sum()),
             "n_fn": int((wrong["type"] == "FN").sum()), "n_val": int(len(yva))}
    return {"facts": facts, "examples": ex, "subgroups": sub}
