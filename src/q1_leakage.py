"""Q1d – Controlled leakage demonstration on the training split (5-fold CV).

All procedures use the *same* StratifiedKFold folds (seed 42) of the training
split and the same classifier (LogisticRegression, C=1). Validation and test
splits are not used. Procedures marked "INVALID – demonstration only" are
deliberately wrong and exist only to measure the effect of leakage.

Scenario A – preprocessing + feature selection (real Adult features)
  A0 VALID   impute/scale/one-hot fitted in-fold, no selection (reference)
  A1 VALID   impute/scale/one-hot + SelectKBest(f_classif, k) fitted in-fold
  A2 INVALID impute/scale/one-hot + SelectKBest fitted once on ALL training rows
             (held-out folds included), then CV of the classifier only
Scenario B – controlled null: the same as A1/A2 on pure Gaussian noise features
  B1 VALID   StandardScaler + SelectKBest fitted in-fold
  B2 INVALID StandardScaler + SelectKBest fitted on ALL training rows
Scenario C – target-derived feature (target encoding of fnlwgt as an identifier-like key)
  C1 VALID   A0 + TargetEncoder(fnlwgt) fitted in-fold (internal cross-fitting)
  C2 INVALID A0 + mean target per fnlwgt value computed on ALL training rows
             (each row's own label included)
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder

from .config import ALL_FEATURES, CV_FOLDS, SEED, SPLITS_DIR, TABLES_DIR
from .plotting import SERIES, TEXT_SECONDARY, apply_style, plt, save_figure
from .preprocessing import build_preprocessor
from .splits import get_split_data
from .utils import save_table

K_SELECT = 10          # features kept by SelectKBest in scenario A
N_NOISE = 2000         # pure-noise features in scenario B
K_NOISE = 20           # features kept by SelectKBest in scenario B
INVALID = "INVALID – demonstration only"
VALID = "VALID"


def _clf():
    return LogisticRegression(max_iter=3000, random_state=SEED)


def _metrics(y, proba) -> dict:
    pred = (proba >= 0.5).astype(int)
    return {"ROC-AUC": roc_auc_score(y, proba), "PR-AUC": average_precision_score(y, proba),
            "Accuracy": accuracy_score(y, pred), "Macro-F1": f1_score(y, pred, average="macro")}


def get_folds(y: np.ndarray):
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    return list(skf.split(np.zeros(len(y)), y))


def save_fold_assignment(train_index: pd.Index, folds) -> None:
    fold_id = np.empty(len(train_index), dtype=int)
    for k, (_, te) in enumerate(folds):
        fold_id[te] = k
    pd.DataFrame({"row_index": train_index.to_numpy(), "fold": fold_id}).to_csv(
        SPLITS_DIR / "train_cv5_folds.csv", index=False)


def cv_valid(pipe, X, y, folds):
    """Every fitted step is re-fitted on the training folds only."""
    out = []
    for tr, te in folds:
        m = clone(pipe).fit(X.iloc[tr] if hasattr(X, "iloc") else X[tr], y[tr])
        proba = m.predict_proba(X.iloc[te] if hasattr(X, "iloc") else X[te])[:, 1]
        out.append(_metrics(y[te], proba))
    return out


def cv_on_pretransformed(Z, y, folds):
    """Classifier is fitted per fold, but Z was produced using all rows (leaky)."""
    out = []
    for tr, te in folds:
        m = _clf().fit(Z[tr], y[tr])
        out.append(_metrics(y[te], m.predict_proba(Z[te])[:, 1]))
    return out


def run() -> dict:
    t_start = time.perf_counter()
    data = get_split_data()
    Xtr, ytr_s = data["train"]
    y = ytr_s.to_numpy()
    X = Xtr.reset_index(drop=True)
    folds = get_folds(y)
    save_fold_assignment(Xtr.index, folds)

    results: dict[tuple[str, str, str], list[dict]] = {}

    # ---------------- Scenario A ----------------
    a0 = Pipeline([("preprocess", build_preprocessor("linear")), ("model", _clf())])
    results[("A: scaling + feature selection", "A0 in-fold preprocessing, all features", VALID)] = cv_valid(a0, X, y, folds)
    a1 = Pipeline([("preprocess", build_preprocessor("linear")),
                   ("select", SelectKBest(f_classif, k=K_SELECT)), ("model", _clf())])
    results[("A: scaling + feature selection", f"A1 in-fold preprocessing + SelectKBest(k={K_SELECT})", VALID)] = cv_valid(a1, X, y, folds)
    leaky = Pipeline([("preprocess", build_preprocessor("linear")), ("select", SelectKBest(f_classif, k=K_SELECT))])
    Z = leaky.fit_transform(X, y)                       # <-- fitted on ALL training rows (INVALID)
    results[("A: scaling + feature selection",
             f"A2 preprocessing + SelectKBest(k={K_SELECT}) fitted on all rows", INVALID)] = cv_on_pretransformed(Z, y, folds)
    sel_valid = [set(np.flatnonzero(clone(a1).fit(X.iloc[tr], y[tr]).named_steps["select"].get_support()))
                 for tr, _ in folds]
    sel_all = set(np.flatnonzero(leaky.named_steps["select"].get_support()))

    # ---------------- Scenario B (controlled null) ----------------
    rng = np.random.default_rng(SEED)
    noise = rng.standard_normal((len(y), N_NOISE), dtype=np.float32)
    b1 = Pipeline([("scale", StandardScaler()), ("select", SelectKBest(f_classif, k=K_NOISE)), ("model", _clf())])
    results[("B: pure-noise features (null control)",
             f"B1 in-fold scaling + SelectKBest(k={K_NOISE}) of {N_NOISE} noise features", VALID)] = cv_valid(b1, noise, y, folds)
    Zn = Pipeline([("scale", StandardScaler()), ("select", SelectKBest(f_classif, k=K_NOISE))]).fit_transform(noise, y)
    results[("B: pure-noise features (null control)",
             f"B2 scaling + SelectKBest(k={K_NOISE}) fitted on all rows", INVALID)] = cv_on_pretransformed(Zn, y, folds)
    del noise, Zn

    # ---------------- Scenario C (target-derived feature) ----------------
    Xc = X.copy()
    Xc["fnlwgt_key"] = Xc["fnlwgt"]
    c1_prep = ColumnTransformer([
        ("base", build_preprocessor("linear"), ALL_FEATURES),
        ("te", Pipeline([("encode", TargetEncoder(
            target_type="binary",
            # seeded splitter: the default (shuffle=True, random_state=None) is not reproducible
            cv=StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED))),
                         ("scale", StandardScaler())]), ["fnlwgt_key"]),
    ])
    c1 = Pipeline([("preprocess", c1_prep), ("model", _clf())])
    results[("C: target-derived feature", "C1 A0 + TargetEncoder(fnlwgt) fitted in-fold", VALID)] = cv_valid(c1, Xc, y, folds)

    Xl = X.copy()
    Xl["fnlwgt_target_mean_all_rows"] = pd.Series(y).groupby(X["fnlwgt"]).transform("mean").to_numpy()  # INVALID
    c2_prep = ColumnTransformer([
        ("base", build_preprocessor("linear"), ALL_FEATURES),
        ("leak", StandardScaler(), ["fnlwgt_target_mean_all_rows"]),
    ])
    c2 = Pipeline([("preprocess", c2_prep), ("model", _clf())])
    results[("C: target-derived feature",
             "C2 A0 + mean target per fnlwgt value computed on all rows", INVALID)] = cv_valid(c2, Xl, y, folds)
    leak_feat = Xl["fnlwgt_target_mean_all_rows"].to_numpy()
    own_label_share = float(np.mean(leak_feat == y))
    singleton_share = float(np.mean(X["fnlwgt"].map(X["fnlwgt"].value_counts()).to_numpy() == 1))

    # ---------------- tables ----------------
    per_fold = []
    for (scen, proc, status), folds_res in results.items():
        for k, r in enumerate(folds_res):
            per_fold.append({"Scenario": scen, "Procedure": proc, "Status": status, "Fold": k, **r})
    per_fold = pd.DataFrame(per_fold)
    per_fold.to_csv(TABLES_DIR / "q1d_leakage_per_fold.csv", index=False, encoding="utf-8-sig")

    metrics = ["ROC-AUC", "PR-AUC", "Accuracy", "Macro-F1"]
    valid_ref = {"A": "A1", "B": "B1", "C": "C1"}
    summary = []
    for (scen, proc, status), _ in results.items():
        g = per_fold[(per_fold["Procedure"] == proc)]
        row = {"Scenario": scen, "Procedure": proc, "Status": status}
        for m in metrics:
            row[m] = f"{g[m].mean():.4f} ± {g[m].std(ddof=1):.4f}"
        ref_proc = next(p for (s, p, st) in results if p.startswith(valid_ref[proc[0]]))
        ref = per_fold[per_fold["Procedure"] == ref_proc].set_index("Fold")
        cur = g.set_index("Fold")
        diff = cur["ROC-AUC"] - ref["ROC-AUC"]
        row["ΔROC-AUC (paired, mean ± SD)"] = (
            "reference" if proc == ref_proc
            else f"{diff.mean():+.4f} ± {diff.std(ddof=1):.4f} (vs {valid_ref[proc[0]]})")
        summary.append(row)
    summary = pd.DataFrame(summary)
    save_table(summary, "q1d_leakage_results",
               f"Q1d controlled leakage demonstration: {CV_FOLDS}-fold stratified CV on the training split "
               f"(n={len(y)}), identical folds for every procedure, mean ± SD over folds. "
               "Rows marked INVALID are deliberately wrong and used only to demonstrate leakage.",
               col_format="p{0.13\\linewidth}p{0.25\\linewidth}p{0.1\\linewidth}lllll")

    details = pd.DataFrame([
        {"Quantity": "Training rows used for CV", "Value": len(y)},
        {"Quantity": "CV folds (StratifiedKFold, shuffle, seed 42)", "Value": CV_FOLDS},
        {"Quantity": "Held-out fold sizes", "Value": ", ".join(str(len(te)) for _, te in folds)},
        {"Quantity": "A: encoded columns before selection", "Value": len(leaky.named_steps["select"].get_support())},
        {"Quantity": "A: size of symmetric difference between all-rows selection and in-fold selection (per fold)",
         "Value": ", ".join(str(len(sel_all ^ s)) for s in sel_valid)},
        {"Quantity": "B: noise features / kept by SelectKBest", "Value": f"{N_NOISE} / {K_NOISE}"},
        {"Quantity": "C: distinct fnlwgt values in training split", "Value": int(X["fnlwgt"].nunique())},
        {"Quantity": "C: rows whose fnlwgt value occurs only once in the training split",
         "Value": f"{100*singleton_share:.2f}%"},
        {"Quantity": "C: rows whose leaky feature equals their own label exactly (0 or 1)",
         "Value": f"{100*own_label_share:.2f}%"},
    ])
    save_table(details, "q1d_leakage_details", "Q1d leakage demonstration: set-up details and diagnostics.",
               col_format="p{0.6\\linewidth}l")

    plot_leakage(per_fold)
    return {"summary": summary, "details": details, "seconds": time.perf_counter() - t_start}


def plot_leakage(per_fold: pd.DataFrame):
    apply_style()
    procs = per_fold["Procedure"].drop_duplicates().tolist()
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    ypos = np.arange(len(procs))[::-1]
    for yp, proc in zip(ypos, procs):
        g = per_fold[per_fold["Procedure"] == proc]
        color = SERIES[1] if g["Status"].iloc[0] == INVALID else SERIES[0]
        ax.scatter(g["ROC-AUC"], np.full(len(g), yp), s=22, color=color, alpha=0.6, edgecolor="white", linewidth=0.8)
        ax.scatter([g["ROC-AUC"].mean()], [yp], s=90, marker="|", color=color, linewidth=2.5)
    ax.set_yticks(ypos, [p if len(p) < 75 else p[:72] + "..." for p in procs])
    ax.set_xlabel("ROC-AUC per held-out fold (bar = mean)")
    ax.scatter([], [], color=SERIES[0], label=VALID)
    ax.scatter([], [], color=SERIES[1], label=INVALID)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax.set_title("Q1d – Leakage demonstration (5-fold CV on training split, identical folds)", color=TEXT_SECONDARY)
    fig.tight_layout()
    return save_figure(fig, "q1d_leakage_auc")


if __name__ == "__main__":
    out = run()
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 70):
        for k, v in out.items():
            print(f"\n== {k} ==\n{v}")
