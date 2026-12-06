"""Q2d – Controlled class-imbalance interventions.

For each finalized non-dummy candidate, only the imbalance handling is changed;
all other hyperparameters stay as selected in Q2b.
  none          no re-weighting (LR: class_weight=None; NB: priors estimated from data)
  balanced      LR: class_weight='balanced'; NB: uniform class prior (the NB analogue);
                k-NN: not applicable (no class-weight parameter)
  oversample    random oversampling of the minority class, applied ONLY to the
                training folds (CV) or the training split (validation); the
                held-out fold / validation split is never resampled
Evaluation: the same 5 CV folds of the training split (mean ± SD) and the
validation split (model refitted on the training split). Threshold 0.5.
"""
from __future__ import annotations

import copy
import warnings

import numpy as np
import pandas as pd

from .config import SEED, TABLES_DIR
from .plotting import SERIES, TEXT_SECONDARY, apply_style, plt, save_figure
from .q2_common import binary_metrics, build_candidate, load_cv, load_train_val, random_oversample
from .utils import save_table

MODELS = ["logreg", "naive_bayes", "knn"]
METRIC_COLS = ["Accuracy", "Macro-F1", "Balanced accuracy", "P(<=50K)", "R(<=50K)", "F1(<=50K)",
               "P(>50K)", "R(>50K)", "F1(>50K)", "FPR", "FNR"]


def _variant(cfg: dict, intervention: str) -> dict | None:
    c = copy.deepcopy(cfg)
    est = c["estimator"]
    if intervention in ("none", "oversample"):
        if est == "LogisticRegression":
            c["params"]["class_weight"] = None
        elif est == "GaussianNB":
            c["params"]["priors"] = None
        elif est in ("BernoulliNB", "CategoricalNB"):
            c["params"]["class_prior"] = None
        return c
    if intervention == "balanced":
        if est == "LogisticRegression":
            c["params"]["class_weight"] = "balanced"
        elif est == "GaussianNB":
            c["params"]["priors"] = [0.5, 0.5]
        elif est in ("BernoulliNB", "CategoricalNB"):
            c["params"]["class_prior"] = [0.5, 0.5]
        else:
            return None
        return c
    raise ValueError(intervention)


INTERVENTION_LABEL = {"none": "none", "balanced": "class_weight='balanced' / uniform NB prior",
                      "oversample": "random oversampling (training rows only)"}


def _fit_predict(cfg, Xtr, ytr, Xte, train_idx, oversample: bool, seed: int):
    idx = random_oversample(train_idx, ytr, seed) if oversample else train_idx
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Bins whose width are too small")
        m = build_candidate(cfg).fit(Xtr.iloc[idx], ytr[idx])
        return m.predict_proba(Xte)[:, 1], idx


def run(configs: dict) -> dict:
    Xtr, ytr, Xva, yva = load_train_val()
    cv = load_cv(Xtr.index)
    folds = list(cv.split())
    cv_rows, val_rows, sizes = [], [], []
    for name in MODELS:
        for intervention in ("none", "balanced", "oversample"):
            cfg = _variant(configs[name], intervention)
            if cfg is None:
                continue
            over = intervention == "oversample"
            # ---- CV on identical folds; resampling inside the training folds only ----
            for k, (tr, te) in enumerate(folds):
                proba, used = _fit_predict(cfg, Xtr, ytr, Xtr.iloc[te], tr, over, SEED + k)
                cv_rows.append({"model": configs[name]["display_name"], "intervention": intervention,
                                "fold": k, **binary_metrics(ytr[te], proba)})
                if k == 0:
                    sizes.append({"Model": configs[name]["display_name"],
                                  "Intervention": INTERVENTION_LABEL[intervention],
                                  "Fold-0 training rows": len(used),
                                  "Fold-0 training >50K share (%)": round(100 * ytr[used].mean(), 2)})
            # ---- validation: refit on the (possibly resampled) training split ----
            proba, used = _fit_predict(cfg, Xtr, ytr, Xva, np.arange(len(ytr)), over, SEED)
            val_rows.append({"Model": configs[name]["display_name"], "Intervention": INTERVENTION_LABEL[intervention],
                             "Training rows": len(used), **binary_metrics(yva, proba)})

    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(TABLES_DIR / "q2d_imbalance_cv_per_fold.csv", index=False)
    agg = []
    for (model, inter), g in cv_df.groupby(["model", "intervention"], sort=False):
        row = {"Model": model, "Intervention": INTERVENTION_LABEL[inter]}
        for c in ["Macro-F1", "Accuracy", "R(<=50K)", "R(>50K)", "F1(>50K)", "ROC-AUC"]:
            row[c] = f"{g[c].mean():.4f} ± {g[c].std(ddof=1):.4f}"
        agg.append(row)
    cv_tbl = pd.DataFrame(agg)
    save_table(cv_tbl, "q2d_imbalance_cv",
               "Q2d imbalance interventions: 5-fold CV on the training split (identical folds; oversampling "
               "applied to training folds only), mean ± SD, threshold 0.5.",
               col_format="lp{0.22\\linewidth}llllll")

    val_df = pd.DataFrame(val_rows)
    classwise = val_df[["Model", "Intervention", "Training rows", "Accuracy", "Macro-F1",
                        "R(<=50K)", "R(>50K)", "P(<=50K)", "P(>50K)", "F1(<=50K)", "F1(>50K)",
                        "FP", "FN", "FPR", "FNR"]].rename(columns={
        "FPR": "Error rate <=50K (FPR)", "FNR": "Error rate >50K (FNR)"})
    save_table(classwise, "q2d_imbalance_classwise_validation",
               f"Q2d class-wise errors on the validation split (n={len(yva)}; {int(yva.sum())} >50K) for each "
               "imbalance intervention (threshold 0.5).",
               col_format="lp{0.16\\linewidth}r" + "r" * 12, float_fmt="{:.4f}")
    save_table(pd.DataFrame(sizes), "q2d_resampling_sizes",
               "Q2d training-set size and class share after each intervention (CV fold 0 shown; held-out rows untouched).",
               col_format="lp{0.35\\linewidth}rr")
    plot_classwise(classwise)
    return {"cv": cv_tbl, "validation": classwise}


def plot_classwise(df: pd.DataFrame):
    apply_style()
    fig, ax = plt.subplots(figsize=(10, 4.2))
    short_model = {"Logistic Regression": "LogReg", "Naive Bayes": "Naive Bayes", "k-NN": "k-NN"}
    short_inter = {"none": "none", "class_weight='balanced' / uniform NB prior": "balanced*",
                   "random oversampling (training rows only)": "oversampling"}
    labels = [f"{short_model[m]}\n{short_inter[i]}" for m, i in zip(df["Model"], df["Intervention"])]
    x = np.arange(len(df))
    w = 0.38
    b1 = ax.bar(x - w / 2 - 0.01, df["Error rate <=50K (FPR)"], width=w, color=SERIES[0],
                label="<=50K misclassified (FPR)")
    b2 = ax.bar(x + w / 2 + 0.01, df["Error rate >50K (FNR)"], width=w, color=SERIES[1],
                label=">50K misclassified (FNR)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008, f"{b.get_height():.2f}",
                    ha="center", va="bottom", fontsize=7, color=TEXT_SECONDARY)
    ax.set_xticks(x, labels, fontsize=7.5)
    ax.set_ylabel("class-wise error rate (validation)")
    ax.set_ylim(0, min(1.0, max(df["Error rate >50K (FNR)"].max(), df["Error rate <=50K (FPR)"].max()) + 0.1))
    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    ax.set_title("Q2d – Class-wise validation error under imbalance interventions (threshold 0.5)",
                 color=TEXT_SECONDARY)
    fig.text(0.01, 0.005, "* balanced = class_weight='balanced' for Logistic Regression, uniform class prior for "
             "Naive Bayes; oversampling is applied to training rows only.", fontsize=7.5, color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return save_figure(fig, "q2d_classwise_errors")
