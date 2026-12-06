"""Q2c – Validation evaluation of the finalized candidates + OOF threshold analysis.

Each finalized candidate (q2_final_configs.json) is refitted on the full
training split and evaluated once on the validation split. Decision
thresholds are chosen ONLY from out-of-fold (OOF) probabilities on the
training split (same 5 folds) and then applied unchanged to validation.
The test split is not used.

Outputs:
  q2c_validation_metrics, q2c_per_class_report, q2c_confusion_matrices.csv,
  q2c_threshold_analysis, q2c_nb_variants_validation  (CSV + LaTeX)
  figures q2c_confusion_matrices, q2c_roc_pr_curves, q2c_threshold_curves
  predictions/q2_val_proba.csv, predictions/q2_oof_proba.csv
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_curve, roc_curve
from sklearn.model_selection import cross_val_predict

from .plotting import SERIES, TEXT_PRIMARY, TEXT_SECONDARY, NEUTRAL, apply_style, plt, save_figure
from .q2_common import CLASS_NAMES, PRED_DIR, binary_metrics, build_candidate, load_cv, load_train_val
from .utils import save_table

THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)
ORDER = ["dummy", "logreg", "naive_bayes", "knn"]
N_JOBS = 4


def fit_and_predict(configs: dict, Xtr, ytr, Xva):
    fitted, val_proba = {}, {}
    for name in ORDER:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Bins whose width are too small")
            t0 = time.perf_counter()
            m = build_candidate(configs[name]).fit(Xtr, ytr)
            fit_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            val_proba[name] = m.predict_proba(Xva)[:, 1]
            pred_s = time.perf_counter() - t0
        configs[name].setdefault("timing", {}).update({"refit_train_s": fit_s, "predict_val_s": pred_s})
        fitted[name] = m
    return fitted, val_proba


def oof_probabilities(configs: dict, Xtr, ytr, cv) -> dict:
    oof = {}
    for name in ORDER:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Bins whose width are too small")
            oof[name] = cross_val_predict(build_candidate(configs[name]), Xtr, ytr, cv=cv,
                                          method="predict_proba", n_jobs=N_JOBS)[:, 1]
    return oof


def macro_f1_curve(y, proba) -> np.ndarray:
    return np.array([f1_score(y, (proba >= t).astype(int), average="macro", zero_division=0) for t in THRESHOLDS])


def run(configs: dict, nb_variant_configs: dict | None = None) -> dict:
    Xtr, ytr, Xva, yva = load_train_val()
    cv = load_cv(Xtr.index)
    fitted, val_proba = fit_and_predict(configs, Xtr, ytr, Xva)
    oof = oof_probabilities(configs, Xtr, ytr, cv)

    pd.DataFrame({"row_index": Xva.index, "y_true": yva, **{f"proba_{k}": v for k, v in val_proba.items()}}) \
        .to_csv(PRED_DIR / "q2_val_proba.csv", index=False)
    pd.DataFrame({"row_index": Xtr.index, "y_true": ytr, "fold": cv.test_fold,
                  **{f"oof_proba_{k}": v for k, v in oof.items()}}) \
        .to_csv(PRED_DIR / "q2_oof_proba.csv", index=False)

    # ---------------- validation metrics at the default threshold 0.5 ----------------
    rows, per_class, cms = [], [], []
    for name in ORDER:
        cfg = configs[name]
        m = binary_metrics(yva, val_proba[name], 0.5)
        cfg["validation"] = {k: (v if isinstance(v, int) else float(v)) for k, v in m.items()}
        rows.append({"Model": cfg["display_name"],
                     "CV Macro-F1 (train, mean ± SD)": f"{cfg['cv']['macro_f1_mean']:.4f} ± {cfg['cv']['macro_f1_std']:.4f}",
                     "Val Accuracy": m["Accuracy"], "Val Macro-F1": m["Macro-F1"],
                     "Val balanced acc.": m["Balanced accuracy"], "Val ROC-AUC": m["ROC-AUC"],
                     "Val PR-AUC": m["PR-AUC"]})
        for k, cls in enumerate(CLASS_NAMES):
            per_class.append({"Model": cfg["display_name"], "Class": cls,
                              "Precision": m[f"P({cls})"], "Recall": m[f"R({cls})"], "F1": m[f"F1({cls})"],
                              "Support": int((yva == k).sum())})
        cms.append({"Model": cfg["display_name"], "TN": m["TN"], "FP": m["FP"], "FN": m["FN"], "TP": m["TP"]})
    val_tbl = pd.DataFrame(rows)
    save_table(val_tbl, "q2c_validation_metrics",
               f"Q2c finalized candidates refitted on the training split and evaluated on the validation split "
               f"(n={len(yva)}), threshold 0.5. ROC-AUC/PR-AUC use the predicted probability of >50K.",
               col_format="ll" + "r" * 5)
    save_table(pd.DataFrame(per_class), "q2c_per_class_report",
               "Q2c per-class precision, recall and F1 on the validation split (threshold 0.5).",
               col_format="llrrrr")
    cm_df = pd.DataFrame(cms)
    save_table(cm_df, "q2c_confusion_matrices",
               "Q2c confusion-matrix counts on the validation split (positive class = >50K, threshold 0.5).",
               col_format="lrrrr")
    plot_confusion(configs, cm_df)
    plot_curves(configs, yva, val_proba)

    # ---------------- threshold analysis from OOF probabilities only ----------------
    th_rows, curves = [], {}
    for name in ORDER:
        cfg = configs[name]
        if name == "dummy":
            cfg["threshold"] = {"default": 0.5, "oof_macro_f1": None,
                                "note": "constant probability; threshold analysis not applicable"}
            continue
        curve = macro_f1_curve(ytr, oof[name])
        curves[name] = curve
        best_t = float(THRESHOLDS[int(np.argmax(curve))])
        m05, mt = binary_metrics(yva, val_proba[name], 0.5), binary_metrics(yva, val_proba[name], best_t)
        oof05 = f1_score(ytr, (oof[name] >= 0.5).astype(int), average="macro")
        cfg["threshold"] = {"default": 0.5, "oof_macro_f1": best_t,
                            "rule": "argmax of OOF Macro-F1 over thresholds 0.05..0.95 (step 0.01), training split only"}
        cfg["validation_at_oof_threshold"] = {k: float(v) for k, v in mt.items()}
        th_rows.append({"Model": cfg["display_name"], "OOF Macro-F1 @0.5": oof05,
                        "OOF-selected threshold": best_t, "OOF Macro-F1 @selected": float(curve.max()),
                        "Val Macro-F1 @0.5": m05["Macro-F1"], "Val Macro-F1 @selected": mt["Macro-F1"],
                        "Val Accuracy @0.5": m05["Accuracy"], "Val Accuracy @selected": mt["Accuracy"],
                        "Val R(>50K) @0.5": m05["R(>50K)"], "Val R(>50K) @selected": mt["R(>50K)"]})
    th_tbl = pd.DataFrame(th_rows)
    save_table(th_tbl, "q2c_threshold_analysis",
               "Q2c decision-threshold analysis: threshold maximising out-of-fold Macro-F1 on the training split "
               "(same 5 folds), then applied unchanged to the validation split.",
               col_format="l" + "r" * 9, float_fmt="{:.4f}")
    plot_thresholds(configs, curves)

    # ---------------- NB representations on validation ----------------
    nb_tbl = None
    if nb_variant_configs:
        nb_rows = []
        for label, c in nb_variant_configs.items():
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Bins whose width are too small")
                p = build_candidate(c).fit(Xtr, ytr).predict_proba(Xva)[:, 1]
            m = binary_metrics(yva, p)
            nb_rows.append({"Representation": label, "Model": c["estimator"],
                            "Smoothing": ", ".join(f"{k}={v}" for k, v in c["params"].items()),
                            "CV Macro-F1": f"{c['cv_macro_f1_mean']:.4f} ± {c['cv_macro_f1_std']:.4f}",
                            "Val Macro-F1": m["Macro-F1"], "Val ROC-AUC": m["ROC-AUC"], "Val PR-AUC": m["PR-AUC"]})
        nb_tbl = pd.DataFrame(nb_rows)
        save_table(nb_tbl, "q2c_nb_variants_validation",
                   "Q2c Naive Bayes representations: best candidate per representation (selected by CV), "
                   "refitted on the training split and evaluated on the validation split.",
                   col_format="p{0.27\\linewidth}lllrrr")
    return {"validation": val_tbl, "threshold": th_tbl, "nb_variants": nb_tbl, "val_proba": val_proba,
            "oof": oof, "fitted": fitted}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_confusion(configs, cm_df):
    apply_style()
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3))
    for ax, (_, r) in zip(axes, cm_df.iterrows()):
        mat = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]])
        row_share = mat / mat.sum(axis=1, keepdims=True)
        ax.imshow(row_share, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{mat[i, j]:,}\n({100*row_share[i, j]:.1f}%)", ha="center", va="center",
                        fontsize=8.5, color="white" if row_share[i, j] > 0.6 else TEXT_PRIMARY)
        ax.set_xticks([0, 1], [f"pred {c}" for c in CLASS_NAMES])
        ax.set_yticks([0, 1], [f"true {c}" for c in CLASS_NAMES])
        ax.set_title(r["Model"])
        ax.grid(False)
    fig.suptitle("Q2c – Confusion matrices on the validation split (threshold 0.5; % of true class)",
                 color=TEXT_SECONDARY)
    fig.tight_layout()
    return save_figure(fig, "q2c_confusion_matrices")


def plot_curves(configs, yva, val_proba):
    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    colors = {"logreg": SERIES[0], "naive_bayes": SERIES[1], "knn": SERIES[2], "dummy": NEUTRAL}
    for name in ["logreg", "naive_bayes", "knn", "dummy"]:
        p = val_proba[name]
        m = binary_metrics(yva, p)
        fpr, tpr, _ = roc_curve(yva, p)
        prec, rec, _ = precision_recall_curve(yva, p)
        ls = "--" if name == "dummy" else "-"
        label = configs[name]["display_name"]
        ax1.plot(fpr, tpr, color=colors[name], ls=ls, lw=1.8, label=f"{label} (AUC {m['ROC-AUC']:.3f})")
        ax2.plot(rec, prec, color=colors[name], ls=ls, lw=1.8, label=f"{label} (AP {m['PR-AUC']:.3f})")
    ax1.set_xlabel("False positive rate")
    ax1.set_ylabel("True positive rate (recall >50K)")
    ax1.set_title("ROC curve")
    ax1.legend(loc="lower right", fontsize=7.5)
    ax2.set_xlabel("Recall (>50K)")
    ax2.set_ylabel("Precision (>50K)")
    ax2.set_title("Precision–recall curve")
    ax2.set_ylim(0, 1.02)
    ax2.legend(loc="upper right", fontsize=7.5)
    fig.suptitle(f"Q2c – Validation split (n={len(yva):,}, positive class >50K)", color=TEXT_SECONDARY)
    fig.tight_layout()
    return save_figure(fig, "q2c_roc_pr_curves")


def plot_thresholds(configs, curves):
    apply_style()
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    colors = {"logreg": SERIES[0], "naive_bayes": SERIES[1], "knn": SERIES[2]}
    for name, curve in curves.items():
        t = configs[name]["threshold"]["oof_macro_f1"]
        ax.plot(THRESHOLDS, curve, color=colors[name], label=f"{configs[name]['display_name']} (selected t={t:.2f})")
        ax.scatter([t], [curve.max()], color=colors[name], s=40, zorder=3, edgecolor="white", linewidth=1.5)
    ax.axvline(0.5, color=NEUTRAL, lw=1, ls=":")
    ax.text(0.505, ax.get_ylim()[1] - 0.012, "t = 0.5", color=TEXT_SECONDARY, fontsize=8, va="top")
    ax.set_xlabel("decision threshold on P(>50K)")
    ax.set_ylabel("out-of-fold Macro-F1 (training split)")
    ax.set_title("Q2c – Threshold selection from OOF probabilities only", color=TEXT_SECONDARY)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    return save_figure(fig, "q2c_threshold_curves")
