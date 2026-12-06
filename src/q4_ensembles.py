"""Q4c/d – Random-forest curves and tree correlation; boosting staged curves.

  q4c_rf_curves (CSV + LaTeX), figure q4c_rf_curves:
      train / 5-fold CV / OOB / validation Macro-F1 versus n_estimators (selected
      max_depth and max_features; trees added with warm_start, identical seeds).
  q4c_rf_tree_correlation (CSV + LaTeX):
      by max_features: mean pairwise Pearson correlation of the individual trees'
      P(>50K) on the validation split, mean single-tree error and the ensemble error.
  q4d_staged_curves.csv, q4d_staged_summary (CSV + LaTeX), figure q4d_boosting_staged:
      AdaBoost and gradient boosting, CV (5 saved folds) and validation Macro-F1
      versus the number of boosting stages (staged_predict), one line per learning rate.
All fits use the training split / training folds only; the test split is not loaded.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score

from .config import TABLES_DIR
from .plotting import SERIES, TEXT_SECONDARY, apply_style, plt, save_figure
from .q2_common import load_cv, load_train_val
from .q4_models import GRIDS, LABELS, N_JOBS, build_model
from .utils import save_table

RF_STEPS = [10, 25, 50, 100, 150, 200, 300, 400, 500]
CORR_MAX_FEATURES = ["sqrt", 0.25, 0.5, 1.0]


def _f1(y, p):
    return f1_score(y, p, average="macro")


# ---------------------------------------------------------------------------
# Random forest: train / CV / OOB / validation curves
# ---------------------------------------------------------------------------
def _rf_fold(params, X, y, tr, te, Xva=None, yva=None, oob=False):
    pipe = build_model("rf", {**params, "warm_start": True, "oob_score": oob, "n_estimators": RF_STEPS[0]})
    prep = clone(pipe[0]).fit(X.iloc[tr])
    Ztr, ytr_ = prep.transform(X.iloc[tr]), y[tr]
    Zte = prep.transform(X.iloc[te]) if te is not None else None
    Zva = prep.transform(Xva) if Xva is not None else None
    rf = pipe[-1]
    out = []
    for n in RF_STEPS:
        rf.set_params(n_estimators=n).fit(Ztr, ytr_)
        row = {"n_estimators": n, "train": _f1(ytr_, rf.predict(Ztr))}
        if te is not None:
            row["cv"] = _f1(y[te], rf.predict(Zte))
        if oob:
            dec = rf.oob_decision_function_
            ok = np.isfinite(dec).all(axis=1) & (dec.sum(axis=1) > 0)   # rows that received >= 1 OOB vote
            row["oob"] = _f1(ytr_[ok], dec[ok].argmax(axis=1))
            row["oob_rows_without_oob"] = int((~ok).sum())
            row["validation"] = _f1(yva, rf.predict(Zva))
        out.append(row)
    return out


def rf_curves(configs: dict) -> pd.DataFrame:
    Xtr, ytr, Xva, yva = load_train_val()
    params = {k: v for k, v in configs["rf"]["params"].items() if k != "n_estimators"}
    folds = list(load_cv(Xtr.index).split(Xtr))
    jobs = [delayed(_rf_fold)(params, Xtr, ytr, tr, te) for tr, te in folds]
    jobs.append(delayed(_rf_fold)(params, Xtr, ytr, np.arange(len(ytr)), None, Xva, yva, True))
    res = Parallel(n_jobs=N_JOBS)(jobs)
    cv = pd.DataFrame([r for fold in res[:-1] for r in fold])
    full = pd.DataFrame(res[-1])
    agg = cv.groupby("n_estimators").agg(train_mean=("train", "mean"), cv_mean=("cv", "mean"))
    agg["cv_sd"] = cv.groupby("n_estimators")["cv"].std(ddof=0)
    df = agg.reset_index().merge(full.rename(columns={"train": "train_full"}), on="n_estimators")
    df.to_csv(TABLES_DIR / "q4c_rf_curves.csv", index=False)
    tbl = df.rename(columns={"n_estimators": "n_estimators", "train_mean": "Train-fold Macro-F1",
                             "cv_mean": "CV Macro-F1", "cv_sd": "CV SD", "train_full": "Train (full split)",
                             "oob": "OOB Macro-F1", "oob_rows_without_oob": "Rows without OOB vote",
                             "validation": "Validation Macro-F1"})
    save_table(tbl, "q4c_rf_curves",
               f"Q4c random forest (max_depth={params['max_depth']}, max_features={params['max_features']}): "
               "Macro-F1 versus n_estimators on the training folds, 5-fold CV, OOB (full training split) and validation.",
               col_format="r" * 8)
    plot_rf_curves(df, params)
    return df


def plot_rf_curves(df, params):
    apply_style()
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = df["n_estimators"]
    ax.plot(x, df["train_mean"], color=SERIES[0], marker="o", markersize=4, label="training folds")
    ax.fill_between(x, df["cv_mean"] - df["cv_sd"], df["cv_mean"] + df["cv_sd"], color=SERIES[1], alpha=0.15, lw=0)
    ax.plot(x, df["cv_mean"], color=SERIES[1], marker="o", markersize=4, label="5-fold CV (± SD)")
    ax.plot(x, df["oob"], color=SERIES[3], marker="^", markersize=5, label="OOB (full training split)")
    ax.plot(x, df["validation"], color=SERIES[2], ls="--", marker="s", markersize=4, label="validation")
    ax.set_xlabel("n_estimators")
    ax.set_ylabel("Macro-F1")
    ax.legend(loc="center right", fontsize=8)
    ax.set_title(f"Q4c – Random forest (max_depth={params['max_depth']}, max_features={params['max_features']})",
                 color=TEXT_SECONDARY)
    fig.tight_layout()
    return save_figure(fig, "q4c_rf_curves")


# ---------------------------------------------------------------------------
# Random forest: tree correlation vs. single-tree / ensemble error
# ---------------------------------------------------------------------------
def rf_tree_correlation(configs: dict) -> pd.DataFrame:
    Xtr, ytr, Xva, yva = load_train_val()
    params = configs["rf"]["params"]
    rows = []
    for mf in CORR_MAX_FEATURES:
        pipe = build_model("rf", {**params, "max_features": mf}, n_jobs=N_JOBS).fit(Xtr, ytr)
        Zva = pipe[0].transform(Xva)
        rf = pipe[-1]
        P = np.vstack([t.predict_proba(Zva)[:, 1] for t in rf.estimators_])      # trees × rows
        C = np.corrcoef(P)
        iu = np.triu_indices_from(C, k=1)
        corr = C[iu]
        tree_pred = (P >= 0.5).astype(int)
        tree_err = 1 - (tree_pred == yva).mean(axis=1)
        tree_f1 = np.array([_f1(yva, p) for p in tree_pred])
        ens = rf.predict(Zva)
        rows.append({"max_features": str(mf) + (" (selected)" if mf == params["max_features"] else ""),
                     "Features per split": rf.estimators_[0].max_features_,
                     "Trees": len(rf.estimators_),
                     "Mean pairwise corr. of tree P(>50K)": np.nanmean(corr),
                     "SD of pairwise corr.": np.nanstd(corr),
                     "Mean single-tree error": tree_err.mean(), "SD single-tree error": tree_err.std(),
                     "Ensemble error": 1 - accuracy_score(yva, ens),
                     "Mean single-tree Macro-F1": tree_f1.mean(), "Ensemble Macro-F1": _f1(yva, ens),
                     "Error reduction (single − ensemble)": tree_err.mean() - (1 - accuracy_score(yva, ens))})
        print(f"[Q4c] max_features={mf}: corr {np.nanmean(corr):.3f}, tree err {tree_err.mean():.4f}, "
              f"ensemble err {1 - accuracy_score(yva, ens):.4f}")
    df = pd.DataFrame(rows)
    save_table(df, "q4c_rf_tree_correlation",
               f"Q4c random forest on the validation split by max_features (n_estimators={params['n_estimators']}, "
               f"max_depth={params['max_depth']}; refitted on the training split): mean pairwise Pearson correlation "
               "of the individual trees' predicted P(>50K), single-tree error (1 − accuracy at 0.5) and ensemble error. "
               "1.0 = bagging of unpruned trees (all 105 columns per split), not part of the tuning grid.",
               col_format="lrr" + "r" * 8, float_fmt="{:.4f}")
    return df


# ---------------------------------------------------------------------------
# Boosting: staged curves
# ---------------------------------------------------------------------------
def _staged(name, params, X, y, tr, te, Xva=None, yva=None):
    pipe = build_model(name, params)
    prep = clone(pipe[0]).fit(X.iloc[tr])
    model = pipe[-1].fit(prep.transform(X.iloc[tr]), y[tr])
    if te is not None:
        return [_f1(y[te], p) for p in model.staged_predict(prep.transform(X.iloc[te]))]
    return [_f1(yva, p) for p in model.staged_predict(prep.transform(Xva))]


def staged_curves(configs: dict) -> pd.DataFrame:
    Xtr, ytr, Xva, yva = load_train_val()
    folds = list(load_cv(Xtr.index).split(Xtr))
    all_idx = np.arange(len(ytr))
    jobs, keys = [], []
    for name in ("ada", "gb"):
        n_max = max(GRIDS[name]["n_estimators"])
        for lr in GRIDS[name]["learning_rate"]:
            params = {**configs[name]["params"], "learning_rate": lr, "n_estimators": n_max}
            for k, (tr, te) in enumerate(folds):
                jobs.append(delayed(_staged)(name, params, Xtr, ytr, tr, te)); keys.append((name, lr, f"fold{k}"))
            jobs.append(delayed(_staged)(name, params, Xtr, ytr, all_idx, None, Xva, yva))
            keys.append((name, lr, "validation"))
    res = Parallel(n_jobs=N_JOBS)(jobs)
    rows = []
    for (name, lr, part), scores in zip(keys, res):
        for i, s in enumerate(scores):
            rows.append({"model": name, "learning_rate": lr, "part": part, "n_estimators": i + 1, "macro_f1": s})
    long = pd.DataFrame(rows)
    wide = long.pivot_table(index=["model", "learning_rate", "n_estimators"], columns="part", values="macro_f1").reset_index()
    fold_cols = [c for c in wide.columns if str(c).startswith("fold")]
    wide["cv_mean"] = wide[fold_cols].mean(axis=1)
    wide["cv_sd"] = wide[fold_cols].std(axis=1, ddof=0)
    wide.to_csv(TABLES_DIR / "q4d_staged_curves.csv", index=False)
    staged_summary(wide, configs)
    plot_staged(wide, configs)
    return wide


def staged_from_csv(configs: dict) -> pd.DataFrame:
    """Rebuild the Q4d summary table and figure from q4d_staged_curves.csv (no refitting)."""
    wide = pd.read_csv(TABLES_DIR / "q4d_staged_curves.csv")
    staged_summary(wide, configs)
    plot_staged(wide, configs)
    return wide


def staged_summary(wide, configs) -> pd.DataFrame:
    summ = []
    for (name, lr), g in wide.groupby(["model", "learning_rate"]):
        b = g.loc[g["cv_mean"].idxmax()]
        last = g.iloc[-1]
        sel = configs[name]["params"]
        summ.append({"Model": LABELS[name], "learning_rate": lr,
                     "Fixed params": ", ".join(f"{k.replace('estimator__', 'base_')}={v}" for k, v in sel.items()
                                               if k not in ("learning_rate", "n_estimators")),
                     "Stage with max CV Macro-F1": int(b["n_estimators"]), "Max CV Macro-F1": b["cv_mean"],
                     "Val Macro-F1 at that stage": b["validation"],
                     "Stage with max val Macro-F1": int(g.loc[g["validation"].idxmax(), "n_estimators"]),
                     "Max val Macro-F1": g["validation"].max(),
                     f"CV Macro-F1 at {int(last['n_estimators'])}": last["cv_mean"],
                     f"Val Macro-F1 at {int(last['n_estimators'])}": last["validation"],
                     "Selected (grid search)": "yes" if np.isclose(lr, sel["learning_rate"]) else ""})
    summ = pd.DataFrame(summ)
    save_table(summ, "q4d_staged_summary",
               "Q4d boosting staged curves (staged_predict, threshold 0.5): per learning rate, the stage with the "
               "highest mean CV Macro-F1 (5 saved folds) and the validation Macro-F1 (model refitted on the training "
               "split); other hyperparameters fixed at the grid-search selection.",
               col_format="lrp{0.14\\linewidth}" + "r" * 7 + "l", float_fmt="{:.4f}")
    return summ


def plot_staged(wide, configs, skip_stages: int = 25):
    """CV mean (solid) and validation (dashed) per learning rate. The y-axis starts just below the lowest value
    after the first ``skip_stages`` stages; lower values of the first stages are cut (stated in the title)."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True)
    late = wide[wide["n_estimators"] > skip_stages]
    lo = float(np.floor(min(late["cv_mean"].min(), late["validation"].min()) * 100 - 1) / 100)
    hi = float(np.ceil(max(wide["cv_mean"].max(), wide["validation"].max()) * 100 + 0.5) / 100)
    for ax, name in zip(axes, ("ada", "gb")):
        g0 = wide[wide["model"] == name]
        for lr, color in zip(GRIDS[name]["learning_rate"], SERIES):
            g = g0[np.isclose(g0["learning_rate"], lr)]
            sel = np.isclose(lr, configs[name]["params"]["learning_rate"])
            ax.plot(g["n_estimators"], g["cv_mean"], color=color, lw=2.2 if sel else 1.4,
                    label=f"lr={lr:g}: CV mean" + (" (selected lr)" if sel else ""))
            ax.plot(g["n_estimators"], g["validation"], color=color, ls="--", lw=1.1, label=f"lr={lr:g}: validation")
        n_sel = configs[name]["params"]["n_estimators"]
        ax.axvline(n_sel, color=TEXT_SECONDARY, ls=":", lw=1)
        ax.text(n_sel, lo + 0.002, f"selected n={n_sel} ", fontsize=8, color=TEXT_SECONDARY, va="bottom", ha="right")
        fixed = ", ".join(f"{k.replace('estimator__', 'base ')}={v}" for k, v in configs[name]["params"].items()
                          if k not in ("learning_rate", "n_estimators"))
        ax.set_title(f"{LABELS[name]} ({fixed})")
        ax.set_xlabel("boosting stages (n_estimators)")
        ax.set_ylim(lo, hi)
        ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
    axes[0].set_ylabel("Macro-F1 (threshold 0.5)")
    fig.suptitle("Q4d – Staged Macro-F1: 5-fold CV mean (solid) and validation (dashed) per learning rate\n"
                 f"(y-axis cut at {lo:.2f}; values below it occur only in the first {skip_stages} stages – "
                 "full curves in q4d_staged_curves.csv)", color=TEXT_SECONDARY, fontsize=10)
    fig.tight_layout()
    return save_figure(fig, "q4d_boosting_staged")
