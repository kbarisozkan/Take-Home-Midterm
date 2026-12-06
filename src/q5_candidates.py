"""Q5 – candidate set, fitted models, saved OOF/validation probabilities and fold-wise CV (Q5a).

Candidates: Logistic Regression, Naive Bayes and k-NN from ``q2_final_configs.json`` and the
decision tree, random forest, AdaBoost and gradient boosting from ``q4_final_configs.json``,
each with its finalized hyperparameters and its OOF threshold (Q2 rule: argmax of the
out-of-fold Macro-F1 over 0.05..0.95 on the training split).

Q5a uses the saved out-of-fold probabilities (``cross_val_predict`` on the same 5 saved folds),
so the Macro-F1 of fold k is the score of the model trained on the other four folds. The OOF
threshold was chosen on all OOF rows, including the evaluated fold, so the fold-wise
Macro-F1 at that threshold is slightly optimistic. The test split is not loaded here.
"""
from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from .config import TABLES_DIR
from .plotting import SERIES, TEXT_SECONDARY, apply_style, plt, save_figure
from .q2_common import PRED_DIR, build_candidate, load_configs
from .q4_models import CONFIG_PATH as Q4_CONFIG_PATH, build_from_config
from .utils import save_table

CANDIDATES = ["logreg", "naive_bayes", "knn", "tree", "rf", "ada", "gb"]
SOURCE = {"logreg": "q2", "naive_bayes": "q2", "knn": "q2", "tree": "q4", "rf": "q4", "ada": "q4", "gb": "q4"}
SHORT = {"logreg": "LR", "naive_bayes": "NB", "knn": "kNN", "tree": "DT", "rf": "RF", "ada": "AdaBoost",
         "gb": "GB"}
COLORS = dict(zip(CANDIDATES, SERIES + ["#7b61ff", "#e0457b", "#4d5b6a"]))
MARKERS = dict(zip(CANDIDATES, ["o", "s", "^", "D", "v", "P", "X"]))
# fixed interpretability scale given in the assignment (higher = more interpretable)
INTERPRETABILITY = {"logreg": 5, "naive_bayes": 4, "tree": 3, "knn": 2, "rf": 1, "ada": 1, "gb": 1}
# hyperparameters that were tuned for each finalized candidate (Q2 / Q4 search spaces)
TUNED = {"logreg": ["C", "class_weight"],
         "naive_bayes": ["NB variant (Gaussian / Bernoulli / Categorical)", "alpha or var_smoothing", "n_bins"],
         "knn": ["n_neighbors", "weights", "p"],
         "tree": ["criterion", "max_depth", "min_samples_leaf", "ccp_alpha"],
         "rf": ["n_estimators", "max_depth", "max_features"],
         "ada": ["base tree max_depth", "n_estimators", "learning_rate"],
         "gb": ["n_estimators", "learning_rate", "max_depth"]}


def load_candidates() -> dict:
    q2 = load_configs()
    q4 = json.loads(Q4_CONFIG_PATH.read_text(encoding="utf-8"))
    out = {}
    for name in CANDIDATES:
        cfg = q2[name] if SOURCE[name] == "q2" else q4[name]
        out[name] = {"key": name, "short": SHORT[name], "display_name": cfg["display_name"],
                     "source": f"outputs/models/{SOURCE[name]}_final_configs.json", "config": cfg,
                     "threshold": float(cfg["threshold"]["oof_macro_f1"]),
                     "cv_macro_f1_mean": float(cfg["cv"]["macro_f1_mean"]),
                     "cv_macro_f1_std": float(cfg["cv"]["macro_f1_std"])}
    return out


def build(cand: dict):
    cfg = cand["config"]
    return build_candidate(cfg) if SOURCE[cand["key"]] == "q2" else build_from_config(cfg)


def describe_params(cand: dict) -> str:
    cfg = cand["config"]
    params = {k: v for k, v in cfg["params"].items() if k not in ("max_iter", "random_state")}
    txt = ", ".join(f"{k.replace('estimator__', 'base_')}={v}" for k, v in params.items())
    if cand["key"] == "naive_bayes":
        txt = f"{cfg['estimator']}, n_bins={cfg['prep_kwargs'].get('n_bins')}, {txt}"
    return txt


def count_steps(obj) -> int:
    """Number of fitted components of a pipeline: every transformer inside the ColumnTransformer
    branches plus the estimator."""
    if isinstance(obj, Pipeline):
        return sum(count_steps(s) for _, s in obj.steps)
    if isinstance(obj, ColumnTransformer):
        return sum(count_steps(t) for _, t, _ in obj.transformers if not isinstance(t, str))
    return 1


def load_probas(index_tr: pd.Index, index_va: pd.Index) -> dict:
    """Merge the saved Q2 and Q4 OOF / validation probabilities of the 7 candidates."""
    q2o = pd.read_csv(PRED_DIR / "q2_oof_proba.csv")
    q4o = pd.read_csv(PRED_DIR / "q4_oof_proba.csv")
    q2v = pd.read_csv(PRED_DIR / "q2_val_proba.csv")
    q4v = pd.read_csv(PRED_DIR / "q4_val_proba.csv")
    for a, b in ((q2o, q4o), (q2v, q4v)):
        assert (a["row_index"].to_numpy() == b["row_index"].to_numpy()).all()
        assert (a["y_true"].to_numpy() == b["y"].to_numpy()).all()
    assert (q2o["fold"].to_numpy() == q4o["fold"].to_numpy()).all()
    assert (q2o["row_index"].to_numpy() == index_tr.to_numpy()).all()
    assert (q2v["row_index"].to_numpy() == index_va.to_numpy()).all()
    oof = pd.DataFrame({"row_index": q2o["row_index"], "y": q2o["y_true"], "fold": q2o["fold"]})
    val = pd.DataFrame({"row_index": q2v["row_index"], "y": q2v["y_true"]})
    for name in CANDIDATES:
        if SOURCE[name] == "q2":
            oof[name], val[name] = q2o[f"oof_proba_{name}"], q2v[f"proba_{name}"]
        else:
            oof[name], val[name] = q4o[f"p_{name}"], q4v[f"p_{name}"]
    return {"oof": oof, "val": val}


def fit_all(cands: dict, Xtr, ytr, Xva, val_saved: pd.DataFrame) -> dict:
    """Fit every finalized candidate on the training split (single-threaded estimators) and time
    the fit and predict_proba on the validation split (median of 3 repetitions when one fit + predict takes
    less than 10 s, otherwise a single timing). The validation probabilities are compared
    with the saved ones (reproducibility check)."""
    fitted, timing = {}, {}
    for name, cand in cands.items():
        fit_times, pred_times = [], []
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Bins whose width are too small")
            # quick models (< 10 s): median of 3 timed repetitions; slow models: one timed fit
            for rep in range(3):
                pipe = build(cand)
                t0 = time.perf_counter()
                pipe.fit(Xtr, ytr)
                fit_times.append(time.perf_counter() - t0)
                t0 = time.perf_counter()
                p = pipe.predict_proba(Xva)[:, 1]
                pred_times.append(time.perf_counter() - t0)
                if fit_times[0] + pred_times[0] >= 10:
                    break
        fit_s, pred_s = float(np.median(fit_times)), float(np.median(pred_times))
        diff = float(np.max(np.abs(p - val_saved[name].to_numpy())))
        fitted[name] = pipe
        timing[name] = {"train_s": fit_s, "predict_val_s": pred_s, "total_s": fit_s + pred_s,
                        "timed_repetitions": len(fit_times),
                        "val_proba_max_abs_diff_vs_saved": diff, "pipeline_steps": count_steps(pipe)}
        print(f"[Q5] fitted {name}: train {fit_s:.2f}s, predict {pred_s:.2f}s, steps {count_steps(pipe)}, "
              f"max |Δp| vs saved validation proba {diff:.2e}")
    return {"fitted": fitted, "timing": timing}


# ---------------------------------------------------------------------------
# Q5a – fold-wise CV Macro-F1 at 0.5 and at the OOF threshold
# ---------------------------------------------------------------------------
def foldwise(cands: dict, oof: pd.DataFrame) -> pd.DataFrame:
    rows = []
    y = oof["y"].to_numpy()
    for name, cand in cands.items():
        p = oof[name].to_numpy()
        for k in sorted(oof["fold"].unique()):
            m = oof["fold"].to_numpy() == k
            rows.append({"model": name, "fold": int(k),
                         "macro_f1_at_0.5": f1_score(y[m], (p[m] >= 0.5).astype(int), average="macro"),
                         "macro_f1_at_oof_t": f1_score(y[m], (p[m] >= cand["threshold"]).astype(int), average="macro"),
                         "threshold": cand["threshold"]})
    long = pd.DataFrame(rows)
    long.to_csv(TABLES_DIR / "q5a_cv_folds_long.csv", index=False)
    tbl = []
    for name, cand in cands.items():
        g = long[long["model"] == name]
        a, b = g["macro_f1_at_0.5"].to_numpy(), g["macro_f1_at_oof_t"].to_numpy()
        tbl.append({"Model": cand["display_name"], "Hyperparameters": describe_params(cand),
                    "OOF t": f"{cand['threshold']:.2f}",
                    "CV Macro-F1 @0.5": f"{a.mean():.4f} ± {a.std():.4f}",
                    "Folds @0.5": " ".join(f"{v:.3f}" for v in a),
                    "CV Macro-F1 @OOF t": f"{b.mean():.4f} ± {b.std():.4f}",
                    "Folds @OOF t": " ".join(f"{v:.3f}" for v in b),
                    "Δ mean (t − 0.5)": f"{(b - a).mean():+.4f}",
                    "|@0.5 − GridSearchCV|": f"{abs(a.mean() - cand['cv_macro_f1_mean']):.1e}"})
    df = pd.DataFrame(tbl)
    save_table(df, "q5a_cv_folds",
               "Q5a fold-wise Macro-F1 on the 5 saved folds of the training split (out-of-fold predictions; mean ± SD "
               "with ddof=0, as in GridSearchCV), at threshold 0.5 and at each candidate's OOF threshold. The OOF "
               "threshold was chosen on all OOF rows including the evaluated fold, so the @OOF t values are slightly "
               "optimistic. Last column: difference to the GridSearchCV mean stored in the config (here a row counts "
               "as >50K if p ≥ 0.5, while predict() assigns ties p = 0.5 to <=50K; only the decision tree has such "
               "ties).",
               col_format="lp{0.2\\linewidth}lllllll", longtable=False)
    plot_folds(long, cands)
    return long


def plot_folds(long: pd.DataFrame, cands: dict):
    apply_style()
    fig, ax = plt.subplots(figsize=(11, 4.8))
    names = list(cands)
    rng = np.random.default_rng(0)        # jitter of the plotted points only
    for i, name in enumerate(names):
        g = long[long["model"] == name]
        for off, col, color in ((-0.18, "macro_f1_at_0.5", SERIES[0]), (0.18, "macro_f1_at_oof_t", SERIES[1])):
            ax.boxplot(g[col], positions=[i + off], widths=0.3, patch_artist=True, showfliers=False,
                       boxprops=dict(facecolor=color, alpha=0.25, edgecolor=color),
                       medianprops=dict(color=color, lw=1.6), whiskerprops=dict(color=color),
                       capprops=dict(color=color))
            ax.scatter(i + off + rng.uniform(-0.06, 0.06, len(g)), g[col], s=14, color=color, zorder=3)
    ax.set_xticks(range(len(names)), [f"{cands[n]['short']}\n(t={cands[n]['threshold']:.2f})" for n in names])
    ax.set_ylabel("Macro-F1 per fold")
    ax.scatter([], [], color=SERIES[0], label="threshold 0.5")
    ax.scatter([], [], color=SERIES[1], label="OOF threshold t (slightly optimistic)")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Q5a – Macro-F1 on the 5 saved CV folds (out-of-fold predictions)", color=TEXT_SECONDARY)
    fig.tight_layout()
    return save_figure(fig, "q5a_cv_boxplot")
