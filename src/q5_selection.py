"""Q5d – multi-criteria comparison with weight sensitivity; Q5e – frozen selection and the single test evaluation.

Criteria (each min-max normalized to [0, 1] across the 7 candidates, 1 = best):
  performance        mean 5-fold CV Macro-F1 (threshold 0.5, the tuning metric)            higher better
  robustness         relative validation Macro-F1 drop at 40 % MCAR (OOF threshold)          lower better
  interpretability   fixed scale LR 5, NB 4, DT 3, kNN 2, RF 1, AdaBoost 1, GB 1             higher better
  cost               log10(measured training time + validation inference time, seconds)     lower better
  complexity         number of tuned hyperparameters + number of pipeline components         lower better
Base weights 0.40 / 0.20 / 0.15 / 0.15 / 0.10. Sensitivity: each weight × 0.5 and × 1.5 (one at a
time, renormalized to sum 1) and 10,000 weight vectors from Dirichlet(1, 1, 1, 1, 1) (seed 42).

Q5e: the selection rule, all hyperparameters and thresholds are written to
``outputs/models/q5_frozen_selection.json`` with a timestamp; its SHA-256 is written to
``q5_frozen_selection.sha256`` before the test split is loaded. The test split is then loaded
once (``evaluate_test_once``); a marker file written immediately before loading prevents a
second load.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json

import numpy as np
import pandas as pd

from .config import SEED, TABLES_DIR
from .plotting import NEUTRAL, SERIES, TEXT_SECONDARY, apply_style, plt, save_figure
from .q2_common import MODELS_DIR, PRED_DIR, binary_metrics
from .q5_bootstrap import single_ci
from .q5_candidates import INTERPRETABILITY, TUNED, describe_params
from .splits import get_split_data
from .utils import save_table

CRITERIA = ["performance", "robustness", "interpretability", "cost", "complexity"]
BENEFIT = {"performance": True, "robustness": False, "interpretability": True, "cost": False, "complexity": False}
BASE_WEIGHTS = np.array([0.40, 0.20, 0.15, 0.15, 0.10])
N_DIRICHLET = 10_000
FROZEN_PATH = MODELS_DIR / "q5_frozen_selection.json"
HASH_PATH = MODELS_DIR / "q5_frozen_selection.sha256"
TEST_MARKER = MODELS_DIR / "q5_test_split_loaded.txt"
TEST_PATH = MODELS_DIR / "q5_test_results.json"
SELECTION_RULE = (
    "Selected model = the candidate with the highest weighted multi-criteria score with the base weights "
    "(performance 0.40, robustness 0.20, interpretability 0.15, cost 0.15, implementation complexity 0.10; "
    "criteria min-max normalized across the 7 candidates as in q5d_criteria; ties broken by the higher CV "
    "Macro-F1). Every candidate keeps its finalized Q2/Q4 hyperparameters, is fitted on the training split only "
    "(no refit on training+validation) and is applied with its OOF threshold. Primary test metric: Macro-F1 at "
    "the OOF threshold. Decided before the test split is loaded; nothing is re-tuned afterwards.")


def normalize(raw: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=raw.index)
    for c in CRITERIA:
        x = raw[c].astype(float)
        rng = x.max() - x.min()
        if rng == 0:
            out[c] = 1.0
        else:
            out[c] = (x - x.min()) / rng if BENEFIT[c] else (x.max() - x) / rng
    return out


def _winner(scores: pd.Series, raw: pd.DataFrame) -> str:
    top = scores[np.isclose(scores, scores.max(), rtol=0, atol=1e-12)].index
    return max(top, key=lambda n: raw.at[n, "performance"])


def criteria_raw(cands: dict, fold_long: pd.DataFrame, drops: dict, timing: dict, perf_col: str) -> pd.DataFrame:
    rows = {}
    for name in cands:
        g = fold_long[fold_long["model"] == name]
        rows[name] = {"performance": g[perf_col].mean(),
                      "robustness": drops["mcar"][name]["relative_drop_at_oof_t"],
                      "interpretability": INTERPRETABILITY[name],
                      "cost": np.log10(timing[name]["total_s"]),
                      "complexity": len(TUNED[name]) + timing[name]["pipeline_steps"]}
    return pd.DataFrame(rows).T


def mcda(cands: dict, fold_long: pd.DataFrame, drops: dict, timing: dict) -> dict:
    raw = criteria_raw(cands, fold_long, drops, timing, "macro_f1_at_0.5")
    norm = normalize(raw)
    scores = norm[CRITERIA] @ BASE_WEIGHTS
    winner = _winner(scores, raw)
    rank = scores.rank(ascending=False, method="min").astype(int)

    tbl = pd.DataFrame({"Model": [cands[n]["display_name"] for n in raw.index],
                        "CV Macro-F1 @0.5": raw["performance"].map("{:.4f}".format),
                        "Rel. drop 40% MCAR": raw["robustness"].map(lambda v: f"{100 * v:.1f}%"),
                        "Interpretability (1–5)": raw["interpretability"].astype(int),
                        "Train + inference (s)": [f"{timing[n]['total_s']:.2f}" for n in raw.index],
                        "Tuned HP + steps": [f"{len(TUNED[n])} + {timing[n]['pipeline_steps']}" for n in raw.index]})
    for c in CRITERIA:
        tbl[f"n_{c[:4]}"] = norm[c].map("{:.3f}".format).to_numpy()
    tbl["Score"] = scores.map("{:.3f}".format).to_numpy()
    tbl["Rank"] = rank.to_numpy()
    save_table(tbl, "q5d_criteria",
               "Q5d multi-criteria comparison. Raw criteria (left) and min-max normalized values n_* (1 = best "
               "among the 7 candidates; robustness, cost and complexity reversed). Cost normalized on log10(seconds); "
               "train = fit on the 29,304 training rows, inference = predict_proba on the 9,769 validation rows "
               "(single-threaded estimators, same session). Complexity = tuned hyperparameters + fitted pipeline "
               "components (ColumnTransformer branches' transformers + estimator). Score = weighted sum with base "
               "weights perf 0.40 / robust 0.20 / interp 0.15 / cost 0.15 / complexity 0.10.",
               col_format="lrrrrr" + "r" * 7 + "r")
    pd.concat([raw.add_prefix("raw_"), norm.add_prefix("norm_"), scores.rename("score")], axis=1).to_csv(
        TABLES_DIR / "q5d_criteria_full.csv", index_label="model")

    # one-at-a-time ±50 %
    oat = []
    for k, c in enumerate(CRITERIA):
        for f in (0.5, 1.5):
            w = BASE_WEIGHTS.copy()
            w[k] *= f
            w /= w.sum()
            s = norm[CRITERIA] @ w
            win = _winner(s, raw)
            second = s.drop(win).idxmax()
            oat.append({"Scenario": f"{c} × {f:g}", "Weights (perf/rob/int/cost/cplx)": "/".join(f"{v:.3f}" for v in w),
                        "Winner": cands[win]["short"], "Winner score": s[win],
                        "Runner-up": cands[second]["short"], "Margin": s[win] - s[second],
                        "Winner changed": "yes" if win != winner else "no", "_scores": s})
    # alternative performance definition (CV Macro-F1 at the OOF threshold), base weights
    raw_t = criteria_raw(cands, fold_long, drops, timing, "macro_f1_at_oof_t")
    s_t = normalize(raw_t)[CRITERIA] @ BASE_WEIGHTS
    win_t = _winner(s_t, raw_t)
    oat.append({"Scenario": "base weights; performance = CV Macro-F1 @OOF t",
                "Weights (perf/rob/int/cost/cplx)": "/".join(f"{v:.3f}" for v in BASE_WEIGHTS),
                "Winner": cands[win_t]["short"], "Winner score": s_t[win_t],
                "Runner-up": cands[s_t.drop(win_t).idxmax()]["short"],
                "Margin": s_t[win_t] - s_t.drop(win_t).max(), "Winner changed": "yes" if win_t != winner else "no",
                "_scores": s_t})
    base_second = scores.drop(winner).idxmax()
    oat.insert(0, {"Scenario": "base", "Weights (perf/rob/int/cost/cplx)": "/".join(f"{v:.3f}" for v in BASE_WEIGHTS),
                   "Winner": cands[winner]["short"], "Winner score": scores[winner],
                   "Runner-up": cands[base_second]["short"], "Margin": scores[winner] - scores[base_second],
                   "Winner changed": "–", "_scores": scores})
    oat_df = pd.DataFrame([{k: v for k, v in r.items() if k != "_scores"} for r in oat])
    save_table(oat_df, "q5d_sensitivity_oat",
               "Q5d one-at-a-time weight sensitivity: each base weight multiplied by 0.5 or 1.5, then all weights "
               "renormalized to sum 1; last row: base weights with the performance criterion measured at the OOF "
               "threshold instead of 0.5.", col_format="llllrlrl", float_fmt="{:.3f}")
    oat_scores = pd.DataFrame({r["Scenario"]: r["_scores"] for r in oat})
    oat_scores.to_csv(TABLES_DIR / "q5d_sensitivity_oat_scores.csv", index_label="model")

    # Dirichlet(1) weights
    W = np.random.default_rng(SEED).dirichlet(np.ones(len(CRITERIA)), N_DIRICHLET)
    S = norm[CRITERIA].to_numpy() @ W.T                       # models × samples
    wins = pd.Series(np.asarray(raw.index)[S.argmax(axis=0)]).value_counts().reindex(raw.index, fill_value=0)
    dir_df = pd.DataFrame({"Model": [cands[n]["display_name"] for n in raw.index],
                           "Wins": wins.to_numpy(), "Win frequency": (wins / N_DIRICHLET).to_numpy(),
                           "Mean score": S.mean(axis=1), "Mean rank": pd.DataFrame(S).rank(ascending=False).mean(axis=1)
                           .to_numpy()})
    dir_df = dir_df.sort_values("Wins", ascending=False).reset_index(drop=True)
    save_table(dir_df, "q5d_dirichlet",
               f"Q5d weight sensitivity with {N_DIRICHLET:,} weight vectors drawn from Dirichlet(1,1,1,1,1) (seed "
               f"{SEED}): number and share of draws in which each candidate has the highest score; mean score and "
               "mean rank over the draws.", col_format="lrrrr", float_fmt="{:.4f}")
    plot(cands, raw, norm, scores, winner, oat_scores, wins)
    print(f"[Q5d] base winner: {winner} (score {scores[winner]:.3f}); Dirichlet wins: "
          + ", ".join(f"{n}={wins[n] / N_DIRICHLET:.3f}" for n in wins.sort_values(ascending=False).index))
    return {"raw": raw, "norm": norm, "scores": scores, "winner": winner, "oat": oat_df,
            "dirichlet_wins": wins / N_DIRICHLET, "winner_perf_oof_t": win_t}


def plot(cands, raw, norm, scores, winner, oat_scores, wins):
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), gridspec_kw={"width_ratios": [1.1, 1.5, 1.0]})
    names = list(scores.sort_values(ascending=False).index)
    ax = axes[0]
    left = np.zeros(len(names))
    colors = SERIES + ["#7b61ff"]
    for c, w, color in zip(CRITERIA, BASE_WEIGHTS, colors):
        vals = (norm.loc[names, c] * w).to_numpy()
        ax.barh(range(len(names)), vals, left=left, color=color, label=f"{c} (w={w:.2f})")
        left += vals
    ax.set_yticks(range(len(names)), [cands[n]["short"] + (" ★" if n == winner else "") for n in names])
    ax.invert_yaxis()
    ax.set_xlabel("weighted score (base weights)")
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    ax.set_title("Base-weight score by criterion", color=TEXT_SECONDARY)

    ax = axes[1]
    M = oat_scores.loc[names].to_numpy()
    im = ax.imshow(M, aspect="auto", cmap="Blues")
    ax.grid(False)
    lo, hi = M.min(), M.max()
    for j in range(M.shape[1]):
        i = int(np.argmax(M[:, j]))
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=SERIES[1], lw=2))
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if (M[i, j] - lo) / (hi - lo) > 0.6 else "black")
    labels = [c.replace(" × ", "×").replace("base weights; performance = CV Macro-F1 @OOF t", "perf@OOF t")
              for c in oat_scores.columns]
    ax.set_xticks(range(M.shape[1]), labels, rotation=60, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(names)), [cands[n]["short"] for n in names])
    ax.set_title("One-at-a-time ±50 % weights (orange box = winner)", color=TEXT_SECONDARY)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)

    ax = axes[2]
    freq = (wins / wins.sum()).loc[names]
    ax.barh(range(len(names)), freq.to_numpy(), color=[SERIES[1] if n == winner else NEUTRAL for n in names])
    for i, v in enumerate(freq.to_numpy()):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8, color=TEXT_SECONDARY)
    ax.set_yticks(range(len(names)), [cands[n]["short"] for n in names])
    ax.invert_yaxis()
    ax.set_xlim(0, min(1.0, freq.max() + 0.15))
    ax.set_xlabel(f"share of {N_DIRICHLET:,} Dirichlet(1) weight draws won")
    ax.set_title("Win frequency, random weights", color=TEXT_SECONDARY)
    fig.suptitle("Q5d – multi-criteria score and weight sensitivity", color=TEXT_SECONDARY)
    fig.tight_layout()
    return save_figure(fig, "q5d_mcda")


# ---------------------------------------------------------------------------
# Q5e – freeze, then the single test evaluation
# ---------------------------------------------------------------------------
def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(cands: dict, mc: dict, fold_long: pd.DataFrame, timing: dict) -> dict:
    if TEST_MARKER.exists() or TEST_PATH.exists():
        raise RuntimeError("the Q5 test split was already loaded; the selection cannot be frozen again")
    winner = mc["winner"]
    models = {}
    for name, c in cands.items():
        g = fold_long[fold_long["model"] == name]
        cfg = c["config"]
        models[name] = {"display_name": c["display_name"], "source": c["source"], "estimator": cfg.get("estimator"),
                        "params": cfg["params"], "prep_family": cfg.get("prep_family"),
                        "prep_kwargs": cfg.get("prep_kwargs", {}), "summary": describe_params(c),
                        "threshold_oof": c["threshold"], "threshold_rule": cfg["threshold"].get("rule"),
                        "cv_macro_f1_at_0.5": {"mean": g["macro_f1_at_0.5"].mean(), "sd": g["macro_f1_at_0.5"].std(ddof=0)},
                        "cv_macro_f1_at_oof_t": {"mean": g["macro_f1_at_oof_t"].mean(),
                                                 "sd": g["macro_f1_at_oof_t"].std(ddof=0)},
                        "validation_macro_f1_at_0.5": cfg["validation"]["Macro-F1"],
                        "validation_macro_f1_at_oof_t": cfg["validation_at_oof_threshold"]["Macro-F1"],
                        "mcda_raw": {k: float(v) for k, v in mc["raw"].loc[name].items()},
                        "mcda_normalized": {k: float(v) for k, v in mc["norm"].loc[name].items()},
                        "mcda_score": float(mc["scores"][name]), "timing_q5": timing[name]}
    frozen = {"frozen_at": _dt.datetime.now().isoformat(timespec="seconds"), "seed": SEED,
              "selection_rule": SELECTION_RULE, "primary_metric": "Macro-F1 at the candidate's OOF threshold",
              "base_weights": dict(zip(CRITERIA, BASE_WEIGHTS.tolist())),
              "criteria": {"performance": "mean 5-fold CV Macro-F1 at threshold 0.5 (higher better)",
                           "robustness": "relative validation Macro-F1 drop at 40% MCAR, OOF threshold (lower better)",
                           "interpretability": "fixed scale LR 5, NB 4, DT 3, kNN 2, RF/AdaBoost/GB 1 (higher better)",
                           "cost": "log10(train + validation inference seconds) (lower better)",
                           "complexity": "tuned hyperparameters + fitted pipeline components (lower better)",
                           "normalization": "min-max across the 7 candidates, 1 = best"},
              "selected_model": winner, "selected_display_name": cands[winner]["display_name"],
              "models": models, "fit_data": "training split (29,304 rows); no refit on training+validation",
              "test_split_loaded_before_freeze": False}
    FROZEN_PATH.write_text(json.dumps(frozen, indent=2, default=float), encoding="utf-8")
    digest = sha256(FROZEN_PATH)
    HASH_PATH.write_text(f"{digest}  {FROZEN_PATH.name}\nfrozen_at {frozen['frozen_at']}\n"
                         f"hashed_at {_dt.datetime.now().isoformat(timespec='seconds')}\n", encoding="utf-8")
    print(f"[Q5e] frozen selection: {winner}; SHA-256 {digest}")
    return {"frozen": frozen, "sha256": digest}


def evaluate_split(cands: dict, fitted: dict, X, y, split: str, selected: str) -> dict:
    """Metrics of every frozen candidate on one split at 0.5 and at the OOF threshold; bootstrap CI of the
    selected model's Macro-F1. Used first on the validation split (dry run of the code path), then once on test."""
    res, probas = {}, {}
    rows, pc_rows, cm_rows = [], [], []
    for name, c in cands.items():
        p = fitted[name].predict_proba(X)[:, 1]
        probas[name] = p
        m05, mt = binary_metrics(y, p, 0.5), binary_metrics(y, p, c["threshold"])
        res[name] = {"at_0.5": m05, "at_oof_t": mt, "threshold": c["threshold"]}
        rows.append({"Model": c["display_name"] + (" (selected)" if name == selected else ""),
                     "OOF t": f"{c['threshold']:.2f}",
                     "Macro-F1 @t": mt["Macro-F1"], "Accuracy @t": mt["Accuracy"],
                     "Macro-F1 @0.5": m05["Macro-F1"], "Accuracy @0.5": m05["Accuracy"],
                     "ROC-AUC": m05["ROC-AUC"], "PR-AUC": m05["PR-AUC"]})
        for thr, m in (("OOF t", mt), ("0.5", m05)):
            pc_rows.append({"Model": c["short"], "Threshold": thr if thr == "0.5" else f"{c['threshold']:.2f}",
                            "P(<=50K)": m["P(<=50K)"], "R(<=50K)": m["R(<=50K)"], "F1(<=50K)": m["F1(<=50K)"],
                            "P(>50K)": m["P(>50K)"], "R(>50K)": m["R(>50K)"], "F1(>50K)": m["F1(>50K)"]})
            cm_rows.append({"Model": c["short"], "Threshold": thr if thr == "0.5" else f"{c['threshold']:.2f}",
                            "TN": m["TN"], "FP": m["FP"], "FN": m["FN"], "TP": m["TP"],
                            "FPR": m["FPR"], "FNR": m["FNR"]})
    tag = "test" if split == "test" else "val"
    n = len(y)
    where = (f"the test split (n={n:,}; loaded once, after the selection was frozen)" if split == "test"
             else f"the validation split (n={n:,}; same code path as the test evaluation)")
    save_table(pd.DataFrame(rows), f"q5e_{tag}_results",
               f"Q5e frozen candidates on {where}: Macro-F1 and Accuracy at the OOF threshold (primary) and at 0.5; "
               "ROC-AUC and PR-AUC (threshold-free). Models fitted on the training split only.",
               col_format="lr" + "r" * 6, float_fmt="{:.4f}")
    save_table(pd.DataFrame(pc_rows), f"q5e_{tag}_per_class",
               f"Q5e per-class precision, recall and F1 on {where} at the OOF threshold and at 0.5.",
               col_format="ll" + "r" * 6, float_fmt="{:.4f}")
    save_table(pd.DataFrame(cm_rows), f"q5e_{tag}_confusion",
               f"Q5e confusion-matrix counts on {where} at the OOF threshold and at 0.5 (positive class >50K).",
               col_format="ll" + "r" * 6, float_fmt="{:.4f}")
    sel = cands[selected]
    ci_t = single_ci(y, (probas[selected] >= sel["threshold"]).astype(int))
    ci_05 = single_ci(y, (probas[selected] >= 0.5).astype(int))
    ci_df = pd.DataFrame([{"Model": sel["display_name"], "Threshold": f"OOF t = {sel['threshold']:.2f}",
                           "Macro-F1": ci_t["macro_f1"], "Bootstrap mean": ci_t["boot_mean"],
                           "Bootstrap SD": ci_t["boot_sd"], "95% CI low": ci_t["ci_low"], "95% CI high": ci_t["ci_high"]},
                          {"Model": sel["display_name"], "Threshold": "0.5", "Macro-F1": ci_05["macro_f1"],
                           "Bootstrap mean": ci_05["boot_mean"], "Bootstrap SD": ci_05["boot_sd"],
                           "95% CI low": ci_05["ci_low"], "95% CI high": ci_05["ci_high"]}])
    save_table(ci_df, f"q5e_{tag}_bootstrap_ci",
               f"Q5e bootstrap CI of the selected model's Macro-F1 on {where} (B = 10,000 row resamples, seed {SEED}, "
               "percentile 95% CI).", col_format="llrrrrr", float_fmt="{:.4f}")
    plot_confusion(cands, res, tag, n, selected)
    return {"results": res, "probas": probas, "ci_oof_t": ci_t, "ci_0.5": ci_05}


def plot_confusion(cands, res, tag, n, selected):
    apply_style()
    names = list(cands)
    fig, axes = plt.subplots(2, len(names), figsize=(2.3 * len(names), 5.2))
    for j, name in enumerate(names):
        for i, (key, lab) in enumerate((("at_oof_t", f"t={res[name]['threshold']:.2f}"), ("at_0.5", "t=0.5"))):
            m = res[name][key]
            M = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
            ax = axes[i, j]
            ax.imshow(M / M.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
            ax.grid(False)
            for a in range(2):
                for b in range(2):
                    frac = M[a, b] / M[a].sum()
                    ax.text(b, a, f"{M[a, b]}\n{frac:.2f}", ha="center", va="center", fontsize=7.5,
                            color="white" if frac > 0.6 else "black")
            ax.set_xticks([0, 1], ["≤50K", ">50K"], fontsize=7)
            ax.set_yticks([0, 1], ["≤50K", ">50K"], fontsize=7)
            ax.set_title(f"{cands[name]['short']}{' ★' if name == selected else ''} ({lab})", fontsize=8,
                         color=TEXT_SECONDARY)
            if j == 0:
                ax.set_ylabel("true", fontsize=8)
            if i == 1:
                ax.set_xlabel("predicted", fontsize=8)
    split = "test" if tag == "test" else "validation"
    fig.suptitle(f"Q5e – confusion matrices on the {split} split (n={n:,}); top: OOF threshold, bottom: 0.5; "
                 "cell = count and row share", color=TEXT_SECONDARY, fontsize=10)
    fig.tight_layout()
    return save_figure(fig, f"q5e_{tag}_confusion")


def evaluate_test_once(cands: dict, fitted: dict, frozen_info: dict) -> dict:
    """Verify the frozen file, write the access marker, load the test split (the only place in Q5) and
    evaluate every frozen candidate once."""
    if TEST_MARKER.exists() or TEST_PATH.exists():
        raise RuntimeError("the Q5 test split was already loaded once; refusing to load it again")
    digest = sha256(FROZEN_PATH)
    stored = HASH_PATH.read_text(encoding="utf-8").split()[0]
    if digest != stored or digest != frozen_info["sha256"]:
        raise RuntimeError("q5_frozen_selection.json does not match its stored SHA-256")
    frozen = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
    for name, c in cands.items():          # the in-memory candidates must be the frozen ones
        assert frozen["models"][name]["params"] == c["config"]["params"]
        assert frozen["models"][name]["threshold_oof"] == c["threshold"]
    loaded_at = _dt.datetime.now().isoformat(timespec="seconds")
    TEST_MARKER.write_text(f"Q5 test split loaded at {loaded_at}\nfrozen selection SHA-256 {digest}\n"
                           f"frozen_at {frozen['frozen_at']}\n", encoding="utf-8")
    Xte, yte = get_split_data()["test"]     # the only place where the classification test split is loaded
    yte = yte.to_numpy()
    out = evaluate_split(cands, fitted, Xte, yte, "test", frozen["selected_model"])
    pd.DataFrame({"row_index": Xte.index, "y": yte, **{f"p_{k}": v for k, v in out["probas"].items()}}).to_csv(
        PRED_DIR / "q5_test_proba.csv", index=False)
    TEST_PATH.write_text(json.dumps({
        "evaluated_at": _dt.datetime.now().isoformat(timespec="seconds"), "test_loaded_at": loaded_at,
        "frozen_file": FROZEN_PATH.name, "frozen_at": frozen["frozen_at"], "frozen_sha256": digest,
        "n_test": int(len(yte)), "selected_model": frozen["selected_model"],
        "selected_macro_f1_ci": {"at_oof_t": out["ci_oof_t"], "at_0.5": out["ci_0.5"]},
        "results": out["results"]}, indent=2, default=float), encoding="utf-8")
    print(f"[Q5e] test evaluated once (n={len(yte)}); selected {frozen['selected_model']}: Macro-F1 @t "
          f"{out['ci_oof_t']['macro_f1']:.4f} [{out['ci_oof_t']['ci_low']:.4f}, {out['ci_oof_t']['ci_high']:.4f}]")
    return out
