"""Q4 targeted grid extension for hyperparameters that were selected on a grid edge.

After the full Q4 run the grid-boundary table showed edge selections for gradient
boosting, AdaBoost and the random forest. The grids are extended only in the
direction of the edge, on the same 5 saved folds (PredefinedSplit), Macro-F1:

  * gradient boosting: learning_rate ∈ {0.05, 0.1}, max_depth ∈ {5, 6}, up to 800 stages;
  * AdaBoost: base tree max_depth = 3, learning_rate ∈ {1.0, 1.5}, up to 800 stages;
    for both boosting models the number of stages is chosen by staged CV
    (``staged_predict`` on the held-out fold; argmax of the mean fold Macro-F1 over
    all combinations × stages; ties → fewer stages);
  * random forest: max_features ∈ {0.75, 1.0}, max_depth ∈ {20, None}, n_estimators = 200
    (GridSearchCV).

A model's finalized configuration is replaced only if the best extension candidate has a
higher mean CV Macro-F1 than the original-grid selection. For a replaced boosting model the
CV metrics are recomputed with ``cross_validate`` at the selected number of stages (identical
Macro-F1 to the staged value) so that the config keeps the same fields as before. The test
split is not loaded.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GridSearchCV, ParameterGrid, cross_val_predict, cross_validate

from .config import TABLES_DIR
from .plotting import SERIES, TEXT_SECONDARY, apply_style, plt, save_figure
from .q2_common import PRED_DIR, SCORING, SELECTION_METRIC, binary_metrics, load_cv, load_train_val
from .q2_validation import THRESHOLDS, macro_f1_curve
from .q4_ensembles import _staged
from .q4_models import GRIDS, LABELS, N_JOBS, _clean, _fmt, build_model
from .utils import save_table

EXTENSION = {
    "gb": {"kind": "staged", "grid": {"learning_rate": [0.05, 0.1], "max_depth": [5, 6]}, "n_max": 800},
    "ada": {"kind": "staged", "grid": {"estimator__max_depth": [3], "learning_rate": [1.0, 1.5]}, "n_max": 800},
    "rf": {"kind": "grid", "grid": {"max_features": [0.75, 1.0], "max_depth": [20, None], "n_estimators": [200]}},
}
EXT_ORDER = ["gb", "ada", "rf"]


def _grid_text(name: str) -> str:
    e = EXTENSION[name]
    parts = [f"{k.replace('estimator__', 'base tree ')} ∈ {{{', '.join(_fmt(v) for v in vals)}}}"
             for k, vals in e["grid"].items()]
    if e["kind"] == "staged":
        parts.append(f"n_estimators: staged 1–{e['n_max']}")
    return "; ".join(parts)


# ---------------------------------------------------------------------------
# searches
# ---------------------------------------------------------------------------
def staged_search(name: str, configs: dict, Xtr, ytr, Xva, yva, cv) -> dict:
    e = EXTENSION[name]
    base = {k: v for k, v in configs[name]["params"].items() if k not in e["grid"] and k != "n_estimators"}
    folds = list(cv.split(Xtr))
    all_idx = np.arange(len(ytr))
    combos = list(ParameterGrid(e["grid"]))
    jobs, keys = [], []
    for ci, combo in enumerate(combos):
        params = {**base, **combo, "n_estimators": e["n_max"]}
        for k, (tr, te) in enumerate(folds):
            jobs.append(delayed(_staged)(name, params, Xtr, ytr, tr, te)); keys.append((ci, f"fold{k}"))
        jobs.append(delayed(_staged)(name, params, Xtr, ytr, all_idx, None, Xva, yva)); keys.append((ci, "validation"))
    t0 = time.perf_counter()
    res = Parallel(n_jobs=N_JOBS)(jobs)
    secs = time.perf_counter() - t0
    rows = []
    for (ci, part), scores in zip(keys, res):
        for i, s in enumerate(scores):
            rows.append({"combo": ci, "part": part, "n_estimators": i + 1, "macro_f1": s})
    long = pd.DataFrame(rows)
    wide = long.pivot_table(index=["combo", "n_estimators"], columns="part", values="macro_f1").reset_index()
    fold_cols = [f"fold{k}" for k in range(len(folds))]
    wide = wide.dropna(subset=fold_cols)            # AdaBoost may stop early in a fold: keep common stages only
    wide["cv_mean"] = wide[fold_cols].mean(axis=1)
    wide["cv_sd"] = wide[fold_cols].std(axis=1, ddof=0)
    for key in e["grid"]:
        wide[key] = wide["combo"].map(lambda c: combos[c][key])
    wide.insert(0, "model", name)
    # best combination × stage (ties: fewer stages, then the earlier combination)
    best = wide.sort_values(["cv_mean", "n_estimators", "combo"], ascending=[False, True, True]).iloc[0]
    params = {**base, **combos[int(best["combo"])], "n_estimators": int(best["n_estimators"])}
    per_combo = []
    for ci, g in wide.groupby("combo"):
        b = g.sort_values(["cv_mean", "n_estimators"], ascending=[False, True]).iloc[0]
        last = g.iloc[-1]
        per_combo.append({"Model": LABELS[name], **{k.replace("estimator__", "base "): _fmt(combos[ci][k])
                                                    for k in e["grid"]},
                          "Best stage (CV)": str(int(b["n_estimators"])),
                          "CV Macro-F1 at best stage": f"{b['cv_mean']:.4f} ± {b['cv_sd']:.4f}",
                          "Val Macro-F1 at best stage": f"{b['validation']:.4f}",
                          f"CV Macro-F1 at {int(last['n_estimators'])}": f"{last['cv_mean']:.4f}",
                          f"Val Macro-F1 at {int(last['n_estimators'])}": f"{last['validation']:.4f}",
                          "Selected in extension": "yes" if ci == int(best["combo"]) else ""})
    return {"curves": wide, "params": params, "cv_mean": float(best["cv_mean"]), "cv_sd": float(best["cv_sd"]),
            "cv_folds": [float(best[c]) for c in fold_cols], "val_at_best": float(best["validation"]),
            "n_candidates": int(len(wide)), "search_time_s": secs, "per_combo": per_combo}


def grid_search(name: str, configs: dict, Xtr, ytr, cv) -> dict:
    e = EXTENSION[name]
    base = {k: v for k, v in configs[name]["params"].items() if k not in e["grid"]}
    grid = {f"model__{k}": v for k, v in e["grid"].items()}
    t0 = time.perf_counter()
    gs = GridSearchCV(build_model(name, base), grid, scoring=SCORING, refit=False, cv=cv, n_jobs=N_JOBS,
                      error_score="raise").fit(Xtr, ytr)
    secs = time.perf_counter() - t0
    res = pd.DataFrame(gs.cv_results_)
    for key in grid:
        res["p_" + key.replace("model__", "")] = pd.Series([prm[key] for prm in res["params"]], dtype=object)
    res.drop(columns=["params"]).to_csv(TABLES_DIR / f"q4_ext_cv_results_{name}.csv", index=False)
    i = int(res["rank_test_f1_macro"].idxmin())
    params ={**base, **{k.replace("model__", ""): _clean(gs.cv_results_["params"][i][k]) for k in grid}}
    per_combo = [{"Model": LABELS[name], **{k: _fmt(gs.cv_results_["params"][j][f"model__{k}"]) for k in e["grid"]},
                  "CV Macro-F1": f"{res.at[j, 'mean_test_f1_macro']:.4f} ± {res.at[j, 'std_test_f1_macro']:.4f}",
                  "Selected in extension": "yes" if j == i else ""} for j in range(len(res))]
    return {"results": res, "params": params, "cv_mean": float(res.at[i, "mean_test_f1_macro"]),
            "cv_sd": float(res.at[i, "std_test_f1_macro"]),
            "cv_folds": [float(res.at[i, f"split{k}_test_f1_macro"]) for k in range(5)],
            "cv_full": {"accuracy_mean": res.at[i, "mean_test_accuracy"],
                        "balanced_accuracy_mean": res.at[i, "mean_test_balanced_accuracy"],
                        "roc_auc_mean": res.at[i, "mean_test_roc_auc"],
                        "pr_auc_mean": res.at[i, "mean_test_average_precision"],
                        "mean_fit_time_s": res.at[i, "mean_fit_time"]},
            "n_candidates": int(len(res)), "search_time_s": secs, "per_combo": per_combo}


def _cv_metrics(name, params, Xtr, ytr, cv) -> dict:
    r = cross_validate(build_model(name, params), Xtr, ytr, cv=cv, scoring=SCORING, n_jobs=N_JOBS)
    return {"macro_f1_folds": [float(x) for x in r["test_f1_macro"]],
            "accuracy_mean": float(r["test_accuracy"].mean()),
            "balanced_accuracy_mean": float(r["test_balanced_accuracy"].mean()),
            "roc_auc_mean": float(r["test_roc_auc"].mean()), "pr_auc_mean": float(r["test_average_precision"].mean()),
            "mean_fit_time_s": float(r["fit_time"].mean())}


# ---------------------------------------------------------------------------
# main entry
# ---------------------------------------------------------------------------
def run(configs: dict) -> dict:
    """Run the extension, update ``configs`` in place for adopted models, refit, re-evaluate on
    validation, recompute OOF probabilities/thresholds. Returns fitted pipelines of the four
    Q4 models (training split) and the extension summary."""
    Xtr, ytr, Xva, yva = load_train_val()
    cv = load_cv(Xtr.index)
    summary, per_combo, curves = [], [], []
    adopted = []
    for name in EXT_ORDER:
        cfg = configs[name]
        orig = cfg.get("original_grid_selection") or {"params": dict(cfg["params"]), "cv": dict(cfg["cv"])}
        if EXTENSION[name]["kind"] == "staged":
            r = staged_search(name, configs | {name: {**cfg, "params": orig["params"]}}, Xtr, ytr, Xva, yva, cv)
            curves.append(r["curves"])
        else:
            r = grid_search(name, configs | {name: {**cfg, "params": orig["params"]}}, Xtr, ytr, cv)
        per_combo.extend(r["per_combo"])
        better = r["cv_mean"] > orig["cv"]["macro_f1_mean"]
        print(f"[Q4 ext] {name}: extension best {r['params']} CV {r['cv_mean']:.4f} ± {r['cv_sd']:.4f} vs original "
              f"{orig['cv']['macro_f1_mean']:.4f} → {'ADOPT' if better else 'keep original'} ({r['search_time_s']:.0f}s)")
        ext_info = {"grid": _grid_text(name), "kind": EXTENSION[name]["kind"], "best_params": r["params"],
                    "cv_macro_f1_mean": r["cv_mean"], "cv_macro_f1_std": r["cv_sd"], "cv_macro_f1_folds": r["cv_folds"],
                    "n_candidates": r["n_candidates"], "search_time_s": r["search_time_s"], "adopted": bool(better)}
        if EXTENSION[name]["kind"] == "staged":
            ext_info["selection"] = "argmax mean 5-fold CV Macro-F1 over combinations × stages (staged_predict)"
        if better:
            t0 = time.perf_counter()
            full = r["cv_full"] if "cv_full" in r else _cv_metrics(name, r["params"], Xtr, ytr, cv)
            confirm_s = time.perf_counter() - t0
            if EXTENSION[name]["kind"] == "staged":
                diff = max(abs(a - b) for a, b in zip(full["macro_f1_folds"], r["cv_folds"]))
                ext_info["cross_validate_vs_staged_max_abs_diff"] = diff
                print(f"[Q4 ext] {name}: cross_validate at n={r['params']['n_estimators']} vs staged fold Macro-F1, "
                      f"max |diff| = {diff:.2e}")
                full = {k: v for k, v in full.items() if k != "macro_f1_folds"}
            cfg["original_grid_selection"] = orig
            cfg["params"] = {k: _clean(v) for k, v in r["params"].items()}
            cfg["cv"] = {"macro_f1_mean": r["cv_mean"], "macro_f1_std": r["cv_sd"], "macro_f1_folds": r["cv_folds"],
                         **{k: _clean(v) for k, v in full.items()},
                         "n_candidates": int(orig["cv"]["n_candidates"] + r["n_candidates"]),
                         "search_time_s": float(orig["cv"]["search_time_s"] + r["search_time_s"] + confirm_s)}
            cfg["selection"] = ("max mean 5-fold CV Macro-F1 on the training split over the original grid and the "
                                "targeted extension (q4_grid_extension); refit on the full training split")
            adopted.append(name)
        elif "original_grid_selection" in cfg:          # an earlier extension run had replaced it: restore
            cfg["params"], cfg["cv"] = orig["params"], orig["cv"]
            cfg.pop("original_grid_selection")
        cfg["grid_extension"] = ext_info
        summary.append({"Model": LABELS[name], "Extension grid": ext_info["grid"],
                        "Candidates (combos × stages)": r["n_candidates"],
                        "Best extension candidate": ", ".join(f"{k.replace('estimator__', 'base_')}={_fmt(v)}"
                                                              for k, v in r["params"].items()),
                        "Extension CV Macro-F1": f"{r['cv_mean']:.4f} ± {r['cv_sd']:.4f}",
                        "Original-grid CV Macro-F1": f"{orig['cv']['macro_f1_mean']:.4f} ± "
                                                     f"{orig['cv']['macro_f1_std']:.4f}",
                        "Adopted": "yes" if better else "no", "Search time (s)": f"{r['search_time_s']:.0f}"})
    save_table(pd.DataFrame(summary), "q4_grid_extension",
               "Q4 targeted grid extension in the direction of the grid edges (same 5 saved folds, Macro-F1). Boosting: "
               "number of stages chosen by staged CV (argmax of the mean fold Macro-F1 over combinations × stages). "
               "Adopted = the extension candidate has a higher mean CV Macro-F1 than the original-grid selection.",
               col_format="lp{0.2\\linewidth}rp{0.22\\linewidth}llll")
    pc = pd.DataFrame(per_combo).astype(object).fillna("")
    pc.to_csv(TABLES_DIR / "q4_grid_extension_candidates.csv", index=False, encoding="utf-8-sig")
    if curves:
        cur = pd.concat(curves, ignore_index=True)
        cur.to_csv(TABLES_DIR / "q4_extension_staged_curves.csv", index=False)
        plot_extension(cur, configs)

    # refit every Q4 model on the training split; re-evaluate adopted models (validation, OOF, threshold)
    fitted = {}
    val_df = pd.read_csv(PRED_DIR / "q4_val_proba.csv")
    oof_df = pd.read_csv(PRED_DIR / "q4_oof_proba.csv")
    assert (val_df["row_index"].to_numpy() == Xva.index.to_numpy()).all()
    assert (oof_df["row_index"].to_numpy() == Xtr.index.to_numpy()).all()
    for name in ["tree", "rf", "ada", "gb"]:
        cfg = configs[name]
        t0 = time.perf_counter()
        model = build_model(name, cfg["params"]).fit(Xtr, ytr)
        fit_s = time.perf_counter() - t0
        fitted[name] = model
        if name not in adopted:
            continue
        t0 = time.perf_counter()
        p_val = model.predict_proba(Xva)[:, 1]
        pred_s = time.perf_counter() - t0
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Bins whose width are too small")
            p_oof = cross_val_predict(build_model(name, cfg["params"]), Xtr, ytr, cv=cv, method="predict_proba",
                                      n_jobs=N_JOBS)[:, 1]
        curve = macro_f1_curve(ytr, p_oof)
        t = float(THRESHOLDS[int(np.argmax(curve))])
        cfg["cv"]["refit_time_s"] = fit_s
        cfg["timing"] = {"refit_train_s": fit_s, "predict_val_s": pred_s,
                         "predict_val_ms_per_1000_rows": 1000 * pred_s / len(yva) * 1000}
        cfg["validation"] = {k: _clean(v) for k, v in binary_metrics(yva, p_val).items()}
        cfg["threshold"] = {"default": 0.5, "oof_macro_f1": t, "oof_macro_f1_at_t": float(curve.max()),
                            "rule": "argmax of OOF Macro-F1 over thresholds 0.05..0.95 (step 0.01), training split only"}
        cfg["validation_at_oof_threshold"] = {k: _clean(v) for k, v in binary_metrics(yva, p_val, t).items()}
        val_df[f"p_{name}"] = p_val
        oof_df[f"p_{name}"] = p_oof
        print(f"[Q4 ext] {name}: val Macro-F1 {cfg['validation']['Macro-F1']:.4f}, OOF t={t:.2f} → "
              f"{cfg['validation_at_oof_threshold']['Macro-F1']:.4f} (refit {fit_s:.1f}s)")
    val_df.to_csv(PRED_DIR / "q4_val_proba.csv", index=False)
    oof_df.to_csv(PRED_DIR / "q4_oof_proba.csv", index=False)
    return {"fitted": fitted, "adopted": adopted, "summary": summary}


# ---------------------------------------------------------------------------
# boundary table over original grid ∪ extension
# ---------------------------------------------------------------------------
def _sort_values(vals):
    strs = [v for v in vals if isinstance(v, str)]
    nums = sorted({v for v in vals if v is not None and not isinstance(v, str)})
    return strs + nums + ([None] if any(v is None for v in vals) else [])


def boundary_table(configs: dict) -> pd.DataFrame:
    rows = []
    for name, grid in GRIDS.items():
        ext = EXTENSION.get(name)
        cfg = configs[name]
        for key, values in grid.items():
            sel = cfg["params"][key]
            ext_vals = list(ext["grid"].get(key, [])) if ext else []
            staged = bool(ext and ext["kind"] == "staged" and key == "n_estimators")
            if key == "criterion":
                edge = "n/a (categorical)"
                union = values
            else:
                union = _sort_values(list(values) + ext_vals)
                if staged:
                    lo, hi = 1, ext["n_max"]
                    edge = "lower edge" if sel == lo else ("upper edge" if sel == hi else "no (interior)")
                else:
                    pos = [i for i, v in enumerate(union) if (v is None and sel is None) or
                           (v is not None and sel is not None and not isinstance(v, str) and not isinstance(sel, str)
                            and np.isclose(v, sel)) or (isinstance(v, str) and v == sel)][0]
                    edge = "lower edge" if pos == 0 else ("upper edge" if pos == len(union) - 1 else "no (interior)")
            ext_txt = (f"staged 1–{ext['n_max']}" if staged else ", ".join(_fmt(v) for v in ext_vals)) or "–"
            rows.append({"Model": LABELS[name], "Hyperparameter": key.replace("estimator__", "base tree "),
                         "Selected": _fmt(sel), "Original grid": ", ".join(_fmt(v) for v in values),
                         "Extension": ext_txt, "At boundary (original ∪ extension)": edge})
        cfg["grid_boundary"] = [r for r in rows if r["Model"] == LABELS[name]]
    df = pd.DataFrame(rows)
    save_table(df, "q4_grid_boundary_check",
               "Q4 position of each CV-selected hyperparameter among all values tried (original grid ∪ targeted "
               "extension; the extension is not a full cross product with the original grid). max_depth=None = "
               "unlimited, treated as the largest value; max_features sqrt ≈ 0.098. Staged boosting: any stage 1–800.",
               col_format="lllp{0.2\\linewidth}p{0.12\\linewidth}l")
    return df


def plot_extension(cur: pd.DataFrame, configs: dict):
    apply_style()
    names = [n for n in EXT_ORDER if n in set(cur["model"])]
    fig, axes = plt.subplots(1, len(names), figsize=(6.5 * len(names), 5.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names):
        g0 = cur[cur["model"] == name]
        keys = list(EXTENSION[name]["grid"])
        for (ci, g), color in zip(g0.groupby("combo"), SERIES):
            lab = ", ".join(f"{k.replace('estimator__', 'base ')}={_fmt(g[k].iloc[0])}" for k in keys
                            if len(EXTENSION[name]["grid"][k]) > 1 or k.startswith("estimator__"))
            ax.plot(g["n_estimators"], g["cv_mean"], color=color, lw=1.6, label=f"{lab}: CV mean")
            ax.plot(g["n_estimators"], g["validation"], color=color, lw=1.0, ls="--", label=f"{lab}: validation")
            b = g.loc[g["cv_mean"].idxmax()]
            ax.plot(b["n_estimators"], b["cv_mean"], marker="o", color=color, markersize=6)
        ax.set_title(f"{LABELS[name]} – grid extension", color=TEXT_SECONDARY)
        ax.set_xlabel("boosting stages (n_estimators)")
        ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
    late = cur[cur["n_estimators"] > 25]
    late = late if len(late) else cur
    lo = float(np.floor(min(late["cv_mean"].min(), late["validation"].min()) * 100 - 1) / 100)
    hi = float(np.ceil(max(cur["cv_mean"].max(), cur["validation"].max()) * 100 + 0.5) / 100)
    axes[0].set_ylim(lo, hi)
    axes[0].set_ylabel("Macro-F1 (threshold 0.5)")
    fig.suptitle("Q4 grid extension – staged Macro-F1: 5-fold CV mean (solid; dot = best stage) and validation "
                 f"(dashed)\n(y-axis cut at {lo:.2f}; values below it occur only in the first 25 stages – full curves "
                 "in q4_extension_staged_curves.csv)", color=TEXT_SECONDARY, fontsize=10)
    fig.tight_layout()
    return save_figure(fig, "q4_extension_staged")
