"""Q4a/b/e/f – Trees and ensembles on the Adult split of Q1/Q2.

Same fixed split, same 5 saved CV folds (PredefinedSplit), the ``tree`` preprocessing
family (median imputation for numerics, most-frequent imputation + one-hot for
categoricals, no scaling; dense output for speed) and Macro-F1 as the selection
metric. Every model is tuned with GridSearchCV, refitted on the full training
split and evaluated once on the validation split. The test split is never loaded.

Reference model: the non-tree candidate with the best CV Macro-F1 in
``q2_final_configs.json`` (Naive Bayes), rebuilt and re-scored on the same folds.
"""
from __future__ import annotations

import datetime as _dt
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_val_predict
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from .config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, SEED, TABLES_DIR
from .plotting import SERIES, TEXT_SECONDARY, apply_style, plt, save_figure
from .preprocessing import make_model_pipeline
from .q2_common import (MODELS_DIR, PRED_DIR, SCORING, SELECTION_METRIC, binary_metrics, build_candidate,
                        load_configs, load_cv, load_train_val)
from .q2_validation import THRESHOLDS, macro_f1_curve
from .utils import df_to_latex, save_table

CONFIG_PATH = MODELS_DIR / "q4_final_configs.json"
N_JOBS = 4
PREP_KWARGS = {"dense": True}
ORDER = ["tree", "rf", "ada", "gb", "ref"]
LABELS = {"tree": "Decision tree", "rf": "Random forest", "ada": "AdaBoost", "gb": "Gradient boosting",
          "ref": "Naive Bayes (Q2 reference)"}
ESTIMATOR_NAMES = {"tree": "DecisionTreeClassifier", "rf": "RandomForestClassifier",
                   "ada": "AdaBoostClassifier", "gb": "GradientBoostingClassifier"}

# Grids: numeric values listed in ascending order (None = unlimited depth, listed last;
# max_features "sqrt" = sqrt(105)/105 ≈ 0.098 of the 105 encoded columns, listed first).
GRIDS = {
    "tree": {"criterion": ["gini", "entropy", "log_loss"],
             "max_depth": [4, 6, 8, 10, 12, 16, None],
             "min_samples_leaf": [1, 5, 10, 20, 50, 100],
             "ccp_alpha": [0.0, 1e-4, 3e-4, 1e-3]},
    "rf": {"n_estimators": [50, 100, 200, 500],
           "max_depth": [10, 20, None],
           "max_features": ["sqrt", 0.25, 0.5]},
    "ada": {"estimator__max_depth": [1, 2],
            "n_estimators": [50, 100, 200, 400],
            "learning_rate": [0.05, 0.1, 0.5, 1.0]},
    "gb": {"n_estimators": [100, 200, 400],
           "learning_rate": [0.05, 0.1, 0.2],
           "max_depth": [2, 3, 4]},
}
CATEGORICAL_PARAMS = {"criterion"}


def make_estimator(name: str, params: dict | None = None, n_jobs: int = 1):
    params = dict(params or {})
    if name == "tree":
        est = DecisionTreeClassifier(random_state=SEED)
    elif name == "rf":
        est = RandomForestClassifier(random_state=SEED, n_jobs=n_jobs)
    elif name == "ada":
        est = AdaBoostClassifier(estimator=DecisionTreeClassifier(random_state=SEED), random_state=SEED)
    elif name == "gb":
        est = GradientBoostingClassifier(random_state=SEED)
    else:
        raise ValueError(name)
    return est.set_params(**params)


def build_model(name: str, params: dict | None = None, n_jobs: int = 1, **prep_overrides):
    """Unfitted pipeline (tree preprocessing family) for a Q4 model."""
    return make_model_pipeline("tree", make_estimator(name, params, n_jobs), **{**PREP_KWARGS, **prep_overrides})


def build_from_config(cfg: dict, n_jobs: int = 1):
    if cfg.get("reference"):
        return build_candidate(cfg)
    return build_model(cfg["key"], cfg["params"], n_jobs=n_jobs)


def _clean(v):
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.integer):
        return int(v)
    return v


def _fmt(v):
    if v is None:
        return "None"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def search_space_table() -> pd.DataFrame:
    rows = []
    for name, g in GRIDS.items():
        n = int(np.prod([len(v) for v in g.values()]))
        rows.append({"Model": LABELS[name], "Estimator": ESTIMATOR_NAMES[name],
                     "Grid": "; ".join(f"{k.replace('estimator__', 'base tree ')} ∈ {[_fmt(x) for x in v]}"
                                       for k, v in g.items()).replace("'", ""),
                     "Candidates": n, "CV fits": 5 * n})
    rows.append({"Model": LABELS["ref"], "Estimator": "CategoricalNB",
                 "Grid": "fixed: configuration from q2_final_configs.json", "Candidates": 1, "CV fits": 5})
    return pd.DataFrame(rows)


def _ref_search(cfg):
    pipe = build_candidate(cfg)
    grid = {f"model__{k}": [v] for k, v in cfg["params"].items()}
    return pipe, grid


def tune_all() -> dict:
    Xtr, ytr, Xva, yva = load_train_val()
    cv = load_cv(Xtr.index)
    q2 = load_configs()
    ref_key = max((k for k in q2 if not k.startswith("_") and k != "dummy"),
                  key=lambda k: q2[k]["cv"]["macro_f1_mean"])
    save_table(search_space_table(), "q4_search_spaces",
               "Q4 models and hyperparameter grids (GridSearchCV on the 5 saved folds of the training split, "
               "PredefinedSplit; refit on Macro-F1; tree preprocessing family). Base learners use random_state=42.",
               col_format="llp{0.5\\linewidth}rr")
    configs, searches = {}, {}
    for name in ORDER:
        if name == "ref":
            pipe, grid = _ref_search(q2[ref_key])
        else:
            pipe = build_model(name)
            grid = {f"model__{k}": v for k, v in GRIDS[name].items()}
        t0 = time.perf_counter()
        gs = GridSearchCV(pipe, grid, scoring=SCORING, refit=SELECTION_METRIC, cv=cv, n_jobs=N_JOBS,
                          return_train_score=(name == "tree"), error_score="raise")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Bins whose width are too small")
            gs.fit(Xtr, ytr)
        secs = time.perf_counter() - t0
        res = pd.DataFrame(gs.cv_results_)
        for key in grid:   # exact parameter values (None kept) from the params dicts
            res["p_" + key.replace("model__", "")] = pd.Series([prm[key] for prm in res["params"]], dtype=object)
        res.drop(columns=["params"]).to_csv(TABLES_DIR / f"q4_cv_results_{name}.csv", index=False)
        i = gs.best_index_
        params = {k.replace("model__", ""): _clean(v) for k, v in gs.best_params_.items()}
        cfg = {"key": name, "display_name": LABELS[name], "prep_family": "tree", "prep_kwargs": PREP_KWARGS,
               "estimator": ESTIMATOR_NAMES.get(name), "params": params,
               "selection": "max mean 5-fold CV Macro-F1 on the training split (GridSearchCV, refit on full training split)",
               "cv": {"macro_f1_mean": res["mean_test_f1_macro"][i], "macro_f1_std": res["std_test_f1_macro"][i],
                      "macro_f1_folds": [res[f"split{k}_test_f1_macro"][i] for k in range(5)],
                      "accuracy_mean": res["mean_test_accuracy"][i],
                      "balanced_accuracy_mean": res["mean_test_balanced_accuracy"][i],
                      "roc_auc_mean": res["mean_test_roc_auc"][i], "pr_auc_mean": res["mean_test_average_precision"][i],
                      "mean_fit_time_s": res["mean_fit_time"][i], "n_candidates": int(len(res)),
                      "search_time_s": secs, "refit_time_s": gs.refit_time_}}
        if name == "ref":
            cfg = {**q2[ref_key], **{k: cfg[k] for k in ("key", "cv")}, "reference": f"q2_final_configs.json:{ref_key}",
                   "display_name": LABELS["ref"]}
        cfg["cv"] = {k: ([_clean(x) for x in v] if isinstance(v, list) else _clean(v)) for k, v in cfg["cv"].items()}
        configs[name] = cfg
        searches[name] = {"results": res, "best": gs.best_estimator_}
        print(f"[Q4a] {name}: {len(res)} candidates, CV Macro-F1 {cfg['cv']['macro_f1_mean']:.4f} "
              f"± {cfg['cv']['macro_f1_std']:.4f}, params {params} ({secs:.1f}s)")
    return {"configs": configs, "searches": searches}


# ---------------------------------------------------------------------------
# validation, OOF threshold (Q2 rule), predictions, configs, comparison
# ---------------------------------------------------------------------------
def evaluate(configs: dict, searches: dict) -> dict:
    Xtr, ytr, Xva, yva = load_train_val()
    cv = load_cv(Xtr.index)
    val_proba, oof = {}, {}
    for name in ORDER:
        model = searches[name]["best"]          # refitted on the full training split by GridSearchCV
        t0 = time.perf_counter()
        val_proba[name] = model.predict_proba(Xva)[:, 1]
        pred_s = time.perf_counter() - t0
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Bins whose width are too small")
            oof[name] = cross_val_predict(build_from_config(configs[name]), Xtr, ytr, cv=cv,
                                          method="predict_proba", n_jobs=N_JOBS)[:, 1]
        curve = macro_f1_curve(ytr, oof[name])
        t = float(THRESHOLDS[int(np.argmax(curve))])
        cfg = configs[name]
        cfg["timing"] = {"refit_train_s": cfg["cv"]["refit_time_s"], "predict_val_s": pred_s,
                         "predict_val_ms_per_1000_rows": 1000 * pred_s / len(yva) * 1000}
        cfg["validation"] = {k: _clean(v) for k, v in binary_metrics(yva, val_proba[name]).items()}
        cfg["threshold"] = {"default": 0.5, "oof_macro_f1": t, "oof_macro_f1_at_t": float(curve.max()),
                            "rule": "argmax of OOF Macro-F1 over thresholds 0.05..0.95 (step 0.01), training split only"}
        cfg["validation_at_oof_threshold"] = {k: _clean(v) for k, v in binary_metrics(yva, val_proba[name], t).items()}
        print(f"[Q4f] {name}: val Macro-F1 {cfg['validation']['Macro-F1']:.4f}, OOF t={t:.2f} → "
              f"{cfg['validation_at_oof_threshold']['Macro-F1']:.4f}")
    pd.DataFrame({"row_index": Xva.index, "y": yva, **{f"p_{k}": v for k, v in val_proba.items()}}).to_csv(
        PRED_DIR / "q4_val_proba.csv", index=False)
    pd.DataFrame({"row_index": Xtr.index, "y": ytr, "fold": cv.test_fold,
                  **{f"p_{k}": v for k, v in oof.items()}}).to_csv(PRED_DIR / "q4_oof_proba.csv", index=False)
    return {"val_proba": val_proba, "oof": oof}


def grid_boundary_table(configs: dict) -> pd.DataFrame:
    rows = []
    for name, grid in GRIDS.items():
        for key, values in grid.items():
            sel = configs[name]["params"][key]
            if key in CATEGORICAL_PARAMS:
                edge = "n/a (categorical)"
            else:
                pos = [i for i, v in enumerate(values) if (v is None and sel is None) or
                       (v is not None and sel is not None and (v == sel or
                        (not isinstance(v, str) and not isinstance(sel, str) and np.isclose(v, sel))))][0]
                edge = "lower edge" if pos == 0 else ("upper edge" if pos == len(values) - 1 else "no (interior)")
            rows.append({"Model": LABELS[name], "Hyperparameter": key.replace("estimator__", "base tree "),
                         "Selected": _fmt(sel), "Grid": ", ".join(_fmt(v) for v in values), "At grid boundary": edge})
        configs[name]["grid_boundary"] = [r for r in rows if r["Model"] == LABELS[name]]
    df = pd.DataFrame(rows)
    save_table(df, "q4_grid_boundary_check",
               "Q4 position of each CV-selected hyperparameter in its grid (grid values in ascending order; "
               "max_depth=None = unlimited, treated as the largest value; max_features sqrt ≈ 0.098).",
               col_format="llllp{0.18\\linewidth}")
    return df


def write_configs(configs: dict) -> None:
    out = {"_meta": {"created": _dt.datetime.now().isoformat(timespec="seconds"), "seed": SEED,
                     "split": "data/splits/{train,val}_idx.csv (test split not loaded)",
                     "cv": "data/splits/train_cv5_folds.csv (PredefinedSplit)", "selection_metric": "f1_macro",
                     "preprocessing": "tree family (src/preprocessing.py), dense output",
                     "rebuild": "src.q4_models.build_from_config(cfg)"}}
    for name in ORDER:
        out[name] = configs[name]
    CONFIG_PATH.write_text(json.dumps(out, indent=2, default=_clean), encoding="utf-8")


def comparison_table(configs: dict) -> pd.DataFrame:
    rows = []
    for name in ORDER:
        c = configs[name]
        params = ", ".join(f"{k.replace('estimator__', 'base_')}={_fmt(v)}" for k, v in c["params"].items())
        if name == "ref":
            params = f"CategoricalNB, {c['prep_kwargs'].get('n_bins')} bins, {params}"
        rows.append({"Model": c["display_name"], "Selected hyperparameters": params,
                     "CV Macro-F1": f"{c['cv']['macro_f1_mean']:.4f} ± {c['cv']['macro_f1_std']:.4f}",
                     "Val Macro-F1 @0.5": f"{c['validation']['Macro-F1']:.4f}",
                     "OOF t": f"{c['threshold']['oof_macro_f1']:.2f}",
                     "Val Macro-F1 @OOF t": f"{c['validation_at_oof_threshold']['Macro-F1']:.4f}",
                     "Val Accuracy": f"{c['validation']['Accuracy']:.4f}",
                     "Val ROC-AUC": f"{c['validation']['ROC-AUC']:.4f}",
                     "Val PR-AUC": f"{c['validation']['PR-AUC']:.4f}",
                     "Grid search (s)": f"{c['cv']['search_time_s']:.1f}",
                     "Train time (s)": f"{c['timing']['refit_train_s']:.2f}",
                     "Inference (ms / 1000 rows)": f"{c['timing']['predict_val_ms_per_1000_rows']:.1f}"})
    df = pd.DataFrame(rows)
    save_table(df, "q4e_comparison",
               "Q4e comparison: 5-fold CV Macro-F1 (mean ± SD, training split) and validation metrics of each "
               "finalized model (refit on the training split; Accuracy/ROC-AUC/PR-AUC at threshold 0.5). Train time = "
               "single refit on the 29,304 training rows (single-threaded estimator, GridSearchCV refit_time_); "
               "inference = predict_proba on the 9,769 validation rows incl. preprocessing.",
               col_format="lp{0.2\\linewidth}" + "l" * 10)
    return df


# ---------------------------------------------------------------------------
# Q4b – single tree: criterion comparison, depth-3 tree, leaf rules
# ---------------------------------------------------------------------------
def readable_name(raw: str) -> tuple[str, str | None]:
    """'cat__marital-status_Married-civ-spouse' -> ('marital-status', 'Married-civ-spouse'); 'num__age' -> ('age', None)."""
    body = raw.split("__", 1)[1]
    if raw.startswith("num"):
        return body, None
    col = max((c for c in CATEGORICAL_FEATURES if body.startswith(c + "_")), key=len)
    return col, body[len(col) + 1:]


def original_column(raw: str) -> str:
    return readable_name(raw)[0]


def _condition(raw: str, thr: float, left: bool) -> str:
    col, level = readable_name(raw)
    if level is not None:
        return f"{col} {'≠' if left else '='} {level}"
    return f"{col} {'≤' if left else '>'} {thr:.4g}"


def _simplify(path) -> str:
    """Merge the tests of one path: tightest numeric bounds per column (lo < x ≤ hi); for a categorical
    column an '=' test makes the '≠' tests of the same column redundant. Order of first appearance kept."""
    order, num, eq, neq = [], {}, {}, {}
    for raw, thr, left in path:
        col, level = readable_name(raw)
        if col not in order:
            order.append(col)
        if level is None:
            lo, hi = num.get(col, (None, None))
            if left:
                hi = thr if hi is None else min(hi, thr)
            else:
                lo = thr if lo is None else max(lo, thr)
            num[col] = (lo, hi)
        elif left:
            neq.setdefault(col, []).append(level)
        else:
            eq[col] = level
    parts = []
    for col in order:
        if col in num:
            lo, hi = num[col]
            if lo is not None and hi is not None:
                parts.append(f"{lo:.4g} < {col} ≤ {hi:.4g}")
            else:
                parts.append(f"{col} ≤ {hi:.4g}" if hi is not None else f"{col} > {lo:.4g}")
        elif col in eq:
            parts.append(f"{col} = {eq[col]}")
        else:
            parts.append(f"{col} ∉ {{{', '.join(neq[col])}}}" if len(neq[col]) > 1 else f"{col} ≠ {neq[col][0]}")
    return " AND ".join(parts) or "(root)"


def leaf_rules(tree, names) -> pd.DataFrame:
    """One row per leaf: simplified rule (merged bounds), full path as split, depth, counts, class distribution."""
    t = tree.tree_
    rows = []

    def walk(node, path):
        if t.children_left[node] == -1:
            n = int(t.n_node_samples[node])
            frac = t.value[node][0] / t.value[node][0].sum()
            rows.append({"leaf_id": node, "Rule": _simplify(path), "depth": len(path),
                         "Full path": " AND ".join(_condition(r, th, lf) for r, th, lf in path) or "(root)", "n": n,
                         "n <=50K": int(round(frac[0] * n)), "n >50K": int(round(frac[1] * n)),
                         "P(>50K)": frac[1], "Predicted": ">50K" if frac[1] > 0.5 else "<=50K"})
            return
        f, thr = t.feature[node], t.threshold[node]
        walk(t.children_left[node], path + [(names[f], thr, True)])
        walk(t.children_right[node], path + [(names[f], thr, False)])

    walk(0, [])
    return pd.DataFrame(rows)


def tree_analysis(configs: dict, searches: dict) -> dict:
    Xtr, ytr, Xva, yva = load_train_val()
    res = searches["tree"]["results"]
    best = configs["tree"]["params"]
    rows = []
    for crit in GRIDS["tree"]["criterion"]:
        sub = res[res["p_criterion"] == crit]
        i = sub["mean_test_f1_macro"].idxmax()
        p = {k: _clean(sub.at[i, "p_" + k]) for k in GRIDS["tree"]}
        m = build_model("tree", p).fit(Xtr, ytr)
        vm = binary_metrics(yva, m.predict_proba(Xva)[:, 1])
        same = res[(res["p_criterion"] == crit) & (res["p_min_samples_leaf"] == best["min_samples_leaf"]) &
                   (res["p_ccp_alpha"] == best["ccp_alpha"]) &
                   res["p_max_depth"].map(lambda v: v == best["max_depth"])]
        assert len(same) == 1
        rows.append({"Criterion": crit,
                     "Best params (within criterion)": f"max_depth={_fmt(p['max_depth'])}, "
                                                       f"min_samples_leaf={p['min_samples_leaf']}, ccp_alpha={_fmt(p['ccp_alpha'])}",
                     "CV Macro-F1 (best)": f"{sub.at[i, 'mean_test_f1_macro']:.4f} ± {sub.at[i, 'std_test_f1_macro']:.4f}",
                     "CV Macro-F1 @overall-best params": f"{same['mean_test_f1_macro'].iloc[0]:.4f}",
                     "Train-fold Macro-F1 (best)": f"{sub.at[i, 'mean_train_f1_macro']:.4f}",
                     "Val Macro-F1": f"{vm['Macro-F1']:.4f}", "Val ROC-AUC": f"{vm['ROC-AUC']:.4f}",
                     "Leaves": m[-1].get_n_leaves(), "Depth": m[-1].get_depth(),
                     "Mean fit time (s)": f"{sub.at[i, 'mean_fit_time']:.2f}"})
    crit_tbl = pd.DataFrame(rows)
    save_table(crit_tbl, "q4b_criterion_comparison",
               "Q4b split criterion comparison for the single decision tree: best configuration within each criterion "
               "(5-fold CV), CV Macro-F1 of each criterion at the overall-best max_depth/min_samples_leaf/ccp_alpha, "
               "and validation metrics of the within-criterion best tree refitted on the training split.",
               col_format="lp{0.22\\linewidth}" + "l" * 8)
    plot_tree_cv(res)

    # ---- depth-3 tree with readable names ----
    small = build_model("tree", {"max_depth": 3, "criterion": best["criterion"]}).fit(Xtr, ytr)
    names = small[0].get_feature_names_out()
    readable = [(lambda c, l: c if l is None else f"{c} = {l}")(*readable_name(n)) for n in names]
    apply_style()
    fig, ax = plt.subplots(figsize=(19, 7.5))
    plot_tree(small[-1], feature_names=readable, class_names=["<=50K", ">50K"], filled=True, rounded=True,
              impurity=True, proportion=False, fontsize=9, ax=ax)
    ax.set_title(f"Q4b – Decision tree with max_depth=3 (criterion={best['criterion']}, training split). "
                 "One-hot tests: 'col = level <= 0.5' is True (left) when the row is NOT that level.",
                 color=TEXT_SECONDARY)
    save_figure(fig, "q4b_tree_depth3")
    leaves3 = leaf_rules(small[-1], names).assign(Tree="depth-3 tree")
    sel = searches["tree"]["best"]
    sel_names = sel[0].get_feature_names_out()
    leaves_sel = leaf_rules(sel[-1], sel_names).nlargest(5, "n").assign(Tree="selected tree (5 largest leaves)")
    leaves = pd.concat([leaves3, leaves_sel], ignore_index=True)
    leaves = leaves[["Tree", "leaf_id", "depth", "Rule", "n", "n <=50K", "n >50K", "P(>50K)", "Predicted", "Full path"]]
    leaves.to_csv(TABLES_DIR / "q4b_leaf_rules.csv", index=False, encoding="utf-8-sig")
    tex = leaves.drop(columns="Full path")
    tex["P(>50K)"] = tex["P(>50K)"].map(lambda v: f"{v:.3f}")
    (TABLES_DIR / "q4b_leaf_rules.tex").write_text(df_to_latex(
        tex, caption="Q4b decision paths: all 8 leaves of the depth-3 tree and the 5 largest leaves of the selected "
                     "tree (training-split counts and class distribution). Rules are the root-to-leaf tests with "
                     "repeated tests on a column merged into one interval or set; the unmerged paths are in "
                     "q4b\\_tree\\_rules.txt and q4b\\_leaf\\_rules.csv.",
        label="tab:q4b_leaf_rules", col_format="p{0.11\\linewidth}rrp{0.42\\linewidth}rrrrl", longtable=True),
        encoding="utf-8")
    with open(TABLES_DIR / "q4b_tree_rules.txt", "w", encoding="utf-8") as fh:
        fh.write("Q4b – depth-3 decision tree (criterion=%s), fitted on the training split\n\n" % best["criterion"])
        fh.write(export_text(small[-1], feature_names=readable, show_weights=True, decimals=3))
        fh.write("\n\nDecision paths (rule, n, class distribution)\n")
        for _, r in leaves.iterrows():
            fh.write(f"\n[{r['Tree']}, leaf {r['leaf_id']}, depth {r['depth']}] IF {r['Rule']}\n"
                     f"    full path: {r['Full path']}\n    n={r['n']}, <=50K={r['n <=50K']}, "
                     f">50K={r['n >50K']}, P(>50K)={r['P(>50K)']:.3f} -> predict {r['Predicted']}\n")
    return {"criterion": crit_tbl, "leaves": leaves}


def plot_tree_cv(res):
    apply_style()
    fig, ax = plt.subplots(figsize=(8, 4.4))
    depth = res["p_max_depth"].map(lambda v: 30 if v is None else int(v))
    for crit, color, ls in zip(GRIDS["tree"]["criterion"], SERIES, ["-", "--", ":"]):
        sub = res[res["p_criterion"] == crit].assign(depth=depth)
        g = sub.loc[sub.groupby("depth")["mean_test_f1_macro"].idxmax()].sort_values("depth")
        ax.plot(g["depth"], g["mean_test_f1_macro"], color=color, ls=ls, marker="o", markersize=4,
                label=f"{crit}: CV (best leaf/ccp_alpha per depth)")
        ax.plot(g["depth"], g["mean_train_f1_macro"], color=color, ls=ls, lw=1, alpha=0.5, marker="x", markersize=4,
                label=f"{crit}: training folds")
    ax.set_xticks([4, 6, 8, 10, 12, 16, 30], ["4", "6", "8", "10", "12", "16", "None"])
    ax.set_xlabel("max_depth")
    ax.set_ylabel("Macro-F1")
    ax.legend(fontsize=7.5, loc="lower right", ncol=1)
    ax.set_title("Q4b – Decision tree: Macro-F1 by depth and criterion (5-fold CV)", color=TEXT_SECONDARY)
    fig.tight_layout()
    return save_figure(fig, "q4b_tree_cv")
