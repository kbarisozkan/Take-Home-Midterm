"""Run Question 4 (trees and ensembles on the Adult split) end to end.

Usage (from the repository root):
    python scripts/run_q4.py            # full run
    python scripts/run_q4.py --smoke    # tiny grids, only to check the code path (outputs are overwritten by a full run)
    python scripts/run_q4.py --post-only  # rebuild Q4b tree outputs and the Q4d table/figure from saved results
    python scripts/run_q4.py --extend     # targeted grid extension for edge selections (after the full run)

Order: Q4a GridSearchCV of decision tree, random forest, AdaBoost, gradient boosting and the
Q2 reference (Naive Bayes) on the 5 saved folds → Q4f validation metrics, OOF probabilities and
OOF thresholds (Q2 rule), predictions, q4_final_configs.json, grid-boundary table → Q4e comparison
table → Q4b tree analysis → Q4c random-forest curves and tree correlation → Q4d boosting staged
curves → Q4e importance analyses → LaTeX macros (report/generated/q4_numbers.tex).
The test split is never loaded.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import REPORT_GENERATED_DIR, SEED  # noqa: E402
from src.utils import set_global_seed, write_latex_macros  # noqa: E402
from src import q4_ensembles, q4_extension, q4_importance, q4_models  # noqa: E402


def _smoke():
    q4_models.GRIDS.update({
        "tree": {"criterion": ["gini", "entropy", "log_loss"], "max_depth": [4, None], "min_samples_leaf": [20],
                 "ccp_alpha": [0.0]},
        "rf": {"n_estimators": [20], "max_depth": [10], "max_features": ["sqrt"]},
        "ada": {"estimator__max_depth": [1], "n_estimators": [20], "learning_rate": [0.5, 1.0]},
        "gb": {"n_estimators": [20], "learning_rate": [0.1, 0.2], "max_depth": [2]}})
    q4_ensembles.RF_STEPS[:] = [5, 10, 20]
    q4_ensembles.CORR_MAX_FEATURES[:] = ["sqrt", 1.0]
    q4_importance.N_REPEATS = 2


def post_only() -> None:
    """Rebuild the Q4b tree outputs and the Q4d table/figure from the saved results without re-tuning:
    q4_final_configs.json + q4_cv_results_tree.csv (selected tree refitted on the training split) and
    q4d_staged_curves.csv. Validation/OOF results, configs and macros are not changed."""
    import json

    import pandas as pd

    from src.config import TABLES_DIR

    configs = json.loads(q4_models.CONFIG_PATH.read_text(encoding="utf-8"))
    res = pd.read_csv(TABLES_DIR / "q4_cv_results_tree.csv")
    res["p_max_depth"] = pd.Series([None if pd.isna(v) else int(v) for v in res["p_max_depth"]],
                                   index=res.index, dtype=object)
    res["p_min_samples_leaf"] = res["p_min_samples_leaf"].astype(int)
    res["p_criterion"] = res["p_criterion"].astype(object)
    from src.q2_common import load_train_val
    Xtr, ytr, _, _ = load_train_val()
    best = q4_models.build_model("tree", configs["tree"]["params"]).fit(Xtr, ytr)
    q4_models.tree_analysis(configs, {"tree": {"results": res, "best": best}})
    print("[Q4b] tree analysis rebuilt")
    q4_ensembles.staged_from_csv(configs)
    print("[Q4d] staged summary and figure rebuilt")


def tex(s: str) -> str:
    return s.replace("_", "\\_")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--post-only", action="store_true",
                    help="rebuild Q4b tree outputs and the Q4d table/figure from saved results (no tuning)")
    ap.add_argument("--extend", action="store_true",
                    help="targeted grid extension for edge selections, on top of a finished full run")
    args = ap.parse_args()
    set_global_seed(SEED)
    if args.post_only:
        post_only()
        return
    if args.extend:
        extend()
        return
    if args.smoke:
        _smoke()
    timings = {}
    t_all = time.perf_counter()

    t = time.perf_counter(); tuned = q4_models.tune_all(); timings["Q4a tuning"] = time.perf_counter() - t
    configs, searches = tuned["configs"], tuned["searches"]
    t = time.perf_counter(); q4_models.evaluate(configs, searches); timings["Q4f validation+OOF"] = time.perf_counter() - t
    q4_models.grid_boundary_table(configs)
    q4_models.write_configs(configs)
    print(f"[Q4f] configs written to {q4_models.CONFIG_PATH.relative_to(ROOT)}")
    q4_models.comparison_table(configs)
    t = time.perf_counter(); q4_models.tree_analysis(configs, searches); timings["Q4b tree"] = time.perf_counter() - t
    print("[Q4b] tree analysis written")
    t = time.perf_counter()
    q4_ensembles.rf_curves(configs)
    q4_ensembles.rf_tree_correlation(configs)
    timings["Q4c random forest"] = time.perf_counter() - t
    print("[Q4c] random-forest curves and tree correlation written")
    t = time.perf_counter(); q4_ensembles.staged_curves(configs); timings["Q4d staged"] = time.perf_counter() - t
    print("[Q4d] staged boosting curves written")
    t = time.perf_counter(); q4_importance.run(configs, searches); timings["Q4e importance"] = time.perf_counter() - t
    print("[Q4e] importance analyses written")
    timings["total"] = time.perf_counter() - t_all
    (ROOT / "outputs" / "q4_runtime.txt").write_text(
        "\n".join(f"{k}: {v:.1f} s" for k, v in timings.items()) + "\n", encoding="utf-8")
    write_macros(configs)
    print_summary(configs)
    print("Timings (s): " + ", ".join(f"{k}={v:.1f}" for k, v in timings.items()))


def extend() -> None:
    """Targeted grid extension on top of a finished full run (reads/writes q4_final_configs.json)."""
    import json

    configs = json.loads(q4_models.CONFIG_PATH.read_text(encoding="utf-8"))
    meta = configs.pop("_meta")
    t_all = time.perf_counter()
    out = q4_extension.run(configs)
    t_search = time.perf_counter() - t_all
    q4_extension.boundary_table(configs)
    q4_models.write_configs(configs)
    print(f"[Q4 ext] configs written ({', '.join(out['adopted']) or 'no model'} updated)")
    q4_models.comparison_table(configs)
    timings = {"extension search + re-evaluation": t_search}
    if "rf" in out["adopted"]:
        t = time.perf_counter()
        sel = configs["rf"]["params"]["max_features"]
        if sel not in q4_ensembles.CORR_MAX_FEATURES:
            q4_ensembles.CORR_MAX_FEATURES[:] = (["sqrt"] + sorted(
                [v for v in q4_ensembles.CORR_MAX_FEATURES if v != "sqrt"] + [sel]))
        q4_ensembles.rf_curves(configs)
        q4_ensembles.rf_tree_correlation(configs)
        timings["extension Q4c rerun"] = time.perf_counter() - t
    searches = {n: {"best": m} for n, m in out["fitted"].items()}
    t = time.perf_counter(); q4_importance.run(configs, searches); timings["extension Q4e importance"] = time.perf_counter() - t
    timings["extension total"] = time.perf_counter() - t_all
    path = ROOT / "outputs" / "q4_runtime.txt"
    old = [ln for ln in path.read_text(encoding="utf-8").splitlines() if not ln.startswith("extension")]
    path.write_text("\n".join(old + [f"{k}: {v:.1f} s" for k, v in timings.items()]) + "\n", encoding="utf-8")
    write_macros(configs)
    print_summary(configs)
    print("Extension timings (s): " + ", ".join(f"{k}={v:.1f}" for k, v in timings.items()))


def write_macros(configs: dict) -> None:
    import numpy as np

    keys = {"tree": "Tree", "rf": "RF", "ada": "Ada", "gb": "GB", "ref": "Ref"}
    runtime = {}
    for line in (ROOT / "outputs" / "q4_runtime.txt").read_text(encoding="utf-8").splitlines():
        k, v = line.rsplit(":", 1)
        runtime[k.strip()] = float(v.strip().split()[0])
    n_orig = sum(int(np.prod([len(v) for v in g.values()])) for g in q4_models.GRIDS.values()) + 1
    m = {"QfourRuntimeMin": f"{runtime['total'] / 60:.1f}", "QfourNCandidates": str(n_orig)}
    if "extension total" in runtime:
        m["QfourExtRuntimeMin"] = f"{runtime['extension total'] / 60:.1f}"
    ext = [configs[n]["display_name"] for n in ("gb", "ada", "rf") if configs[n].get("grid_extension", {}).get("adopted")]
    m["QfourExtAdopted"] = ", ".join(ext) if ext else "none"
    for name, k in keys.items():
        c = configs[name]
        m[f"QfourCvFone{k}"] = f"${c['cv']['macro_f1_mean']:.4f} \\pm {c['cv']['macro_f1_std']:.4f}$"
        m[f"QfourValFone{k}"] = f"{c['validation']['Macro-F1']:.4f}"
        m[f"QfourValFoneThr{k}"] = f"{c['validation_at_oof_threshold']['Macro-F1']:.4f}"
        m[f"QfourThr{k}"] = f"{c['threshold']['oof_macro_f1']:.2f}"
        m[f"QfourValAUC{k}"] = f"{c['validation']['ROC-AUC']:.4f}"
        m[f"QfourTrainTime{k}"] = f"{c['timing']['refit_train_s']:.2f}"
        m[f"QfourInferMs{k}"] = f"{c['timing']['predict_val_ms_per_1000_rows']:.1f}"
        if name != "ref":
            m[f"QfourParams{k}"] = tex(", ".join(f"{p.replace('estimator__', 'base_')}={v}"
                                                 for p, v in c["params"].items()))
    write_latex_macros(m, REPORT_GENERATED_DIR / "q4_numbers.tex")


def print_summary(configs: dict) -> None:
    print("\nModel | params | CV Macro-F1 | Val Macro-F1 @0.5 | OOF t | Val @t | train s | infer ms/1000")
    for name in ("tree", "rf", "ada", "gb", "ref"):
        c = configs[name]
        print(f"{c['display_name']} | {c['params']} | {c['cv']['macro_f1_mean']:.4f} ± {c['cv']['macro_f1_std']:.4f} | "
              f"{c['validation']['Macro-F1']:.4f} | {c['threshold']['oof_macro_f1']:.2f} | "
              f"{c['validation_at_oof_threshold']['Macro-F1']:.4f} | {c['timing']['refit_train_s']:.2f} | "
              f"{c['timing']['predict_val_ms_per_1000_rows']:.1f}")


if __name__ == "__main__":
    main()
