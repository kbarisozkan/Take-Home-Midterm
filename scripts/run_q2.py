"""Run Question 2 end to end (requires the Q1 split and folds: run scripts/run_q1.py first).

Usage (from the repository root):
    python scripts/run_q2.py

Steps: Q2a/b GridSearchCV tuning → finalized configs (outputs/models/q2_final_configs.json)
→ Q2c validation evaluation + OOF threshold analysis → Q2d imbalance interventions
→ Q2e error analysis → LaTeX number macros (report/generated/q2_numbers.tex).
The test split is never loaded.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import REPORT_GENERATED_DIR, SEED, SPLITS_DIR  # noqa: E402
from src.q2_common import CONFIG_PATH  # noqa: E402
from src.utils import set_global_seed, write_latex_macros  # noqa: E402
from src import q2_errors, q2_imbalance, q2_tuning, q2_validation  # noqa: E402


def _num(v, d=4):
    return f"{v:.{d}f}"


def main() -> None:
    if not (SPLITS_DIR / "train_cv5_folds.csv").exists():
        raise SystemExit("Missing data/splits/train_cv5_folds.csv – run scripts/run_q1.py first.")
    warnings.filterwarnings("ignore", message="Bins whose width are too small")
    set_global_seed(SEED)
    timings = {}
    t_all = time.perf_counter()

    t = time.perf_counter(); tune = q2_tuning.run(); timings["Q2a/b tuning"] = time.perf_counter() - t
    configs = tune["configs"]
    t = time.perf_counter()
    val = q2_validation.run(configs, tune["nb_variant_configs"])
    timings["Q2c validation+OOF"] = time.perf_counter() - t
    print("[Q2c] validation metrics and threshold analysis written")

    # finalized configurations (read by Q4 and Q5)
    out = {"_meta": {"seed": SEED, "selection_metric": "Macro-F1 (mean over the 5 saved CV folds of the training split)",
                     "folds": "data/splits/train_cv5_folds.csv", "split": "data/splits/{train,val}_idx.csv",
                     "rebuild": "src.q2_common.build_candidate(config)",
                     "test_split_used": False},
           **configs}
    CONFIG_PATH.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"[Q2] configs written to {CONFIG_PATH.relative_to(ROOT)}")

    t = time.perf_counter(); imb = q2_imbalance.run(configs); timings["Q2d imbalance"] = time.perf_counter() - t
    print("[Q2d] imbalance interventions written")
    t = time.perf_counter(); err = q2_errors.run(configs, val["val_proba"]); timings["Q2e errors"] = time.perf_counter() - t
    print("[Q2e] error analysis written")

    # ---------------- LaTeX macros ----------------
    def cvpm(name):
        c = configs[name]["cv"]
        return f"${c['macro_f1_mean']:.4f} \\pm {c['macro_f1_std']:.4f}$"

    macros = {}
    for key, name in (("Dummy", "dummy"), ("LR", "logreg"), ("NB", "naive_bayes"), ("KNN", "knn")):
        v = configs[name]["validation"]
        macros[f"CvFone{key}"] = cvpm(name)
        macros[f"ValFone{key}"] = _num(v["Macro-F1"])
        macros[f"ValAcc{key}"] = _num(v["Accuracy"])
        macros[f"ValAUC{key}"] = _num(v["ROC-AUC"])
        macros[f"ValAP{key}"] = _num(v["PR-AUC"])
        macros[f"ValRecPos{key}"] = _num(v["R(>50K)"])
        if name != "dummy":
            macros[f"Thr{key}"] = f"{configs[name]['threshold']['oof_macro_f1']:.2f}"
            macros[f"ValFoneThr{key}"] = _num(configs[name]["validation_at_oof_threshold"]["Macro-F1"])
    lr, nb, kn = configs["logreg"]["params"], configs["naive_bayes"], configs["knn"]["params"]
    macros.update({
        "LRC": f"{lr['C']:g}", "LRClassWeight": str(lr["class_weight"]).replace("_", "\\_"),
        "NBRep": nb["representation"], "NBEstimator": nb["estimator"],
        "NBParams": ", ".join(f"{k.replace('_', chr(92) + '_')}={v}" for k, v in nb["params"].items()),
        "KNNk": str(kn["n_neighbors"]), "KNNWeights": kn["weights"], "KNNp": str(kn["p"]),
        "ErrModel": configs[err["facts"]["model"]]["display_name"],
        "ErrWrong": f"{err['facts']['n_wrong']:,}".replace(",", "{,}"),
        "ErrFP": f"{err['facts']['n_fp']:,}".replace(",", "{,}"),
        "ErrFN": f"{err['facts']['n_fn']:,}".replace(",", "{,}"),
        "NBBoundaryNote": "; ".join(
            f"{r['Hyperparameter'].replace('_', '\\_')} = {r['Selected']} ({r['At grid boundary']})"
            for r in configs["naive_bayes"]["grid_boundary"]),
        "NCandidatesTotal": str(sum(c["cv"]["n_candidates"] for c in configs.values())),
    })
    timings["total"] = time.perf_counter() - t_all
    macros["QtwoRuntimeMin"] = f"{timings['total'] / 60:.1f}"
    write_latex_macros(macros, REPORT_GENERATED_DIR / "q2_numbers.tex")
    (ROOT / "outputs" / "q2_runtime.txt").write_text(
        "\n".join(f"{k}: {v:.1f} s" for k, v in timings.items()) + "\n", encoding="utf-8")

    print("\nModel | CV Macro-F1 (mean ± SD) | Val Macro-F1 @0.5 | Val Macro-F1 @OOF threshold")
    for name in ("dummy", "logreg", "naive_bayes", "knn"):
        c = configs[name]
        thr = c.get("validation_at_oof_threshold", {}).get("Macro-F1")
        print(f"{c['display_name']} | {c['cv']['macro_f1_mean']:.4f} ± {c['cv']['macro_f1_std']:.4f} | "
              f"{c['validation']['Macro-F1']:.4f} | {'' if thr is None else f'{thr:.4f}'}")
    print("Timings (s): " + ", ".join(f"{k}={v:.1f}" for k, v in timings.items()))


if __name__ == "__main__":
    main()
