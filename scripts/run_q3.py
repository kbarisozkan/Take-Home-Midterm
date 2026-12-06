"""Run Question 3 (regression, California Housing) end to end.

Usage (from the repository root):
    python scripts/run_q3.py [--fresh]
    python scripts/run_q3.py --q3c-variants-only   # Q3c diagnostic variants only (no test split)

Order: data snapshot + own 60/20/20 split (seed 42) → Q3a audit (training split) →
Q3b/d tuning with the saved 5-fold KFold → Q3c complexity curves (+ polynomial diagnostic
variants) → Q3d regularisation
analysis → Q3e residual analysis (validation) → Q3f freeze the selection rule
(outputs/models/q3_frozen_selection.json) → ONE evaluation of all frozen models on the
Q3 test split → LaTeX macros (report/generated/q3_numbers.tex).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import REPORT_GENERATED_DIR, SEED  # noqa: E402
from src.q3_data import build_snapshot, create_split  # noqa: E402
from src.utils import set_global_seed, write_latex_macros  # noqa: E402
from src import q3_audit, q3_curves, q3_models, q3_regularization, q3_residuals  # noqa: E402


def usd(v) -> str:
    return f"{v:,.0f}".replace(",", "{,}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true", help="rebuild the Q3 snapshot and split")
    ap.add_argument("--q3c-variants-only", action="store_true",
                    help="only (re)compute the Q3c polynomial diagnostic variants (train/validation only; "
                         "does not touch the frozen selection, the Q3f results or the test split)")
    args = ap.parse_args()
    set_global_seed(SEED)
    if args.q3c_variants_only:
        t = time.perf_counter()
        q3_curves.run_polynomial_variants()
        print(f"[Q3c+] polynomial variants written ({time.perf_counter() - t:.1f} s)")
        return
    timings = {}
    t_all = time.perf_counter()

    t = time.perf_counter()
    build_snapshot(force=args.fresh)
    create_split(force=args.fresh)
    audit = q3_audit.run()
    timings["Q3a audit"] = time.perf_counter() - t
    print(f"[Q3a] split sizes {audit['splits']}")

    t = time.perf_counter(); tuned = q3_models.tune_all(); timings["Q3b tuning"] = time.perf_counter() - t
    configs, results = tuned["configs"], tuned["results"]
    t = time.perf_counter(); curves = q3_curves.run(configs); timings["Q3c curves"] = time.perf_counter() - t
    q3_curves.run_polynomial_variants()
    print("[Q3c] complexity curves (+ polynomial variants) written")
    t = time.perf_counter(); reg = q3_regularization.run(configs, results); timings["Q3d regularisation"] = time.perf_counter() - t
    print("[Q3d] regularisation analysis written")
    selected = q3_models.select(configs)
    t = time.perf_counter(); q3_residuals.run(configs, selected); timings["Q3e residuals"] = time.perf_counter() - t
    print(f"[Q3e] residual analysis written (selected model: {selected})")

    # ---- Q3f: freeze first, then a single test evaluation ----
    frozen = q3_models.freeze(configs)
    print(f"[Q3f] selection frozen in {q3_models.FROZEN_PATH.relative_to(ROOT)}: {frozen['selected_model']}")
    t = time.perf_counter(); test_tbl = q3_models.evaluate_test_once(); timings["Q3f test"] = time.perf_counter() - t
    print("[Q3f] test evaluation written")
    timings["total"] = time.perf_counter() - t_all

    # ---------------- macros ----------------
    import json
    test = json.loads(q3_models.TEST_PATH.read_text(encoding="utf-8"))["results"]
    keys = {"dummy": "Dummy", "ols": "OLS", "ridge": "Ridge", "lasso": "Lasso", "tree": "Tree", "rf": "RF"}
    m = {"QthreeNTotal": usd(audit["n_total"]), "QthreeNTrain": usd(audit["splits"]["train"]),
         "QthreeNVal": usd(audit["splits"]["val"]), "QthreeNTest": usd(audit["splits"]["test"]),
         "QthreeCapped": usd(audit["capped"]), "QthreeCappedPct": f"{100*audit['capped']/audit['n_train']:.2f}",
         "QthreeTargetSkew": f"{audit['target_skew']:.3f}",
         "QthreeAlphaRidge": f"{reg['alpha_ridge']:.4g}", "QthreeAlphaLasso": f"{reg['alpha_lasso']:.4g}",
         "QthreeLassoNonzero": str(reg["lasso_nonzero_selected"]),
         "QthreeSelected": configs[selected]["display_name"],
         "QthreeRuntimeMin": f"{timings['total']/60:.1f}"}
    for name, k in keys.items():
        c = configs[name]
        m[f"QthreeCvRmse{k}"] = usd(c["cv"]["rmse_mean"])
        m[f"QthreeCvRtwo{k}"] = f"{c['cv']['r2_mean']:.4f}"
        m[f"QthreeValRmse{k}"] = usd(c["validation"]["RMSE"])
        m[f"QthreeValRtwo{k}"] = f"{c['validation']['R2']:.4f}"
        m[f"QthreeTestRmse{k}"] = usd(test[name]["RMSE"])
        m[f"QthreeTestRtwo{k}"] = f"{test[name]['R2']:.4f}"
    tree_p, rf_p = configs["tree"]["params"], configs["rf"]["params"]
    m["QthreeTreeParams"] = ", ".join(f"{k.split('__')[1]}={v}" for k, v in tree_p.items()).replace("_", "\\_")
    m["QthreeRFParams"] = ", ".join(f"{k.split('__')[1]}={v}" for k, v in rf_p.items()).replace("_", "\\_")
    write_latex_macros(m, REPORT_GENERATED_DIR / "q3_numbers.tex")
    (ROOT / "outputs" / "q3_runtime.txt").write_text(
        "\n".join(f"{k}: {v:.1f} s" for k, v in timings.items()) + "\n", encoding="utf-8")

    print("\nModel | CV RMSE (USD) | CV R2 | Val RMSE (USD) | Val R2 | Test RMSE (USD) | Test R2")
    for name in keys:
        c = configs[name]
        print(f"{c['display_name']} | {c['cv']['rmse_mean']:,.0f} ± {c['cv']['rmse_std']:,.0f} | "
              f"{c['cv']['r2_mean']:.4f} | {c['validation']['RMSE']:,.0f} | {c['validation']['R2']:.4f} | "
              f"{test[name]['RMSE']:,.0f} | {test[name]['R2']:.4f}")
    print(f"alpha ridge={reg['alpha_ridge']:.4g}, alpha lasso={reg['alpha_lasso']:.4g} "
          f"(non-zero {reg['lasso_nonzero_selected']}/8)")
    print("Timings (s): " + ", ".join(f"{k}={v:.1f}" for k, v in timings.items()))


if __name__ == "__main__":
    main()
