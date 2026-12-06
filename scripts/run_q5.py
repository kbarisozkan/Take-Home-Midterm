"""Run Question 5 (robustness, uncertainty, multi-criteria selection, single test evaluation).

Usage (from the repository root):
    python scripts/run_q5.py --no-test   # Q5a–d and the validation dry run of the evaluation code; no freeze, no test
    python scripts/run_q5.py             # Q5a–d, freeze (JSON + SHA-256), validation dry run, then the ONE test evaluation

Order: load the finalized Q2/Q4 candidates and their saved OOF/validation probabilities → Q5a fold-wise
Macro-F1 → fit all candidates on the training split (timed) → Q5b robustness on perturbed validation
copies → Q5c paired bootstrap → Q5d multi-criteria score and weight sensitivity → Q5e freeze the
selection (outputs/models/q5_frozen_selection.json + .sha256), dry run of the evaluation code on the
validation split, then load the test split once and evaluate every frozen candidate.
The full mode refuses to run if the test split was already loaded (outputs/models/q5_test_split_loaded.txt).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import REPORT_GENERATED_DIR, SEED  # noqa: E402
from src.q2_common import load_train_val  # noqa: E402
from src.utils import set_global_seed, write_latex_macros  # noqa: E402
from src import q5_bootstrap, q5_candidates, q5_robustness, q5_selection  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-test", action="store_true", help="stop before freezing; never load the test split")
    args = ap.parse_args()
    if not args.no_test and (q5_selection.TEST_MARKER.exists() or q5_selection.TEST_PATH.exists()):
        raise SystemExit("The Q5 test split was already loaded once (outputs/models/q5_test_split_loaded.txt). "
                         "Re-running the test evaluation is not allowed; use --no-test.")
    set_global_seed(SEED)
    timings = {}
    t_all = time.perf_counter()

    cands = q5_candidates.load_candidates()
    Xtr, ytr, Xva, yva = load_train_val()
    pr = q5_candidates.load_probas(Xtr.index, Xva.index)
    t = time.perf_counter(); fold_long = q5_candidates.foldwise(cands, pr["oof"]); timings["Q5a"] = time.perf_counter() - t
    print("[Q5a] fold-wise CV written")
    t = time.perf_counter(); fit = q5_candidates.fit_all(cands, Xtr, ytr, Xva, pr["val"]); timings["fit"] = time.perf_counter() - t
    t = time.perf_counter(); rob = q5_robustness.run(cands, fit["fitted"], Xtr, Xva, yva); timings["Q5b"] = time.perf_counter() - t

    cv_mean = fold_long.groupby("model")["macro_f1_at_0.5"].mean().sort_values(ascending=False)
    second = next(n for n in cv_mean.index if n != "gb")
    comparisons = [("gb", second)] + ([("gb", "logreg")] if second != "logreg" else [])
    print(f"[Q5c] CV ranking: {', '.join(f'{n}={v:.4f}' for n, v in cv_mean.items())}; comparisons {comparisons}")
    t = time.perf_counter()
    boot = q5_bootstrap.run(cands, {"validation": pr["val"], "OOF (training split)": pr["oof"]}, comparisons)
    timings["Q5c"] = time.perf_counter() - t
    t = time.perf_counter(); mc = q5_selection.mcda(cands, fold_long, rob["drops"], fit["timing"]); timings["Q5d"] = time.perf_counter() - t

    test = None
    if args.no_test:
        q5_selection.evaluate_split(cands, fit["fitted"], Xva, yva, "validation", mc["winner"])
        print("[Q5e] --no-test: validation dry run only; selection not frozen, test split not loaded")
    else:
        info = q5_selection.freeze(cands, mc, fold_long, fit["timing"])
        q5_selection.evaluate_split(cands, fit["fitted"], Xva, yva, "validation", mc["winner"])
        t = time.perf_counter()
        test = q5_selection.evaluate_test_once(cands, fit["fitted"], info)
        timings["Q5e test"] = time.perf_counter() - t
    timings["total"] = time.perf_counter() - t_all
    (ROOT / "outputs" / ("q5_runtime.txt" if test else "q5_runtime_no_test.txt")).write_text(
        "\n".join(f"{k}: {v:.1f} s" for k, v in timings.items()) + "\n", encoding="utf-8")
    write_macros(cands, fold_long, rob, boot, mc, test, second, timings)
    print("Timings (s): " + ", ".join(f"{k}={v:.1f}" for k, v in timings.items()))


def write_macros(cands, fold_long, rob, boot, mc, test, second, timings) -> None:
    w = mc["winner"]
    m = {"QfiveSecond": cands[second]["display_name"], "QfiveWinner": cands[w]["display_name"],
         "QfiveWinnerScore": f"{mc['scores'][w]:.3f}",
         "QfiveWinnerDirichlet": f"{mc['dirichlet_wins'][w]:.3f}",
         "QfiveOATChanged": str(int((mc["oat"]["Winner changed"] == "yes").sum())),
         "QfiveOATTotal": str(int((mc["oat"]["Winner changed"] != "–").sum())),
         "QfiveNBoot": f"{q5_bootstrap.B:,}".replace(",", "{,}"), "QfiveRuntimeMin": f"{timings['total'] / 60:.1f}"}
    keys = {"logreg": "LR", "naive_bayes": "NB", "knn": "KNN", "tree": "DT", "rf": "RF", "ada": "Ada", "gb": "GB"}
    for name, k in keys.items():
        g = fold_long[fold_long["model"] == name]
        m[f"QfiveCvHalf{k}"] = f"${g['macro_f1_at_0.5'].mean():.4f} \\pm {g['macro_f1_at_0.5'].std(ddof=0):.4f}$"
        m[f"QfiveCvThr{k}"] = f"${g['macro_f1_at_oof_t'].mean():.4f} \\pm {g['macro_f1_at_oof_t'].std(ddof=0):.4f}$"
        m[f"QfiveDropMcar{k}"] = f"{100 * rob['drops']['mcar'][name]['relative_drop_at_oof_t']:.1f}"
        m[f"QfiveDropNoise{k}"] = f"{100 * rob['drops']['noise'][name]['relative_drop_at_oof_t']:.1f}"
        m[f"QfiveScore{k}"] = f"{mc['scores'][name]:.3f}"
    for i, r in boot.iterrows():
        if not str(r["Threshold"]).startswith("OOF"):
            continue
        tag = ("Val" if r["Data"] == "validation" else "Oof") + ("Lr" if r["Comparison (A − B)"].endswith("LR") else "Second")
        m[f"QfiveBoot{tag}Delta"] = f"{r['Δ observed']:+.4f}"
        m[f"QfiveBoot{tag}CI"] = f"[{r['95% CI low']:+.4f}, {r['95% CI high']:+.4f}]"
        m[f"QfiveBoot{tag}P"] = f"{r['P(Δ > 0)']:.4f}"
    if test is not None:
        sel = test["results"][w]
        m.update({"QfiveTestFoneThr": f"{sel['at_oof_t']['Macro-F1']:.4f}",
                  "QfiveTestFoneHalf": f"{sel['at_0.5']['Macro-F1']:.4f}",
                  "QfiveTestCI": f"[{test['ci_oof_t']['ci_low']:.4f}, {test['ci_oof_t']['ci_high']:.4f}]",
                  "QfiveTestCIHalf": f"[{test['ci_0.5']['ci_low']:.4f}, {test['ci_0.5']['ci_high']:.4f}]",
                  "QfiveTestAUC": f"{sel['at_0.5']['ROC-AUC']:.4f}",
                  "QfiveTestAcc": f"{sel['at_oof_t']['Accuracy']:.4f}"})
        import json
        frozen = json.loads(q5_selection.FROZEN_PATH.read_text(encoding="utf-8"))
        m["QfiveFrozenAt"] = frozen["frozen_at"].replace("T", " ")
        m["QfiveSha"] = q5_selection.HASH_PATH.read_text(encoding="utf-8").split()[0][:16]
    write_latex_macros(m, REPORT_GENERATED_DIR / "q5_numbers.tex")


if __name__ == "__main__":
    main()
