"""Run everything for the set-up and Question 1, end to end.

Usage (from the repository root):
    python scripts/run_q1.py            # reuse cached data/splits if present
    python scripts/run_q1.py --fresh    # rebuild data snapshot and split from scratch

Steps: environment summary → data snapshot → fixed split → Q1a audit → Q1b
sampling study → Q1c pipelines → Q1d leakage demo → Q1e protocol diagram →
LaTeX number macros for the report (report/generated/q1_numbers.tex).
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import REPORT_GENERATED_DIR, SEED  # noqa: E402
from src.data import build_processed_snapshot  # noqa: E402
from src.environment import write_environment  # noqa: E402
from src.splits import create_and_save_splits  # noqa: E402
from src.utils import set_global_seed, write_latex_macros  # noqa: E402
from src import q1_audit, q1_leakage, q1_pipeline, q1_protocol_diagram, q1_splits  # noqa: E402


def _fmt_int(v) -> str:
    return f"{int(v):,}".replace(",", "{,}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true", help="rebuild data snapshot and split")
    args = parser.parse_args()

    warnings.filterwarnings("ignore", message="Bins whose width are too small")
    set_global_seed(SEED)
    timings = {}

    t = time.perf_counter()
    print(write_environment())
    meta = build_processed_snapshot(force=args.fresh)
    splits = create_and_save_splits(force=args.fresh)
    timings["data+split"] = time.perf_counter() - t
    print(f"[data] {meta['n_rows']} rows, sha256={meta['sha256'][:16]}...; "
          f"split sizes: { {k: len(v) for k, v in splits.items()} }")

    t = time.perf_counter(); audit = q1_audit.run(); timings["Q1a"] = time.perf_counter() - t
    print("[Q1a] audit tables written")
    t = time.perf_counter(); sp = q1_splits.run(); timings["Q1b"] = time.perf_counter() - t
    print("[Q1b] split/sampling study written")
    t = time.perf_counter(); pp = q1_pipeline.run(); timings["Q1c"] = time.perf_counter() - t
    print("[Q1c] pipeline variants written")
    t = time.perf_counter(); lk = q1_leakage.run(); timings["Q1d"] = time.perf_counter() - t
    print("[Q1d] leakage demonstration written")
    t = time.perf_counter(); q1_protocol_diagram.run(); timings["Q1e"] = time.perf_counter() - t
    print("[Q1e] protocol diagram written")

    # ---------------- LaTeX macros with measured numbers ----------------
    sizes = sp["sizes"].set_index("Split")
    s42 = sp["seed42"].set_index(["Method", "Split"])
    ms = sp["multiseed"].set_index(["Method", "Split"])
    leak = lk["summary"].set_index(lk["summary"]["Procedure"].str[:2])

    def ms_val(method, split, col):
        return f"{ms.loc[(method, split), col]:.3f}"

    def pm(cell: str) -> str:
        return "$" + cell.replace("±", "\\pm") + "$"

    macros = {
        "Seed": str(SEED),
        "NRows": _fmt_int(audit["n_rows"]),
        "NPos": _fmt_int(audit["n_pos"]),
        "NNeg": _fmt_int(audit["n_neg"]),
        "PosRatePct": f"{100*audit['pos_rate']:.2f}",
        "ImbalanceRatio": f"{audit['imbalance_ratio']:.2f}",
        "MissingRows": _fmt_int(audit["rows_missing"]),
        "MissingRowsPct": f"{audit['rows_missing_pct']:.2f}",
        "MissingCells": _fmt_int(audit["cells_missing"]),
        "MissWorkclass": _fmt_int(audit["missing_by_col"]["workclass"]),
        "MissOccupation": _fmt_int(audit["missing_by_col"]["occupation"]),
        "MissCountry": _fmt_int(audit["missing_by_col"]["native-country"]),
        "DupRows": _fmt_int(audit["dup_full_rows"]),
        "DupFeatureRows": _fmt_int(audit["dup_feature_rows"]),
        "ConflictGroups": _fmt_int(audit["conflicting_groups"]),
        "CapGainMax": _fmt_int(audit["cg_99999"]),
        "FnlwgtUniquePct": f"{audit['fnlwgt_unique_pct']:.1f}",
        "FnlwgtSpearman": f"${audit['fnlwgt_spearman']:.4f}$",
        "NTrain": _fmt_int(sizes.loc["train", "n"]),
        "NVal": _fmt_int(sizes.loc["val", "n"]),
        "NTest": _fmt_int(sizes.loc["test", "n"]),
        "PosTrain": _fmt_int(sizes.loc["train", ">50K (n)"]),
        "PosVal": _fmt_int(sizes.loc["val", ">50K (n)"]),
        "PosTest": _fmt_int(sizes.loc["test", ">50K (n)"]),
        "RandValDevFortyTwo": f"${s42.loc[('random', 'val'), 'Deviation (pp)']:+.3f}$",
        "RandTestDevFortyTwo": f"${s42.loc[('random', 'test'), 'Deviation (pp)']:+.3f}$",
        "StratMaxDevAllSeeds": ms_val("stratified", "max over splits", "Max (pp)"),
        "RandMeanMaxDev": ms_val("random", "max over splits", "Mean |dev| (pp)"),
        "RandWorstDev": ms_val("random", "max over splits", "Max (pp)"),
        "RandShareGtHalf": f"{ms.loc[('random', 'max over splits'), 'Seeds >0.5pp (%)']:.1f}",
        "NSeeds": str(q1_splits.N_SEEDS),
        "LeakAzeroAUC": pm(leak.loc["A0", "ROC-AUC"]),
        "LeakAoneAUC": pm(leak.loc["A1", "ROC-AUC"]),
        "LeakAtwoAUC": pm(leak.loc["A2", "ROC-AUC"]),
        "LeakBoneAUC": pm(leak.loc["B1", "ROC-AUC"]),
        "LeakBtwoAUC": pm(leak.loc["B2", "ROC-AUC"]),
        "LeakConeAUC": pm(leak.loc["C1", "ROC-AUC"]),
        "LeakCtwoAUC": pm(leak.loc["C2", "ROC-AUC"]),
        "LeakAtwoDelta": pm(leak.loc["A2", "ΔROC-AUC (paired, mean ± SD)"].split(" (")[0]),
        "LeakBtwoDelta": pm(leak.loc["B2", "ΔROC-AUC (paired, mean ± SD)"].split(" (")[0]),
        "LeakCtwoDelta": pm(leak.loc["C2", "ΔROC-AUC (paired, mean ± SD)"].split(" (")[0]),
        "OneHotColumns": str(int(pp["variants"].set_index("Family").loc["linear", "Output columns"])),
    }
    write_latex_macros(macros, REPORT_GENERATED_DIR / "q1_numbers.tex")
    print("[report] macros written to report/generated/q1_numbers.tex")
    print("Timings (s): " + ", ".join(f"{k}={v:.1f}" for k, v in timings.items()))


if __name__ == "__main__":
    main()
