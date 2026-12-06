"""Q5c – paired bootstrap of Macro-F1 differences; bootstrap CI of a single Macro-F1 (used in Q5e).

Resampling unit: one row (validation row, OOF training row or test row), drawn with replacement,
B = 10,000 resamples, generator ``numpy.random.default_rng(42)``. Paired: both models are scored on
the same resample. Macro-F1 of a resample is computed from weighted confusion counts
(weights = how often each row was drawn), which equals ``f1_score(average='macro')`` on the
resampled rows. CI = 2.5 / 97.5 % percentiles; P(Δ > 0) = share of resamples with Δ > 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .config import SEED, TABLES_DIR
from .plotting import NEUTRAL, SERIES, TEXT_SECONDARY, apply_style, plt, save_figure
from .utils import save_table

B = 10_000
CHUNK = 500


def _indicators(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    return np.column_stack([(pred == 1) & (y == 1), (pred == 1) & (y == 0), (pred == 0) & (y == 1)]).astype(np.float32)


def _macro_f1(tp, fp, fn, n):
    tn = n - tp - fp - fn
    with np.errstate(invalid="ignore", divide="ignore"):
        f1_pos = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        f1_neg = np.where(2 * tn + fn + fp > 0, 2 * tn / (2 * tn + fn + fp), 0.0)
    return (f1_pos + f1_neg) / 2


def bootstrap_macro_f1(y, preds: list, n_boot: int = B, seed: int = SEED) -> np.ndarray:
    """Macro-F1 of each prediction vector on the same ``n_boot`` row resamples → array (n_boot, len(preds))."""
    y = np.asarray(y)
    n = len(y)
    M = np.hstack([_indicators(y, p) for p in preds])            # n × 3k
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, len(preds)))
    for start in range(0, n_boot, CHUNK):
        m = min(CHUNK, n_boot - start)
        idx = rng.integers(0, n, size=(m, n))
        W = np.empty((m, n), dtype=np.float32)
        for i in range(m):
            W[i] = np.bincount(idx[i], minlength=n)
        C = (W @ M).astype(np.float64)          # integer counts, exact in float32
        for k in range(len(preds)):
            out[start:start + m, k] = _macro_f1(C[:, 3 * k], C[:, 3 * k + 1], C[:, 3 * k + 2], n)
    # sanity check: the formula reproduces sklearn on the full sample
    for k, p in enumerate(preds):
        full = _macro_f1(*(_indicators(y, p).sum(axis=0).astype(np.float64)), n)
        assert abs(full - f1_score(y, p, average="macro")) < 1e-9
    return out


def paired(y, pred_a, pred_b, n_boot: int = B, seed: int = SEED) -> dict:
    boot = bootstrap_macro_f1(y, [pred_a, pred_b], n_boot, seed)
    d = boot[:, 0] - boot[:, 1]
    fa, fb = f1_score(y, pred_a, average="macro"), f1_score(y, pred_b, average="macro")
    return {"f1_a": fa, "f1_b": fb, "delta": fa - fb, "delta_boot_mean": float(d.mean()),
            "ci_low": float(np.percentile(d, 2.5)), "ci_high": float(np.percentile(d, 97.5)),
            "p_delta_gt_0": float((d > 0).mean()), "deltas": d}


def single_ci(y, pred, n_boot: int = B, seed: int = SEED) -> dict:
    boot = bootstrap_macro_f1(y, [pred], n_boot, seed)[:, 0]
    return {"macro_f1": f1_score(y, pred, average="macro"), "boot_mean": float(boot.mean()),
            "boot_sd": float(boot.std(ddof=1)),
            "ci_low": float(np.percentile(boot, 2.5)), "ci_high": float(np.percentile(boot, 97.5))}


def run(cands: dict, probas: dict, comparisons: list[tuple[str, str]]) -> pd.DataFrame:
    """``probas`` = {"validation": df, "OOF (training split)": df} with columns y + candidate names."""
    rows, dists = [], []
    for data_name, df in probas.items():
        y = df["y"].to_numpy()
        for a, b in comparisons:
            for thr_name in ("OOF t", "0.5"):
                ta = cands[a]["threshold"] if thr_name == "OOF t" else 0.5
                tb = cands[b]["threshold"] if thr_name == "OOF t" else 0.5
                pa = (df[a].to_numpy() >= ta).astype(int)
                pb = (df[b].to_numpy() >= tb).astype(int)
                r = paired(y, pa, pb)
                rows.append({"Data": data_name, "n": len(y),
                             "Comparison (A − B)": f"{cands[a]['short']} − {cands[b]['short']}",
                             "Threshold": thr_name if thr_name == "0.5" else f"OOF t (A {ta:.2f}, B {tb:.2f})",
                             "Macro-F1 A": r["f1_a"], "Macro-F1 B": r["f1_b"], "Δ observed": r["delta"],
                             "Δ bootstrap mean": r["delta_boot_mean"], "95% CI low": r["ci_low"],
                             "95% CI high": r["ci_high"], "P(Δ > 0)": r["p_delta_gt_0"]})
                dists.append((data_name, f"{cands[a]['short']} − {cands[b]['short']}", thr_name, r["deltas"],
                              r["delta"]))
                print(f"[Q5c] {data_name} {cands[a]['short']}−{cands[b]['short']} @{thr_name}: Δ={r['delta']:+.4f} "
                      f"CI [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] P(Δ>0)={r['p_delta_gt_0']:.4f}")
    df = pd.DataFrame(rows)
    save_table(df, "q5c_paired_bootstrap",
               f"Q5c paired bootstrap of the Macro-F1 difference (B = {B:,}, resampling unit = row, seed {SEED}; "
               "percentile 95% CI; P(Δ > 0) = share of resamples with Δ > 0). Validation: models fitted on the "
               "training split. OOF: out-of-fold predictions on the 5 saved folds; on OOF rows the OOF threshold was "
               "chosen on the same rows (optimistic for both models).",
               col_format="lrllrrrrrrr", float_fmt="{:.4f}")
    plot(dists)
    return df


def plot(dists):
    apply_style()
    prim = [d for d in dists if d[2] == "OOF t"]
    fig, axes = plt.subplots(1, len(prim), figsize=(3.6 * len(prim), 3.6), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, (data_name, comp, _, d, obs) in zip(axes, prim):
        ax.hist(d, bins=60, color=SERIES[0], alpha=0.7)
        ax.axvline(0, color=NEUTRAL, lw=1)
        lo, hi = np.percentile(d, [2.5, 97.5])
        for v in (lo, hi):
            ax.axvline(v, color=SERIES[1], ls="--", lw=1)
        ax.axvline(obs, color="black", lw=1.2)
        ax.set_title(f"{comp}\n{data_name}", color=TEXT_SECONDARY, fontsize=9)
        ax.set_xlabel("Δ Macro-F1 (at OOF thresholds)")
    axes[0].set_ylabel("bootstrap resamples")
    fig.suptitle("Q5c – paired bootstrap distributions of ΔMacro-F1 (black: observed; dashed: 95% percentile CI; "
                 "grey: 0)", color=TEXT_SECONDARY, fontsize=10)
    fig.tight_layout()
    return save_figure(fig, "q5c_paired_bootstrap")
