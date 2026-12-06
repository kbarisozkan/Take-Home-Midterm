"""Supporting tables for numbers quoted in report/interpretation.tex that are not in other tables.

Usage (from the repository root):
    python scripts/make_interpretation_tables.py

Uses only the training split (never the validation or test rows) and saved Q5 results; no model is fitted
and the frozen Q5 selection is not touched.

(a) outputs/tables/q2e_training_level_counts.{csv,tex}: training-split row counts and >50K counts of the
    rare levels / feature values quoted in the Q2e error analysis.
(b) outputs/tables/q5d_posthoc_noise_robustness.{csv,tex}: Q5d base-weight scores recomputed with the
    relative Macro-F1 drop under 1-sigma Gaussian noise as the robustness criterion (same raw criteria,
    min-max normalization and weights as q5d_criteria). Post-hoc, computed after the test evaluation;
    the frozen selection is unchanged.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import TABLES_DIR  # noqa: E402
from src.q2_common import load_train_val  # noqa: E402
from src.q5_candidates import CANDIDATES, SHORT  # noqa: E402
from src.q5_selection import BASE_WEIGHTS, CRITERIA, normalize  # noqa: E402
from src.utils import save_table  # noqa: E402

POSTHOC_NOTE = "post-hoc, after test; frozen selection unchanged"


def training_level_counts() -> pd.DataFrame:
    Xtr, ytr, _, _ = load_train_val()          # the validation part is not used here
    y = pd.Series(ytr, index=Xtr.index)
    married = Xtr["marital-status"] == "Married-civ-spouse"
    conditions = [
        ("native-country = Honduras", Xtr["native-country"] == "Honduras"),
        ("native-country = Dominican-Republic", Xtr["native-country"] == "Dominican-Republic"),
        ("native-country = Portugal", Xtr["native-country"] == "Portugal"),
        ("capital-gain = 99999", Xtr["capital-gain"] == 99999),
        ("capital-loss = 1902", Xtr["capital-loss"] == 1902),
        ("Married-civ-spouse & relationship = Own-child", married & (Xtr["relationship"] == "Own-child")),
        ("Married-civ-spouse & education in {Prof-school, Doctorate}",
         married & Xtr["education"].isin(["Prof-school", "Doctorate"])),
    ]
    rows = []
    for label, m in conditions:
        m = m.fillna(False).astype(bool)
        n, pos = int(m.sum()), int(y[m].sum())
        rows.append({"Condition (training split)": label, "Rows": n, ">50K": pos,
                     "Share >50K": f"{pos / n:.1%}" if n else "–"})
    df = pd.DataFrame(rows)
    save_table(df, "q2e_training_level_counts",
               f"Training-split counts ({len(Xtr):,} rows) of the rare levels and feature values quoted in the Q2e "
               "error analysis (missing values count as not matching).",
               col_format="lrrr")
    return df


def posthoc_noise_scores() -> pd.DataFrame:
    full = pd.read_csv(TABLES_DIR / "q5d_criteria_full.csv").set_index("model").loc[CANDIDATES]
    summ = pd.read_csv(TABLES_DIR / "q5b_robustness_summary.csv")
    noise = summ[summ["scenario"].str.startswith("Gaussian")]
    drop = {}
    for name in CANDIDATES:
        g = noise[noise["model"] == name].set_index("severity")["ft_mean"]
        drop[name] = (g.loc[0.0] - g.loc[g.index.max()]) / g.loc[0.0]
    raw = full[[f"raw_{c}" for c in CRITERIA]].rename(columns=lambda c: c[4:])
    raw_noise = raw.copy()
    raw_noise["robustness"] = pd.Series(drop)
    w = pd.Series(BASE_WEIGHTS, index=CRITERIA)
    norm_mcar, norm_noise = normalize(raw), normalize(raw_noise)
    s_mcar, s_noise = (norm_mcar * w).sum(axis=1), (norm_noise * w).sum(axis=1)
    assert (s_mcar - full["score"]).abs().max() < 1e-12     # reproduces the frozen q5d_criteria scores
    df = pd.DataFrame({"Model": [SHORT[n] for n in CANDIDATES],
                       "Rel. drop 1σ noise": [f"{drop[n]:.1%}" for n in CANDIDATES],
                       "n_robu (noise)": norm_noise["robustness"].round(3).to_numpy(),
                       "Score (noise robustness)": s_noise.round(3).to_numpy(),
                       "Rank (noise)": s_noise.rank(ascending=False, method="min").astype(int).to_numpy(),
                       "Score (MCAR, frozen)": s_mcar.round(3).to_numpy(),
                       "Rank (MCAR, frozen)": s_mcar.rank(ascending=False, method="min").astype(int).to_numpy(),
                       "Note": POSTHOC_NOTE})
    df = df.sort_values("Score (noise robustness)", ascending=False).reset_index(drop=True)
    save_table(df.drop(columns="Note"), "q5d_posthoc_noise_robustness",
               f"Q5d sensitivity ({POSTHOC_NOTE}): base-weight scores with the relative validation Macro-F1 drop "
               "under 1σ Gaussian noise (OOF threshold, q5b_noise) as the robustness criterion; the other four "
               "criteria, the min-max normalization and the weights are those of q5d_criteria.",
               col_format="lrrrrrr")
    df.to_csv(TABLES_DIR / "q5d_posthoc_noise_robustness.csv", index=False, encoding="utf-8-sig")
    return df


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    print(training_level_counts().to_string(index=False))
    print(posthoc_noise_scores().to_string(index=False))
