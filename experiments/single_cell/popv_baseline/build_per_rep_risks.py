"""Compute per-rep POPv risks matching the conformal experiments' resampling.

For each rep r, the conformal experiments do:
    perm = np.random.default_rng(r).permutation(pool_size)
    test_idx = perm[n_cal:]
We replicate this and compute mean misclassification on test_idx.

Produces ``popv_per_rep_risks.csv`` with columns:
    experiment, condition, rep, n_test, risk

For the shift "source_to_target" condition, the test set is the FIXED target
pool, so risk is the same across reps (we still emit one row per rep).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


HLCA_SPLIT_DIR = Path("hcrc_single_cell_experiments/splits/hlca_pilot_10000/seed_0")
SHIFT_SOURCE_SPLIT_DIR = Path(
    "hcrc_single_cell_experiments/splits/hlca_pilot_10000_leave_one_study/Banovich_Kropski_2020/seed_0"
)
SHIFT_TARGET_SPLIT_DIR = Path(
    "hcrc_single_cell_experiments/metadata/hlca_pilot_10000_shift_Banovich_Kropski_2020_target_n25/seed_0"
)

RESULTS = Path("experiments/single_cell/popv_baseline/results")
HLCA_POOL_CSV = RESULTS / "hlca_pool_predictions.csv"
SHIFT_S2S_CSV = RESULTS / "shift_source_to_source.csv"
SHIFT_S2T_CSV = RESULTS / "shift_source_to_target.csv"

REPS = 100


def load_pool_predictions(pred_csv: Path, cal_ids: list[str], test_ids: list[str]) -> np.ndarray:
    """Return per-cell correctness aligned to (cal_ids + test_ids) order.

    Returns a 0/1 int array of length len(cal_ids) + len(test_ids), where 1
    means POPv predicted the correct label.
    """
    df = pd.read_csv(pred_csv).set_index("cell_id")
    ordered = cal_ids + test_ids
    missing = [c for c in ordered if c not in df.index]
    if missing:
        raise RuntimeError(f"{len(missing)} pool cell_ids missing from {pred_csv} (e.g. {missing[:3]})")
    return df.loc[ordered, "correct"].astype(int).to_numpy()


def per_rep_risks_resampled(correctness: np.ndarray, n_cal: int, reps: int) -> list[dict]:
    """Replicate SharedScoreProvider/SharedPoolProvider per-rep partitioning."""
    rows = []
    for rep in range(reps):
        rng = np.random.default_rng(rep)
        perm = rng.permutation(len(correctness))
        test_idx = perm[n_cal:]
        n_test = len(test_idx)
        risk = float((1 - correctness[test_idx]).mean())  # misclassification
        rows.append({"rep": rep, "n_test": int(n_test), "risk": risk})
    return rows


def fixed_test_risk(pred_csv: Path, test_ids: list[str], reps: int) -> list[dict]:
    """Risk against a fixed test set (no resampling), emitted once per rep."""
    df = pd.read_csv(pred_csv).set_index("cell_id")
    missing = [c for c in test_ids if c not in df.index]
    if missing:
        raise RuntimeError(f"{len(missing)} test cell_ids missing from {pred_csv}")
    correct = df.loc[test_ids, "correct"].astype(int).to_numpy()
    risk = float((1 - correct).mean())
    return [{"rep": rep, "n_test": int(len(test_ids)), "risk": risk} for rep in range(reps)]


def main() -> None:
    all_rows: list[dict] = []

    # ---- exp1 HLCA in-distribution: resample (cal=670, test=680) from 1350 pool
    cal_ids = (HLCA_SPLIT_DIR / "crc_cal_cells.txt").read_text().splitlines()
    test_ids = (HLCA_SPLIT_DIR / "test_cells.txt").read_text().splitlines()
    correctness = load_pool_predictions(HLCA_POOL_CSV, cal_ids, test_ids)
    rows = per_rep_risks_resampled(correctness, n_cal=670, reps=REPS)
    for r in rows:
        r["experiment"] = "hlca_pool"; r["condition"] = "in_distribution"
    all_rows.extend(rows)
    print(f"hlca_pool/in_distribution: mean risk = {np.mean([r['risk'] for r in rows]):.4f}")

    # ---- exp3 source→source: resample (n_cal=600, test=649) from 1249 pool
    if SHIFT_S2S_CSV.exists():
        s_cal = (SHIFT_SOURCE_SPLIT_DIR / "crc_cal_cells.txt").read_text().splitlines()
        s_test = (SHIFT_SOURCE_SPLIT_DIR / "test_cells.txt").read_text().splitlines()
        correctness = load_pool_predictions(SHIFT_S2S_CSV, s_cal, s_test)
        rows = per_rep_risks_resampled(correctness, n_cal=600, reps=REPS)
        for r in rows:
            r["experiment"] = "shift"; r["condition"] = "in_distribution_source_to_source"
        all_rows.extend(rows)
        print(f"shift/source_to_source: mean risk = {np.mean([r['risk'] for r in rows]):.4f}")

    # ---- exp3 source→target: FIXED target pool, risk is constant
    if SHIFT_S2T_CSV.exists():
        t_cal = (SHIFT_TARGET_SPLIT_DIR / "crc_cal_cell_ids.txt").read_text().splitlines()
        t_test = (SHIFT_TARGET_SPLIT_DIR / "test_cell_ids.txt").read_text().splitlines()
        target_pool = t_cal + t_test
        rows = fixed_test_risk(SHIFT_S2T_CSV, target_pool, reps=REPS)
        for r in rows:
            r["experiment"] = "shift"; r["condition"] = "shift_source_to_target"
        all_rows.extend(rows)
        print(f"shift/source_to_target: fixed risk = {rows[0]['risk']:.4f}")

    out = RESULTS / "popv_per_rep_risks.csv"
    pd.DataFrame(all_rows).to_csv(out, index=False)
    print(f"\nwrote {out} ({len(all_rows)} rows)")


if __name__ == "__main__":
    main()
