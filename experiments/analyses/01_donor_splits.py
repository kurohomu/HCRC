"""Step 01 (Reviewer 2 major 5, Reviewer 1 point 1): what is the exchangeable unit?

The paper re-partitions the 32,345-cell pool at the cell level, so most donors appear in both the
calibration and the test half. Here the same pool is split so that no donor (or no study) is on
both sides, and calibration is run either per cell (as in the paper) or per donor:

  cell         paper protocol, cells shuffled (reference)
  donor        whole donors to one side; the paper's per-cell Leaf-CRC calibration
  study        whole studies to one side; the paper's per-cell Leaf-CRC calibration
  donor_crc    whole donors to one side; CRC with the donor as the calibration unit, using the
               donor's miss rate as the loss. Eq. 6 then bounds the expected miss rate of a new donor.

Run from the repository root:  PYTHONPATH=src:experiments/analyses python experiments/analyses/01_donor_splits.py
"""
import numpy as np
import pandas as pd

import config
from lib.data import cell_split, group_split, load_pool
from lib.hcrc import compress_all, crc_threshold, leaf_crc, loss_by_set_size, miss, sizes


def donor_level_mask(pool, cal, test, alpha):
    """CRC with donors as the exchangeable units (miss loss averaged within each donor)."""
    donors = pool.obs["donor_id"].to_numpy()[cal]
    names, inverse, counts = np.unique(donors, return_inverse=True, return_counts=True)
    weights = 1.0 / (len(names) * counts[inverse])          # every donor counts once
    L = loss_by_set_size(pool.scores[cal], pool.labels[cal], 1.0 - np.eye(len(pool.leaves)))
    t = crc_threshold(pool.scores[cal], L, weights, len(names), alpha)
    if t is None:
        return None, len(names)
    return pool.scores[test] >= t - 1e-12, len(names)


def main():
    pool = load_pool()
    donors = pool.obs["donor_id"].to_numpy()
    rows = []
    for arm in ["cell", "donor", "study", "donor_crc"]:
        for rep in range(config.REPS):
            if arm == "cell":
                cal, test = cell_split(len(pool.labels), rep)
            elif arm == "study":
                cal, test = group_split(pool.obs["study"].to_numpy(), rep)
            else:
                cal, test = group_split(donors, rep)
            shared = len(set(donors[cal]) & set(donors[test]))
            for alpha in config.ALPHAS:
                if arm == "donor_crc":
                    mask, n_units = donor_level_mask(pool, cal, test, alpha)
                    if mask is None:          # alpha below 1/(n_donors + 1): not certified
                        continue
                else:
                    mask, n_units = leaf_crc(pool.scores[cal], pool.labels[cal], pool.scores[test], alpha), len(cal)
                for method in ["leaf_crc", "hcrc_compress"]:
                    if method == "leaf_crc":
                        reports = [frozenset(pool.leaves[j] for j in np.flatnonzero(r)) for r in mask]
                    else:
                        reports = compress_all(pool.tree, pool.leaves, mask, config.W)
                    loss = miss(pool.tree, pool.leaves, pool.labels[test], reports)
                    nodes, covered = sizes(pool.tree, reports)
                    per_donor = pd.Series(loss).groupby(donors[test]).mean()
                    rows.append(dict(arm=arm, method=method, alpha=alpha, rep=rep, n_cal_units=n_units,
                                     shared_donors=shared, risk_cells=loss.mean(), risk_donors=per_donor.mean(),
                                     worst_donor_risk=per_donor.max(), nodes=nodes.mean(), leaves=covered.mean(),
                                     empty=float((nodes == 0).mean())))
            print(f"{arm} rep {rep} done", flush=True)

    df = pd.DataFrame(rows)
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.RESULTS / "01_donor_splits.csv", index=False)
    summary = df.groupby(["arm", "method", "alpha"]).agg(
        reps=("rep", "size"), risk_cells=("risk_cells", "mean"), sd_cells=("risk_cells", "std"),
        frac_reps_le_alpha=("risk_cells", lambda s: float((s <= df.loc[s.index, "alpha"]).mean())),
        risk_donors=("risk_donors", "mean"), nodes=("nodes", "mean"), leaves=("leaves", "mean"),
        shared_donors=("shared_donors", "mean"), n_cal_units=("n_cal_units", "mean")).reset_index()
    summary.to_csv(config.RESULTS / "01_donor_splits_summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
