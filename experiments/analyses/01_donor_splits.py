"""Step 01 (Reviewer 2 major 5, Reviewer 1 point 1): what is the exchangeable unit?

The paper re-partitions the 32,345-cell pool at the cell level, so most donors appear in both the
calibration and the test half. Here the same pool is split so that no donor (or no study) is on
both sides, and calibration is run either per cell (as in the paper) or per donor:

  cell         paper protocol, cells shuffled (reference, 50 splits)
  donor        whole donors to one side (cell-balanced); per-cell Leaf-CRC calibration (50 splits)
  study        whole studies to one side (cell-balanced); per-cell Leaf-CRC calibration (50 splits)
  donor_crc    fixed N = floor(N_donors / 2) = 84 whole donors drawn at random for calibration and
               the remaining 85 for testing (200 splits); CRC with the donor as the calibration
               unit, using each donor's miss rate as the loss. Because N is fixed independently of
               donor sizes, Eq. 6 bounds the expected miss rate of a new exchangeable donor exactly.

Run from the repository root:  PYTHONPATH=src:experiments/analyses python experiments/analyses/01_donor_splits.py
"""
import os

import numpy as np
import pandas as pd

import config
from lib.data import cell_split, fixed_group_split, group_split, load_pool
from lib.hcrc import EPS, compress_all, crc_threshold, leaf_crc, loss_by_set_size, miss, sizes

DONOR_CRC_REPS = int(os.environ.get("REV1_DONOR_CRC_REPS", 200 if config.REPS >= 50 else config.REPS))


def donor_level_mask(pool, cal, test, alpha, *, verify_exact: bool = False):
    """CRC with donors as the exchangeable units (miss loss averaged within each donor)."""
    donors = pool.obs["donor_id"].to_numpy()[cal]
    names, inverse, counts = np.unique(donors, return_inverse=True, return_counts=True)
    n_donors = len(names)
    bound = ((n_donors + 1) * alpha - 1.0) / n_donors
    if bound < 0:
        return None, n_donors
    weights = 1.0 / (n_donors * counts[inverse])          # every donor counts once
    s_true = pool.scores[cal, pool.labels[cal]]
    # Exact binary-miss risk at threshold t is sum(weights[s_true < t - EPS]).
    # Evaluate on sorted distinct true-label scores (plus 0.0) from high to low.
    order = np.argsort(s_true)
    sc_sorted = s_true[order]
    w_sorted = weights[order]
    uniq_vals, first_idx = np.unique(sc_sorted, return_index=True)
    cum_w = np.concatenate([[0.0], np.cumsum(w_sorted)])
    risk_at_uniq = cum_w[first_idx]                       # sum of weights with s_true < val
    valid = np.flatnonzero(risk_at_uniq <= bound + 1e-15)
    t = float(uniq_vals[valid[-1]]) if len(valid) > 0 else 0.0
    if verify_exact:
        L = loss_by_set_size(pool.scores[cal], pool.labels[cal], 1.0 - np.eye(len(pool.leaves)))
        t_ref = crc_threshold(pool.scores[cal], L, weights, n_donors, alpha)
        assert t_ref is not None
        mask_ref = pool.scores[test] >= t_ref - EPS
        mask_fast = pool.scores[test] >= t - EPS
        # Allow boundary score differences only if no test score falls strictly between t and t_ref
        assert abs(t - t_ref) < 1e-9 or np.array_equal(mask_ref, mask_fast), (t, t_ref)
    return pool.scores[test] >= t - EPS, n_donors


def main():
    pool = load_pool()
    donors = pool.obs["donor_id"].to_numpy()
    n_cal_donors = len(np.unique(donors)) // 2            # 84 cal donors / 85 test donors
    rows = []
    for arm in ["cell", "donor", "study", "donor_crc"]:
        n_reps = DONOR_CRC_REPS if arm == "donor_crc" else config.REPS
        for rep in range(n_reps):
            if arm == "cell":
                cal, test = cell_split(len(pool.labels), rep)
            elif arm == "study":
                cal, test = group_split(pool.obs["study"].to_numpy(), rep)
            elif arm == "donor":
                cal, test = group_split(donors, rep)
            else:
                cal, test = fixed_group_split(donors, n_cal_donors, rep)
            shared = len(set(donors[cal]) & set(donors[test]))
            for alpha in config.ALPHAS:
                if arm == "donor_crc":
                    mask, n_units = donor_level_mask(pool, cal, test, alpha, verify_exact=(rep == 0))
                    if mask is None:          # alpha below 1/(n_donors + 1): not certified
                        continue
                else:
                    mask, n_units = leaf_crc(pool.scores[cal], pool.labels[cal], pool.scores[test], alpha), len(cal)
                y_test = pool.labels[test]
                d_test = donors[test]
                # Fast exact evaluation for leaf_crc (directly from boolean mask)
                leaf_loss = (~mask[np.arange(len(test)), y_test]).astype(float)
                leaf_sizes = mask.sum(axis=1).astype(float)
                leaf_per_donor = pd.Series(leaf_loss).groupby(d_test).mean()
                rows.append(dict(arm=arm, method="leaf_crc", alpha=alpha, rep=rep, n_cal_units=n_units,
                                 shared_donors=shared, risk_cells=leaf_loss.mean(), risk_donors=leaf_per_donor.mean(),
                                 worst_donor_risk=leaf_per_donor.max(), nodes=leaf_sizes.mean(),
                                 leaves=leaf_sizes.mean(), empty=float((leaf_sizes == 0).mean())))

                # Fast exact evaluation for hcrc_compress (memoised cover lookup)
                reports = compress_all(pool.tree, pool.leaves, mask, config.W)
                cover_cache = {}
                comp_loss = np.empty(len(test), dtype=float)
                comp_nodes = np.empty(len(test), dtype=float)
                comp_leaves = np.empty(len(test), dtype=float)
                for idx, (y_i, r) in enumerate(zip(y_test, reports)):
                    cv = cover_cache.get(r)
                    if cv is None:
                        cv = pool.tree.induced_leaf_cover(r)
                        cover_cache[r] = cv
                    comp_loss[idx] = 0.0 if pool.leaves[y_i] in cv else 1.0
                    comp_nodes[idx] = len(r)
                    comp_leaves[idx] = len(cv)
                comp_per_donor = pd.Series(comp_loss).groupby(d_test).mean()
                rows.append(dict(arm=arm, method="hcrc_compress", alpha=alpha, rep=rep, n_cal_units=n_units,
                                 shared_donors=shared, risk_cells=comp_loss.mean(), risk_donors=comp_per_donor.mean(),
                                 worst_donor_risk=comp_per_donor.max(), nodes=comp_nodes.mean(),
                                 leaves=comp_leaves.mean(), empty=float((comp_nodes == 0).mean())))
            if (rep + 1) % 25 == 0 or rep == 0 or rep + 1 == n_reps:
                print(f"{arm} rep {rep + 1}/{n_reps} done", flush=True)

    df = pd.DataFrame(rows)
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.RESULTS / "01_donor_splits.csv", index=False)
    summary = df.groupby(["arm", "method", "alpha"]).agg(
        reps=("rep", "size"), risk_cells=("risk_cells", "mean"), sd_cells=("risk_cells", "std"),
        frac_reps_le_alpha=("risk_cells", lambda s: float((s <= df.loc[s.index, "alpha"]).mean())),
        risk_donors=("risk_donors", "mean"), sd_donors=("risk_donors", "std"),
        nodes=("nodes", "mean"), leaves=("leaves", "mean"),
        shared_donors=("shared_donors", "mean"), n_cal_units=("n_cal_units", "mean")).reset_index()
    summary.to_csv(config.RESULTS / "01_donor_splits_summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
