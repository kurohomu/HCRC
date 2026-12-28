"""Step 01b (Reviewer 2 major 5): why the mean of per-donor miss rates exceeds the per-cell risk.

Under the paper's cell-level re-partitions, per-cell Leaf-CRC controls the miss rate of a random
cell, while the mean of per-donor miss rates gives every donor equal weight. We relate each donor's
miss rate to how many test cells it contributes, at alpha = 0.10 over the 50 re-partitions.
Donors are grouped into quarters by the rank of their test-cell count within each split.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config
from lib.data import cell_split, load_pool
from lib.hcrc import leaf_crc

ALPHA = 0.1


def main():
    pool = load_pool()
    donors = pool.obs["donor_id"].to_numpy()
    rows, rhos = [], []
    for rep in range(config.REPS):
        cal, test = cell_split(len(pool.labels), rep)
        mask = leaf_crc(pool.scores[cal], pool.labels[cal], pool.scores[test], ALPHA)
        missed = ~mask[np.arange(len(test)), pool.labels[test]]
        per_donor = pd.DataFrame(dict(donor=donors[test], miss=missed)).groupby("donor").miss.agg(["mean", "size"])
        per_donor["quarter"] = pd.qcut(per_donor["size"].rank(method="first"), 4, labels=["fewest", "2nd", "3rd", "most"])
        rows.append(per_donor.groupby("quarter", observed=True)["mean"].mean().rename(rep))
        rhos.append(spearmanr(per_donor["size"], per_donor["mean"]).correlation)
    table = pd.DataFrame(rows)
    out = pd.DataFrame({"mean_donor_miss_rate": table.mean(), "sd_over_splits": table.std()})
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    out.to_csv(config.RESULTS / "01b_donor_size_quarters.csv")
    print(out.to_string(float_format=lambda x: f"{x:.4f}"))
    print(f"Spearman correlation of test-cell count and donor miss rate: mean {np.mean(rhos):.3f} over {len(rhos)} splits "
          f"(range {np.min(rhos):.3f} to {np.max(rhos):.3f})")


if __name__ == "__main__":
    main()
