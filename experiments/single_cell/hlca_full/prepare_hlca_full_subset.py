"""Stratified subsample of HLCA full → ~125K cells covering all real cell types.

Outputs a single h5ad with:
  * `cell_type_harmonized` filled from `cell_type` (matches pilot pipeline)
  * 'unknown' cells removed
  * Each remaining cell type capped at MAX_PER_CLASS cells (uniform sampling
    within class, fixed seed)

The output preserves raw counts in .X so downstream HVG + log1p can be done
identically to the pilot.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np


RAW = Path("hcrc_single_cell_experiments/data_raw/hlca/hlca_full.h5ad")
OUT_DIR = Path("hcrc_single_cell_experiments/data_processed")
MAX_PER_CLASS = 2500
SEED = 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-per-class", type=int, default=MAX_PER_CLASS)
    parser.add_argument("--out-name", default="hlca_full_125k_raw_counts.h5ad")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    print(f"loading {RAW} into memory (full ~22GB, machine has 500+GB available)...")
    import time
    t0 = time.time()
    adata = ad.read_h5ad(RAW)
    print(f"  loaded in {(time.time()-t0)/60:.1f} min; shape {adata.shape}")

    # Drop 'unknown' cells (no biological label)
    valid_mask = adata.obs["cell_type"].astype(str) != "unknown"
    print(f"  after dropping 'unknown': {int(valid_mask.sum())} cells")

    rng = np.random.default_rng(args.seed)
    keep_idx_positions = []
    obs = adata.obs
    valid_obs = obs[valid_mask]
    for ct, group in valid_obs.groupby("cell_type"):
        idx = group.index.to_numpy()
        if len(idx) > args.max_per_class:
            idx = rng.choice(idx, size=args.max_per_class, replace=False)
        keep_idx_positions.extend(obs.index.get_indexer(idx))

    keep_positions = np.array(sorted(keep_idx_positions))
    print(f"  subset: {len(keep_positions)} cells across "
          f"{obs.iloc[keep_positions]['cell_type'].nunique()} types")

    print("subsetting (in memory, fast)...")
    sub = adata[keep_positions, :].copy()

    # Populate cell_type_harmonized for pipeline compatibility
    sub.obs["cell_type_harmonized"] = sub.obs["cell_type"].astype(str)

    # Diagnostics
    print(f"  cells per type (sample): "
          f"{sub.obs['cell_type'].value_counts().head(5).to_dict()}")
    print(f"  cells per type (tail): "
          f"{sub.obs['cell_type'].value_counts().tail(5).to_dict()}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / args.out_name
    print(f"writing {out_path}...")
    sub.write_h5ad(out_path, compression="gzip")
    size_mb = out_path.stat().st_size / 1e6
    print(f"  wrote {out_path} ({size_mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
