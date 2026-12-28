"""Prepare Tabula Sapiens Lung subset: stratified cap-per-class, raw counts.

Steps:
  1. Read TS Lung h5ad (X is log-normalized but raw counts are in adata.raw)
  2. Drop cell types with fewer than MIN_PER_CLASS cells (too small for cal/test)
  3. Cap each remaining class at MAX_PER_CLASS cells via uniform sampling
  4. Build a NEW AnnData with raw counts in .X (suitable for HVG selection)
  5. HVG (3000) via seurat_v3 + normalize_total + log1p
  6. Write raw_counts.h5ad + log1p_hvg.h5ad
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import anndata as ad
import numpy as np
import scanpy as sc


RAW = Path("hcrc_single_cell_experiments/data_raw/tabula_sapiens/tabula_sapiens_lung.h5ad")
OUT_DIR = Path("hcrc_single_cell_experiments/data_processed")
MIN_PER_CLASS = 30   # drop classes with fewer than this
MAX_PER_CLASS = 1000  # cap large classes
N_HVG = 3000
SEED = 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-per-class", type=int, default=MIN_PER_CLASS)
    parser.add_argument("--max-per-class", type=int, default=MAX_PER_CLASS)
    parser.add_argument("--n-hvg", type=int, default=N_HVG)
    parser.add_argument("--out-name", default="tabula_sapiens_lung_subset")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    print(f"loading {RAW} (in-memory, ~3GB)", flush=True)
    t0 = time.time()
    adata_full = ad.read_h5ad(RAW)
    print(f"  loaded in {(time.time()-t0)/60:.1f} min, shape {adata_full.shape}", flush=True)

    obs = adata_full.obs
    type_counts = obs["cell_type"].value_counts()
    keep_types = type_counts[type_counts >= args.min_per_class].index.tolist()
    drop_types = type_counts[type_counts < args.min_per_class].index.tolist()
    print(f"  keeping {len(keep_types)} types; dropping {len(drop_types)} small: {drop_types}",
          flush=True)

    rng = np.random.default_rng(args.seed)
    keep_positions = []
    type_to_positions = {ct: np.where(obs["cell_type"].to_numpy() == ct)[0] for ct in keep_types}
    for ct, positions in type_to_positions.items():
        if len(positions) > args.max_per_class:
            positions = rng.choice(positions, size=args.max_per_class, replace=False)
        keep_positions.extend(positions.tolist())
    keep_positions = np.array(sorted(keep_positions))
    print(f"  subset: {len(keep_positions)} cells across {len(keep_types)} types", flush=True)

    # Build new adata using RAW counts (.raw.X is the integer count matrix)
    print("extracting raw counts...", flush=True)
    raw_X = adata_full.raw.X[keep_positions, :]  # CSRDataset slice (sparse load)
    raw_var = adata_full.raw.var.copy()
    sub_obs = adata_full.obs.iloc[keep_positions].copy()
    sub_obs["cell_type_harmonized"] = sub_obs["cell_type"].astype(str)
    sub = ad.AnnData(X=raw_X, obs=sub_obs, var=raw_var)
    del adata_full  # free memory

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_out = OUT_DIR / f"{args.out_name}_raw_counts.h5ad"
    print(f"writing raw counts {raw_out}...", flush=True)
    sub.write_h5ad(raw_out, compression="gzip")
    print(f"  wrote ({raw_out.stat().st_size / 1e6:.1f} MB)", flush=True)

    print(f"selecting {args.n_hvg} HVGs (seurat_v3 on raw counts)...", flush=True)
    sc.pp.highly_variable_genes(sub, n_top_genes=args.n_hvg, flavor="seurat_v3", inplace=True)
    sub_hvg = sub[:, sub.var["highly_variable"]].copy()
    print(f"  reduced to {sub_hvg.shape}", flush=True)
    sc.pp.normalize_total(sub_hvg, target_sum=1e4)
    sc.pp.log1p(sub_hvg)

    hvg_out = OUT_DIR / f"{args.out_name}_log1p_hvg.h5ad"
    print(f"writing HVG log1p {hvg_out}...", flush=True)
    sub_hvg.write_h5ad(hvg_out, compression="gzip")
    print(f"  wrote ({hvg_out.stat().st_size / 1e6:.1f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
