"""Memory-safe HLCA full subsample: never holds the full sparse matrix in RAM.

Steps:
  1. Read obs from backed h5ad (small)
  2. Stratified-sample ~125K cells; sort positions
  3. Use h5py directly to read X row-by-row in sorted order, building a sparse
     CSR matrix of just the kept rows (125K × 56K → ~3-5 GB sparse)
  4. Compute HVGs on subset (scanpy seurat_v3 on raw counts)
  5. Keep only HVG columns (125K × 3000 → tiny)
  6. Normalize + log1p
  7. Write h5ad to disk

This avoids OOM under Slurm's ~40GB memory cap.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse


RAW = Path("hcrc_single_cell_experiments/data_raw/hlca/hlca_full.h5ad")
OUT_DIR = Path("hcrc_single_cell_experiments/data_processed")
MAX_PER_CLASS = 2500
N_HVG = 3000
SEED = 0


def load_sparse_rows(h5path: Path, row_positions: np.ndarray) -> sparse.csr_matrix:
    """Read X[row_positions, :] from a CSR-stored h5ad without loading all X.

    h5ad sparse format: X is a group with datasets `data`, `indices`, `indptr`.
    """
    row_positions = np.asarray(row_positions)
    assert (np.diff(row_positions) >= 0).all(), "row_positions must be sorted ascending"

    with h5py.File(h5path, "r") as f:
        x = f["X"]
        if not isinstance(x, h5py.Group):
            raise RuntimeError("X is not sparse (group). Dense X not supported here.")
        encoding = dict(x.attrs)
        print(f"  X encoding: {encoding}", flush=True)
        indptr = x["indptr"][:]
        n_cols = x.attrs.get("shape", [None, None])[1]
        if n_cols is None:
            # try reading shape from /var
            n_cols = f["var"].attrs.get("_index", None)
            # fallback: infer from indices max+1 (slow)
            n_cols = int(x["indices"][:].max()) + 1 if n_cols is None else n_cols

        print(f"  reading {len(row_positions)} rows of width {n_cols}...", flush=True)
        t0 = time.time()

        # Compute slice bounds for each row
        all_data = []
        all_indices = []
        new_indptr = [0]
        running_len = 0
        for ri, pos in enumerate(row_positions):
            lo, hi = int(indptr[pos]), int(indptr[pos + 1])
            if hi > lo:
                row_data = x["data"][lo:hi]
                row_idx = x["indices"][lo:hi]
                all_data.append(row_data)
                all_indices.append(row_idx)
                running_len += (hi - lo)
            new_indptr.append(running_len)
            if (ri + 1) % 10000 == 0:
                elapsed = time.time() - t0
                rate = (ri + 1) / elapsed
                eta = (len(row_positions) - ri - 1) / rate
                print(f"    row {ri + 1}/{len(row_positions)} "
                      f"({rate:.0f}/s, ETA {eta/60:.1f} min)", flush=True)

        print(f"  read complete in {(time.time()-t0)/60:.1f} min", flush=True)

    if all_data:
        data = np.concatenate(all_data)
        indices = np.concatenate(all_indices)
    else:
        data = np.array([], dtype=np.float32)
        indices = np.array([], dtype=np.int32)
    indptr_arr = np.array(new_indptr, dtype=np.int64)
    return sparse.csr_matrix(
        (data, indices, indptr_arr),
        shape=(len(row_positions), n_cols),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-per-class", type=int, default=MAX_PER_CLASS)
    parser.add_argument("--n-hvg", type=int, default=N_HVG)
    parser.add_argument("--out-name", default="hlca_full_125k_raw_counts.h5ad")
    parser.add_argument("--out-name-hvg", default="hlca_full_125k_log1p_hvg.h5ad")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    print(f"opening {RAW} (backed)", flush=True)
    adata_b = ad.read_h5ad(RAW, backed="r")
    obs = adata_b.obs.copy()
    var = adata_b.var.copy()
    print(f"  full shape: {adata_b.shape}", flush=True)

    valid_mask = obs["cell_type"].astype(str) != "unknown"
    print(f"  after dropping 'unknown': {int(valid_mask.sum())}", flush=True)

    rng = np.random.default_rng(args.seed)
    keep_positions = []
    valid_idx = np.where(valid_mask.to_numpy())[0]
    valid_types = obs.iloc[valid_idx]["cell_type"].to_numpy()
    for ct in np.unique(valid_types):
        type_positions = valid_idx[valid_types == ct]
        if len(type_positions) > args.max_per_class:
            type_positions = rng.choice(type_positions, size=args.max_per_class, replace=False)
        keep_positions.extend(type_positions.tolist())
    keep_positions = np.array(sorted(keep_positions))
    print(f"  subset: {len(keep_positions)} cells, "
          f"{obs.iloc[keep_positions]['cell_type'].nunique()} types", flush=True)
    adata_b.file.close()

    # Stream-read X for kept rows
    X_sub = load_sparse_rows(RAW, keep_positions)
    obs_sub = obs.iloc[keep_positions].copy()
    obs_sub["cell_type_harmonized"] = obs_sub["cell_type"].astype(str)
    print(f"  X_sub shape: {X_sub.shape}, nnz: {X_sub.nnz}, "
          f"density: {X_sub.nnz / (X_sub.shape[0] * X_sub.shape[1]):.4f}", flush=True)

    sub = ad.AnnData(X=X_sub, obs=obs_sub, var=var)

    # Save raw counts copy for downstream pipeline compatibility
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_out = OUT_DIR / args.out_name
    print(f"writing raw counts {raw_out}...", flush=True)
    sub.write_h5ad(raw_out, compression="gzip")
    print(f"  wrote ({raw_out.stat().st_size / 1e6:.1f} MB)", flush=True)

    # HVG + log1p
    print(f"selecting {args.n_hvg} HVGs (seurat_v3)...", flush=True)
    sc.pp.highly_variable_genes(sub, n_top_genes=args.n_hvg, flavor="seurat_v3", inplace=True)
    sub_hvg = sub[:, sub.var["highly_variable"]].copy()
    print(f"  reduced to {sub_hvg.shape}", flush=True)
    sc.pp.normalize_total(sub_hvg, target_sum=1e4)
    sc.pp.log1p(sub_hvg)

    hvg_out = OUT_DIR / args.out_name_hvg
    print(f"writing HVG log1p {hvg_out}...", flush=True)
    sub_hvg.write_h5ad(hvg_out, compression="gzip")
    print(f"  wrote ({hvg_out.stat().st_size / 1e6:.1f} MB)", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
