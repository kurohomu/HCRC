"""Train LogReg + temperature scale on Tabula Sapiens Lung subset.

Mirrors the HLCA-full training script but uses RANDOM (per-cell) splits
because TS Lung has only 4 donors. Outputs splits, calibrated probs, and
ontology tree pointer in the same directory layout as the HLCA pipeline,
so the conformal experiment runners pick up the data via --name.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse, optimize
from sklearn.linear_model import LogisticRegression


HLCA_ROOT = Path("hcrc_single_cell_experiments")
DEFAULT_INPUT = HLCA_ROOT / "data_processed/tabula_sapiens_lung_subset_log1p_hvg.h5ad"
DEFAULT_NAME = "tabula_sapiens_lung"
SEED = 0


def random_split(adata, train_frac=0.60, tempcal_frac=0.10, crccal_frac=0.15, seed=0):
    """Random per-cell split into train/temp_cal/crc_cal/test."""
    rng = np.random.default_rng(seed)
    n = adata.shape[0]
    perm = rng.permutation(n)
    t1 = int(round(train_frac * n))
    t2 = int(round((train_frac + tempcal_frac) * n))
    t3 = int(round((train_frac + tempcal_frac + crccal_frac) * n))
    masks = {
        "train":    np.zeros(n, dtype=bool),
        "temp_cal": np.zeros(n, dtype=bool),
        "crc_cal":  np.zeros(n, dtype=bool),
        "test":     np.zeros(n, dtype=bool),
    }
    masks["train"][perm[:t1]] = True
    masks["temp_cal"][perm[t1:t2]] = True
    masks["crc_cal"][perm[t2:t3]] = True
    masks["test"][perm[t3:]] = True
    for b, m in masks.items():
        print(f"  split {b}: {int(m.sum())} cells ({int(m.sum())/n*100:.1f}%)", flush=True)
    return masks


def temperature_scale(logits, labels):
    from scipy.special import logsumexp
    def nll(T):
        T = float(T)
        z = logits / T
        return -np.mean(z[np.arange(len(labels)), labels] - logsumexp(z, axis=1))
    res = optimize.minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded")
    return float(res.x)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--name", default=DEFAULT_NAME)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    out_split_dir = HLCA_ROOT / f"splits/{args.name}/seed_0"
    out_score_dir = HLCA_ROOT / f"calibrated_probs/{args.name}/seed_0"
    out_meta_dir = HLCA_ROOT / f"metadata/{args.name}/seed_0"
    for d in (out_split_dir, out_score_dir, out_meta_dir):
        d.mkdir(parents=True, exist_ok=True)

    print(f"loading {args.input}", flush=True)
    adata = ad.read_h5ad(args.input)
    print(f"  shape: {adata.shape}", flush=True)

    print("random per-cell split...", flush=True)
    masks = random_split(adata, seed=args.seed)

    class_order = sorted(adata.obs["cell_type"].astype(str).unique())
    print(f"  {len(class_order)} classes", flush=True)
    cls_to_idx = {c: i for i, c in enumerate(class_order)}
    y = np.array([cls_to_idx[c] for c in adata.obs["cell_type"].astype(str)], dtype=int)

    X = adata.X
    if sparse.issparse(X):
        X = X.tocsr()

    n_train = int(masks["train"].sum())
    print(f"training LogReg(saga) on {n_train} cells × {X.shape[1]} HVGs...", flush=True)
    t0 = time.time()
    model = LogisticRegression(
        C=1.0, penalty="l2", solver="saga",
        multi_class="multinomial", max_iter=2000, tol=1e-3,
        class_weight="balanced", n_jobs=-1, random_state=args.seed, verbose=1,
    )
    model.fit(X[masks["train"]], y[masks["train"]])
    print(f"  trained in {(time.time()-t0)/60:.1f} min", flush=True)

    print("computing logits + temperature scaling...", flush=True)
    logits_temp = model.decision_function(X[masks["temp_cal"]])
    logits_crc = model.decision_function(X[masks["crc_cal"]])
    logits_test = model.decision_function(X[masks["test"]])
    T = temperature_scale(logits_temp, y[masks["temp_cal"]])
    print(f"  T = {T:.4f}", flush=True)

    def softmax(z):
        z = z / T
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    probs_crc = softmax(logits_crc).astype(np.float32)
    probs_test = softmax(logits_test).astype(np.float32)

    cell_ids = adata.obs_names.astype(str).to_numpy()
    for bucket in ("train", "temp_cal", "crc_cal", "test"):
        (out_split_dir / f"{bucket}_cells.txt").write_text(
            "\n".join(cell_ids[masks[bucket]])
        )
    print(f"  wrote splits to {out_split_dir}/", flush=True)

    np.save(out_score_dir / "probs_crc_cal.npy", probs_crc)
    np.save(out_score_dir / "probs_test.npy", probs_test)
    (out_score_dir / "class_order.txt").write_text("\n".join(class_order))
    print(f"  wrote probs to {out_score_dir}/", flush=True)

    qc = {
        "dataset_name": args.name,
        "n_cells": int(adata.shape[0]),
        "n_classes": len(class_order),
        "n_hvg": int(adata.shape[1]),
        "split_counts": {b: int(m.sum()) for b, m in masks.items()},
        "temperature": float(T),
        "test_top1_accuracy": float(np.mean(np.argmax(probs_test, axis=1) == y[masks["test"]])),
    }
    print(f"\nQC: {json.dumps(qc, indent=2)}")
    (out_meta_dir / "training_qc.json").write_text(json.dumps(qc, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
