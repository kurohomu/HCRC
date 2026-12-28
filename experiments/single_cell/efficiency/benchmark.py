"""Wall-clock benchmark of each conformal method on the HLCA + TS Lung pools.

For each method, measure:
  * fit_time_ms  — fitting calibration (threshold computation, DP, etc.)
  * predict_time_ms — generating prediction sets for all test cells
  * total_time_ms

Repeated 5× per method, reports mean ± std. Single CSV output + markdown
table for paper.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from conformal.datasets import load_single_cell_tree
from conformal.loaders.hlca import HLCA_DEFAULT_CELL_ID_COL, HLCA_DEFAULT_LABEL_COL
from conformal.methods import build_method
from conformal.nonconformity import NonconformityConfig
from conformal.types import DatasetBundle, SplitData


HLCA_ROOT = Path("hcrc_single_cell_experiments")
ALPHA = 0.1
N_REPS = 5
METHODS = ("topk", "leaf_crc", "class_conditional_crc", "hcrc_compress", "hcrc_cover")


@dataclass(frozen=True)
class Cfg:
    seed: int = 0
    w: float = 0.5
    topk_k: int = 5
    calibration_rule: str = "paper"
    nonconformity: NonconformityConfig = field(default_factory=NonconformityConfig)


def _load_pool(name: str):
    import anndata as ad
    score_dir = HLCA_ROOT / f"calibrated_probs/{name}/seed_0"
    split_dir = HLCA_ROOT / f"splits/{name}/seed_0"
    tree_path = HLCA_ROOT / f"ontology/{name}_tree.json"
    candidates = [
        HLCA_ROOT / f"data_processed/{name}_log1p_hvg.h5ad",
        HLCA_ROOT / f"data_processed/{name}_raw_counts.h5ad",
    ]
    adata_path = next(p for p in candidates if p.exists())

    cal_scores = np.load(score_dir / "probs_crc_cal.npy")
    test_scores = np.load(score_dir / "probs_test.npy")
    cal_ids = (split_dir / "crc_cal_cells.txt").read_text().splitlines()
    test_ids = (split_dir / "test_cells.txt").read_text().splitlines()

    pool_scores = np.vstack([cal_scores, test_scores]).astype(float)
    pool_ids = cal_ids + test_ids

    tree, leaves, leaf_labels = load_single_cell_tree(tree_path)
    label_to_leaf = {label: leaf for leaf, label in zip(leaves, leaf_labels)}
    leaf_to_idx = {leaf: i for i, leaf in enumerate(leaves)}

    adata = ad.read_h5ad(adata_path, backed="r")
    try:
        ids_in_obs = (adata.obs[HLCA_DEFAULT_CELL_ID_COL].astype(str)
                       if HLCA_DEFAULT_CELL_ID_COL in adata.obs.columns
                       else adata.obs_names.astype(str))
        idx_by_id = {cid: i for i, cid in enumerate(ids_in_obs.tolist())}
        labels_raw = adata.obs[HLCA_DEFAULT_LABEL_COL].astype(str).str.strip().tolist()
        row_idx = [idx_by_id[cid] for cid in pool_ids]
        pool_label_names = [labels_raw[i] for i in row_idx]
    finally:
        adata.file.close()

    label_indices = np.array(
        [leaf_to_idx[label_to_leaf[lbl]] for lbl in pool_label_names], dtype=int,
    )
    return pool_scores, label_indices, tree, leaves


def benchmark_method(method_name, dataset, cfg, n_reps):
    """Measure fit + predict time. Returns dict with mean/std times."""
    fit_times = []
    pred_times = []
    n_test = dataset.test.scores.shape[0]
    for _ in range(n_reps):
        method = build_method(method_name, cfg)
        t = time.perf_counter()
        method.fit(dataset.cal.scores, dataset.cal.labels, dataset, ALPHA)
        fit_times.append((time.perf_counter() - t) * 1000)
        t = time.perf_counter()
        method.predict(dataset.test.scores)
        pred_times.append((time.perf_counter() - t) * 1000)
    return {
        "fit_mean_ms": float(np.mean(fit_times)),
        "fit_std_ms":  float(np.std(fit_times, ddof=1)) if n_reps > 1 else 0.0,
        "pred_mean_ms": float(np.mean(pred_times)),
        "pred_std_ms":  float(np.std(pred_times, ddof=1)) if n_reps > 1 else 0.0,
        "total_mean_ms": float(np.mean(np.array(fit_times) + np.array(pred_times))),
        "n_test": int(n_test),
    }


def main() -> None:
    rows = []
    rng = np.random.default_rng(0)
    for dname in ["hlca_full_125k", "tabula_sapiens_lung"]:
        print(f"=== {dname} ===")
        scores, labels, tree, leaves = _load_pool(dname)
        # Use a single rep's cal/test split for benchmarking
        perm = rng.permutation(len(labels))
        n_cal = len(labels) // 2
        dataset = DatasetBundle(
            name=dname, tree=tree, leaves=list(leaves),
            cal=SplitData(scores=scores[perm[:n_cal]], labels=labels[perm[:n_cal]]),
            test=SplitData(scores=scores[perm[n_cal:]], labels=labels[perm[n_cal:]]),
        )
        cfg = Cfg()
        for m in METHODS:
            r = benchmark_method(m, dataset, cfg, N_REPS)
            r["method"] = m
            r["dataset"] = dname
            r["n_cal"] = n_cal
            rows.append(r)
            print(f"  {m:25s}  fit={r['fit_mean_ms']:7.1f}±{r['fit_std_ms']:5.1f}ms  "
                  f"pred={r['pred_mean_ms']:7.1f}±{r['pred_std_ms']:5.1f}ms  "
                  f"total={r['total_mean_ms']:7.1f}ms")

    out = Path("experiments/single_cell/efficiency/results")
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "wall_clock.csv", index=False)
    print(f"\nwrote {out / 'wall_clock.csv'}")

    # Print as markdown table
    print("\n## Markdown table (paper-ready)")
    print(df.pivot_table(index="method", columns="dataset",
                          values="total_mean_ms").round(1).to_markdown())


if __name__ == "__main__":
    main()
