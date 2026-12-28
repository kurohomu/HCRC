"""Run POPv once on a (reference, query) split and dump per-cell predictions.

POPv has no alpha parameter — it produces one predicted label per cell plus a
consensus score (number of classifiers that agreed). We treat it as a fixed,
non-conformal baseline: set size = 1, risk = misclassification rate.

The script trains POPv on the reference adata, predicts on the query adata,
and writes a CSV with columns:
    cell_id, true_label, popv_prediction, consensus_score, correct

For shared-model resampling experiments, downstream code samples rows from
this CSV by cell_id instead of retraining POPv.
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd


# Lightweight method subset to keep runtime reasonable on CPU.
# scVI/scANVI require long training; skip them.
FAST_METHODS = ("svm", "rf", "celltypist", "knn_on_scanorama")


def load_split_ids(split_dir: Path, name: str) -> list[str]:
    return (split_dir / f"{name}_cells.txt").read_text().splitlines()


def slice_adata(adata, cell_ids: list[str]):
    """Return a copy of adata restricted to the given cell_ids, in order."""
    idx_by_id = {cid: i for i, cid in enumerate(adata.obs_names)}
    missing = [c for c in cell_ids if c not in idx_by_id]
    if missing:
        raise RuntimeError(f"{len(missing)} cell_ids not found in adata (e.g. {missing[:3]})")
    row_idx = [idx_by_id[c] for c in cell_ids]
    sub = adata[row_idx, :].to_memory().copy()
    return sub


def run_popv(ref_adata, query_adata, *, label_key: str, batch_key: str | None,
             models_dir: Path, methods: tuple[str, ...]):
    from popv.preprocessing import Process_Query
    from popv.annotation import annotate_data

    models_dir.mkdir(parents=True, exist_ok=True)

    processed = Process_Query(
        query_adata=query_adata,
        ref_adata=ref_adata,
        ref_labels_key=label_key,
        ref_batch_key=batch_key,
        query_batch_key=batch_key,
        cl_obo_folder=False,
        unknown_celltype_label="unknown",
        n_samples_per_label=100,
        prediction_mode="retrain",
        save_path_trained_models=str(models_dir),
        hvg=4000,
    )
    adata_proc = processed.adata if hasattr(processed, "adata") else processed
    annotate_data(adata_proc, methods=list(methods), save_path=None)
    return adata_proc


def extract_predictions(adata_proc, query_cell_ids: list[str],
                        true_labels: list[str]) -> pd.DataFrame:
    """Pull POPv columns and align to query order."""
    obs = adata_proc.obs
    # popv merges ref + query; query rows have `_dataset == 'query'` in some versions
    if "_dataset" in obs.columns:
        q_mask = obs["_dataset"].astype(str) == "query"
        obs_q = obs[q_mask]
    else:
        q_mask = obs.index.isin(query_cell_ids)
        obs_q = obs[q_mask]

    # POPv writes consensus prediction column; name varies across versions.
    pred_col = next((c for c in ("popv_prediction", "popv_majority_vote", "consensus_prediction") if c in obs_q.columns), None)
    if pred_col is None:
        raise RuntimeError(f"could not find POPv prediction column in obs: {list(obs_q.columns)}")

    score_col = next((c for c in ("popv_majority_vote_score", "popv_prediction_score", "consensus_percentage") if c in obs_q.columns), None)
    scores = obs_q[score_col].astype(float).tolist() if score_col else [np.nan] * len(obs_q)

    df = pd.DataFrame({
        "cell_id": obs_q.index.astype(str).tolist(),
        "popv_prediction": obs_q[pred_col].astype(str).tolist(),
        "consensus_score": scores,
    })
    df = df.set_index("cell_id").reindex(query_cell_ids).reset_index()
    df["true_label"] = true_labels
    df["correct"] = (df["popv_prediction"].astype(str) == df["true_label"].astype(str)).astype(int)
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-h5ad", type=Path, required=True,
                        help="adata with raw counts in .X")
    parser.add_argument("--ref-ids", type=Path, required=True,
                        help="text file of reference cell IDs (one per line)")
    parser.add_argument("--query-ids", type=Path, required=True,
                        help="text file of query cell IDs (one per line)")
    parser.add_argument("--label-key", default="cell_type_harmonized")
    parser.add_argument("--batch-key", default=None, help="e.g. donor_id; pass empty for None")
    parser.add_argument("--out", type=Path, required=True,
                        help="output CSV path")
    parser.add_argument("--models-dir", type=Path, default=Path("/tmp/popv_models"))
    parser.add_argument("--methods", nargs="+", default=list(FAST_METHODS))
    args = parser.parse_args()

    import anndata as ad

    print(f"loading {args.raw_h5ad}", flush=True)
    adata = ad.read_h5ad(args.raw_h5ad)
    print(f"  full adata: {adata.shape}", flush=True)

    ref_ids = args.ref_ids.read_text().splitlines()
    query_ids = args.query_ids.read_text().splitlines()
    print(f"  ref: {len(ref_ids)} cells, query: {len(query_ids)} cells", flush=True)

    ref_adata = slice_adata(adata, ref_ids)
    query_adata = slice_adata(adata, query_ids)
    true_labels = query_adata.obs[args.label_key].astype(str).tolist()

    print(f"running POPv with methods={args.methods}", flush=True)
    batch_key = args.batch_key if args.batch_key not in (None, "", "None") else None
    adata_proc = run_popv(
        ref_adata, query_adata,
        label_key=args.label_key,
        batch_key=batch_key,
        models_dir=args.models_dir,
        methods=tuple(args.methods),
    )

    print("extracting predictions", flush=True)
    df = extract_predictions(adata_proc, query_ids, true_labels)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(df)} rows; accuracy={df['correct'].mean():.4f})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
