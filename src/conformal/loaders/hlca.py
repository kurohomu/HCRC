"""HLCA (Human Lung Cell Atlas) dataset loader.

What this module owns (HLCA-specific):
  * Default `cell_type_harmonized` as the label column and `cell_id` as the
    sample-id column — these match the columns in the bundled pilot adata
    (`data_processed/hlca_pilot_10000_log1p_hvg.h5ad`).
  * Defensive label validation: any cell whose label is missing, "unknown",
    or absent from the ontology tree is dropped, and the counts go into
    metadata. This fails loud if the tree and the adata fall out of sync.
  * Per-cell `study`, `donor_id`, and `dataset` are stashed under
    `metadata["per_cell_meta"]` so downstream code can build study-blocked
    or donor-blocked splits without re-reading the AnnData file.

The dataset-shift experiments (Banovich/Kropski source/target) reuse this
loader unchanged — the shift comes from the precomputed `split_dir` files,
not from filtering cells here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from conformal.datasets import (
    RawRealDataset,
    SingleCellDatasetPaths,
    load_full_probabilities,
    load_single_cell_tree,
)


HLCA_DEFAULT_LABEL_COL = "cell_type_harmonized"
HLCA_DEFAULT_CELL_ID_COL = "cell_id"
HLCA_METADATA_COLUMNS = ("study", "donor_id", "dataset")
HLCA_MISSING_LABEL_TOKENS = frozenset({"", "unknown", "none", "nan", "na", "ambiguous"})


def load_hlca(
    paths: SingleCellDatasetPaths,
    label_col: str = HLCA_DEFAULT_LABEL_COL,
    cell_id_col: str = HLCA_DEFAULT_CELL_ID_COL,
    load_features: bool = True,
    score_path: Path | None = None,
) -> RawRealDataset:
    """Load HLCA AnnData with HLCA-specific validation and metadata exposure."""

    try:
        import anndata as ad
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("loading HLCA requires anndata") from exc
    from scipy import sparse

    tree, leaves, leaf_labels = load_single_cell_tree(paths.resolved_tree_path())
    label_to_leaf = {label: leaf for leaf, label in zip(leaves, leaf_labels)}

    adata = ad.read_h5ad(paths.resolved_adata_path(), backed="r")
    try:
        obs = adata.obs.copy()
        if cell_id_col not in obs.columns:
            obs[cell_id_col] = obs.index.astype(str)
        if label_col not in obs.columns:
            raise KeyError(f"HLCA loader: required label column {label_col!r} not in adata.obs")

        labels_raw = obs[label_col].astype(str).str.strip()
        missing = labels_raw.str.lower().isin(HLCA_MISSING_LABEL_TOKENS)
        out_of_tree = ~labels_raw.isin(label_to_leaf)
        keep = ~(missing | out_of_tree)

        if not keep.any():
            raise RuntimeError(
                f"HLCA loader: no cells survived label validation "
                f"(missing={int(missing.sum())}, out_of_tree={int(out_of_tree.sum())})"
            )

        kept = obs.loc[keep.values]
        sample_ids = kept[cell_id_col].astype(str).tolist()
        labels = labels_raw.loc[keep.values].tolist()
        per_cell_meta = {
            col: kept[col].astype(str).tolist()
            for col in HLCA_METADATA_COLUMNS
            if col in kept.columns
        }

        if load_features:
            row_idx = np.flatnonzero(keep.values)
            features = sparse.csr_matrix(adata.X[row_idx])
        else:
            features = None
    finally:
        adata.file.close()

    scores = (
        load_full_probabilities(score_path, len(labels), len(leaves))
        if score_path is not None
        else None
    )

    return RawRealDataset(
        name=paths.dataset_name,
        features=features,
        labels=labels,
        tree=tree,
        sample_ids=sample_ids,
        leaves=leaves,
        label_to_leaf=label_to_leaf,
        scores=scores,
        metadata={
            "dataset_family": "hlca",
            "dataset_loader": "conformal.loaders.hlca:load_hlca",
            "leaf_labels": leaf_labels,
            "n_cells_total": int(len(keep)),
            "n_cells_kept": int(keep.sum()),
            "n_cells_dropped_missing_label": int(missing.sum()),
            "n_cells_dropped_out_of_tree": int(out_of_tree.sum()),
            "per_cell_meta": per_cell_meta,
        },
    )
