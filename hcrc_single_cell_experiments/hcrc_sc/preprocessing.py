#!/usr/bin/env python3
"""Data preprocessing for HCRC single-cell experiments.

This module standardizes raw H5AD files to the fields required by plan.md,
filters cells and rare labels, and writes model-ready AnnData files:

  data_processed/{dataset}.h5ad
  data_processed/{dataset}_log1p_hvg.h5ad
  data_processed/{dataset}_raw_counts.h5ad

Mode A HVG selection is train-only when a split or train-cell file is provided.
Before Step 5 splits exist, run standardization/raw-count modes only, or pass
--allow-all-cells-hvg for a clearly marked pilot output.
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import yaml
from scipy import sparse

from .utils import package_root


EXPERIMENT_ROOT = package_root()

REQUIRED_OBS_FIELDS = [
    "cell_id",
    "donor_id",
    "study_id",
    "dataset_id",
    "assay",
    "tissue",
    "disease_status",
    "cell_type_original",
    "cell_type_harmonized",
    "cell_ontology_id",
    "split",
]

REQUIRED_VAR_FIELDS = ["gene_symbol", "ensembl_id"]

MISSING_TOKENS = {
    "",
    "na",
    "n/a",
    "nan",
    "none",
    "null",
    "unknown",
    "unavailable",
    "not_available",
    "not applicable",
    "not_applicable",
    "unannotated",
}

OBS_ALIASES = {
    "cell_id": ["cell", "barcode", "barcodes", "obs_names", "index"],
    "donor_id": [
        "donor_id",
        "donor",
        "subject",
        "subject_id",
        "sample",
        "sample_id",
        "individual",
        "individual_id",
    ],
    "study_id": [
        "study_id",
        "study",
        "dataset",
        "dataset_id",
        "batch",
        "orig.ident",
        "publication",
    ],
    "dataset_id": ["dataset_id", "dataset", "study_id", "study", "batch"],
    "assay": [
        "assay",
        "assay_ontology_term_id",
        "tech",
        "technology",
        "method",
        "suspension_type",
    ],
    "tissue": [
        "tissue",
        "tissue_general",
        "organ",
        "organ_tissue",
        "tissue_ontology_term_id",
    ],
    "disease_status": [
        "disease_status",
        "disease",
        "condition",
        "health_status",
        "disease_ontology_term_id",
    ],
    "cell_type_original": [
        "cell_type_original",
        "original_cell_type",
        "original_annotation",
        "free_annotation",
        "celltype_original",
        "author_cell_type",
        "cell_type",
        "celltype",
        "ann_finest_level",
        "ann_level_5",
        "ann_level_4",
        "manual_ann",
    ],
    "cell_type_harmonized": [
        "cell_type_harmonized",
        "cell_type",
        "celltype",
        "cell_type_tissue",
        "cell_type_celltypist",
        "ann_finest_level",
        "ann_level_5",
        "ann_level_4",
        "manual_ann",
        "consensus_cell_type",
    ],
    "cell_ontology_id": [
        "cell_ontology_id",
        "cell_type_ontology_term_id",
        "cell_type_ontology_id",
        "cell_ontology_term_id",
        "cl_id",
    ],
    "split": ["split", "partition", "set"],
}

VAR_ALIASES = {
    "gene_symbol": ["gene_symbol", "gene_symbols", "feature_name", "gene_name", "name", "symbol"],
    "ensembl_id": ["ensembl_id", "ensembl", "gene_id", "feature_id", "gene_ids"],
}

DOUBLET_COLUMNS = [
    "doublet",
    "is_doublet",
    "predicted_doublet",
    "doublet_call",
    "scrublet_call",
    "demuxlet_call",
    "doublet_status",
    "multiplet",
    "is_multiplet",
]


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} did not parse to a YAML mapping")
    return data


def resolve_path(path_value: str | None) -> Path | None:
    if not path_value:
        return None
    path = Path(path_value)
    if path.is_absolute():
        return path
    return EXPERIMENT_ROOT / path


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not_installed"


def software_versions() -> dict[str, str]:
    return {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "anndata": package_version("anndata"),
        "numpy": package_version("numpy"),
        "pandas": package_version("pandas"),
        "pyyaml": package_version("PyYAML"),
        "scipy": package_version("scipy"),
    }


def max_rss_gb() -> float:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return value / (1024**3)
    return value / (1024**2)


def load_config_and_registry(config_path: Path) -> tuple[dict[str, Any], dict[str, Any], Path]:
    config = load_yaml(config_path)
    if "sources" in config:
        return config, config, config_path

    registry_value = config.get("data_source_registry")
    if not registry_value:
        raise ValueError(
            f"{config_path} is not a source registry and does not define data_source_registry"
        )
    registry_path = Path(registry_value)
    if not registry_path.is_absolute():
        registry_path = EXPERIMENT_ROOT / registry_path
    return config, load_yaml(registry_path), registry_path


def resolve_source(
    config_path: Path | None,
    source_key: str | None,
) -> tuple[str | None, dict[str, Any] | None]:
    if config_path is None:
        return source_key, None
    config, registry, _ = load_config_and_registry(config_path)
    key = source_key or config.get("primary_source")
    if key is None and config.get("selected_sources"):
        key = config["selected_sources"][0]
    if key is None:
        return None, None
    source = registry.get("sources", {}).get(key)
    if source is None:
        raise KeyError(f"Unknown source key: {key}")
    return key, source


def infer_input_path(args: argparse.Namespace, source: dict[str, Any] | None) -> Path:
    if args.input:
        return Path(args.input).resolve()
    if source is None:
        raise ValueError("--input is required when no data-source config is provided")
    access = source.get("access", {}) or {}
    path = access.get("local_path")
    if not path:
        raise ValueError(
            "The selected source does not resolve to one H5AD file. Pass --input explicitly."
        )
    resolved = resolve_path(path)
    if resolved is None:
        raise ValueError(f"Could not resolve local_path for source: {source}")
    return resolved


def infer_dataset_name(args: argparse.Namespace, source_key: str | None, source: dict[str, Any] | None) -> str:
    if args.dataset_name:
        return args.dataset_name
    if source and source.get("dataset_name"):
        return str(source["dataset_name"])
    if source_key:
        return source_key
    return Path(args.input).stem


def as_clean_string(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna("").astype(str).str.strip()


def missing_mask(series: pd.Series) -> pd.Series:
    values = as_clean_string(series).str.lower()
    return values.isin(MISSING_TOKENS)


def find_column(frame: pd.DataFrame, candidates: list[str]) -> str | None:
    exact = {str(col): str(col) for col in frame.columns}
    lower = {str(col).lower(): str(col) for col in frame.columns}
    for candidate in candidates:
        if candidate in {"index", "obs_names", "var_names"}:
            continue
        if candidate in exact:
            return exact[candidate]
        lowered = candidate.lower()
        if lowered in lower:
            return lower[lowered]
    return None


def populate_required_obs(adata: ad.AnnData, dataset_name: str) -> dict[str, str]:
    source_columns: dict[str, str] = {}
    for field in REQUIRED_OBS_FIELDS:
        column = find_column(adata.obs, [field] + OBS_ALIASES.get(field, []))
        if column is not None:
            adata.obs[field] = as_clean_string(adata.obs[column])
            source_columns[field] = column
            continue

        if field == "cell_id":
            adata.obs[field] = adata.obs_names.astype(str)
            source_columns[field] = "obs_names"
        elif field == "dataset_id":
            adata.obs[field] = dataset_name
            source_columns[field] = "constant:dataset_name"
        elif field == "split":
            adata.obs[field] = "unassigned"
            source_columns[field] = "constant:unassigned"
        else:
            adata.obs[field] = ""
            source_columns[field] = "missing"

    if missing_mask(adata.obs["cell_type_harmonized"]).all() and not missing_mask(
        adata.obs["cell_type_original"]
    ).all():
        adata.obs["cell_type_harmonized"] = adata.obs["cell_type_original"]
        source_columns["cell_type_harmonized"] = "cell_type_original"

    if missing_mask(adata.obs["cell_type_original"]).all() and not missing_mask(
        adata.obs["cell_type_harmonized"]
    ).all():
        adata.obs["cell_type_original"] = adata.obs["cell_type_harmonized"]
        source_columns["cell_type_original"] = "cell_type_harmonized"

    return source_columns


def looks_like_ensembl(values: pd.Index | pd.Series) -> bool:
    sample = pd.Series(values[: min(len(values), 1000)]).astype(str)
    return bool(sample.str.startswith(("ENSG", "ENSMUSG")).mean() > 0.5)


def populate_required_var(adata: ad.AnnData) -> dict[str, str]:
    source_columns: dict[str, str] = {}
    for field in REQUIRED_VAR_FIELDS:
        column = find_column(adata.var, [field] + VAR_ALIASES.get(field, []))
        if column is not None:
            adata.var[field] = as_clean_string(adata.var[column])
            source_columns[field] = column
            continue

        if field == "gene_symbol":
            adata.var[field] = adata.var_names.astype(str)
            source_columns[field] = "var_names"
        elif field == "ensembl_id" and looks_like_ensembl(adata.var_names):
            adata.var[field] = adata.var_names.astype(str)
            source_columns[field] = "var_names"
        else:
            adata.var[field] = ""
            source_columns[field] = "missing"
    return source_columns


def standardize_fields(adata: ad.AnnData, dataset_name: str) -> dict[str, Any]:
    adata.obs_names_make_unique()
    adata.var_names_make_unique()
    obs_sources = populate_required_obs(adata, dataset_name)
    var_sources = populate_required_var(adata)
    return {"obs_sources": obs_sources, "var_sources": var_sources}


def boolish_doublet_mask(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    if pd.api.types.is_numeric_dtype(series):
        clean = pd.to_numeric(series, errors="coerce").fillna(0)
        return clean == 1
    values = as_clean_string(series).str.lower()
    is_doublet = values.str.contains("doublet", regex=False) | values.str.contains(
        "multiplet", regex=False
    )
    is_singlet = values.str.contains("singlet", regex=False)
    yes_tokens = {"true", "t", "yes", "y", "1"}
    return (is_doublet | values.isin(yes_tokens)) & ~is_singlet


def detect_doublets(adata: ad.AnnData, explicit_columns: list[str] | None = None) -> tuple[pd.Series, list[str]]:
    candidate_names = explicit_columns or DOUBLET_COLUMNS
    mask = pd.Series(False, index=adata.obs.index)
    used: list[str] = []
    for name in candidate_names:
        column = find_column(adata.obs, [name])
        if column is None:
            continue
        used.append(column)
        mask = mask | boolish_doublet_mask(adata.obs[column])
    return mask, used


def cell_type_ontology_mode(frame: pd.DataFrame) -> str:
    if "cell_ontology_id" not in frame:
        return ""
    values = as_clean_string(frame["cell_ontology_id"])
    values = values[~values.str.lower().isin(MISSING_TOKENS)]
    if values.empty:
        return ""
    return str(values.mode(dropna=True).iloc[0])


def write_excluded_table(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["cell_type", "cell_ontology_id", "n_total", "reason_for_exclusion"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def filter_cells(
    adata: ad.AnnData,
    dataset_name: str,
    min_cells_per_label: int,
    allow_missing_sample_metadata: bool,
    remove_doublets: bool,
    doublet_columns: list[str] | None,
    enforce_split_min_counts: bool,
    min_split_cells_per_label: int,
) -> tuple[ad.AnnData, dict[str, Any], list[dict[str, Any]]]:
    qc: dict[str, Any] = {"n_cells_initial": int(adata.n_obs), "n_genes_initial": int(adata.n_vars)}
    keep = pd.Series(True, index=adata.obs.index)

    missing_label = missing_mask(adata.obs["cell_type_harmonized"])
    qc["removed_missing_cell_type"] = int(missing_label.sum())
    keep = keep & ~missing_label

    if allow_missing_sample_metadata:
        qc["removed_missing_donor_or_study"] = 0
    else:
        missing_sample = missing_mask(adata.obs["donor_id"]) | missing_mask(adata.obs["study_id"])
        qc["removed_missing_donor_or_study"] = int((keep & missing_sample).sum())
        keep = keep & ~missing_sample

    if remove_doublets:
        doublet_mask, used_doublet_columns = detect_doublets(adata, doublet_columns)
        qc["doublet_columns_used"] = used_doublet_columns
        qc["removed_doublets"] = int((keep & doublet_mask).sum())
        keep = keep & ~doublet_mask
    else:
        qc["doublet_columns_used"] = []
        qc["removed_doublets"] = 0

    filtered = adata[keep.to_numpy(), :].copy()

    excluded_rows: list[dict[str, Any]] = []
    allowed_labels: set[str] = set()
    label_counts = filtered.obs.groupby("cell_type_harmonized", observed=True).size()
    for label, count in label_counts.items():
        reasons: list[str] = []
        if int(count) < min_cells_per_label:
            reasons.append(f"fewer_than_{min_cells_per_label}_cells_total")

        if enforce_split_min_counts:
            by_split = filtered.obs.loc[
                filtered.obs["cell_type_harmonized"] == label, "split"
            ].value_counts()
            for split_name in ("crc_cal", "test"):
                if split_name in set(filtered.obs["split"]) and int(by_split.get(split_name, 0)) < min_split_cells_per_label:
                    reasons.append(f"fewer_than_{min_split_cells_per_label}_{split_name}_cells")

        if reasons:
            frame = filtered.obs[filtered.obs["cell_type_harmonized"] == label]
            excluded_rows.append(
                {
                    "cell_type": label,
                    "cell_ontology_id": cell_type_ontology_mode(frame),
                    "n_total": int(count),
                    "reason_for_exclusion": ";".join(reasons),
                }
            )
        else:
            allowed_labels.add(str(label))

    label_keep = filtered.obs["cell_type_harmonized"].isin(allowed_labels)
    qc["excluded_cell_types"] = len(excluded_rows)
    qc["removed_low_count_label_cells"] = int((~label_keep).sum())
    filtered = filtered[label_keep.to_numpy(), :].copy()
    qc["n_cells_final"] = int(filtered.n_obs)
    qc["n_genes_final"] = int(filtered.n_vars)
    qc["n_cell_types_final"] = int(filtered.obs["cell_type_harmonized"].nunique())
    qc["dataset_name"] = dataset_name
    return filtered, qc, excluded_rows


def matrix_copy_as_float(X: Any) -> Any:
    if sparse.issparse(X):
        return X.copy().tocsr().astype(np.float32)
    return np.asarray(X, dtype=np.float32).copy()


def source_counts_adata(
    adata: ad.AnnData,
    counts_layer: str | None,
    prefer_raw: bool,
    dataset_name: str,
) -> ad.AnnData:
    if counts_layer:
        if counts_layer not in adata.layers:
            raise KeyError(f"counts layer not found: {counts_layer}")
        out = ad.AnnData(
            X=adata.layers[counts_layer].copy(),
            obs=adata.obs.copy(),
            var=adata.var.copy(),
            uns=adata.uns.copy(),
        )
    elif prefer_raw and adata.raw is not None:
        out = adata.raw.to_adata()
        out.obs = adata.obs.copy()
    else:
        out = adata.copy()
    standardize_fields(out, dataset_name)
    return out


def normalize_total_log1p(X: Any, target_sum: float) -> Any:
    X = matrix_copy_as_float(X)
    if sparse.issparse(X):
        totals = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)
        scales = np.divide(target_sum, totals, out=np.zeros_like(totals), where=totals > 0)
        X = X.multiply(scales[:, None]).tocsr()
        X.data = np.log1p(X.data)
        return X

    totals = X.sum(axis=1).astype(np.float64)
    scales = np.divide(target_sum, totals, out=np.zeros_like(totals), where=totals > 0)
    X *= scales[:, None].astype(X.dtype, copy=False)
    np.log1p(X, out=X)
    return X


def matrix_mean_var(X: Any) -> tuple[np.ndarray, np.ndarray]:
    if sparse.issparse(X):
        mean = np.asarray(X.mean(axis=0)).ravel()
        mean_sq = np.asarray(X.power(2).mean(axis=0)).ravel()
    else:
        mean = np.asarray(X.mean(axis=0)).ravel()
        mean_sq = np.asarray(np.square(X).mean(axis=0)).ravel()
    var = np.maximum(mean_sq - np.square(mean), 0.0)
    return mean, var


def train_mask_from_inputs(adata: ad.AnnData, train_cells_file: str | None) -> tuple[np.ndarray | None, str]:
    if train_cells_file:
        path = Path(train_cells_file)
        cells = {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}
        mask = adata.obs["cell_id"].isin(cells).to_numpy() | pd.Index(adata.obs_names).isin(cells)
        return np.asarray(mask, dtype=bool), f"train_cells_file:{path}"

    split_values = as_clean_string(adata.obs["split"]).str.lower()
    if (split_values == "train").any():
        return (split_values == "train").to_numpy(), "obs.split == train"
    return None, "missing"


def select_hvg_indices(
    log_adata: ad.AnnData,
    n_hvg: int,
    train_mask: np.ndarray,
) -> tuple[np.ndarray, pd.DataFrame]:
    if train_mask.sum() == 0:
        raise ValueError("No train cells available for HVG selection")
    X_train = log_adata.X[train_mask, :]
    mean, var = matrix_mean_var(X_train)
    score = var / (mean + 1e-8)
    score[~np.isfinite(score)] = -np.inf
    n_select = min(int(n_hvg), log_adata.n_vars)
    ranked = np.argsort(-score, kind="mergesort")[:n_select]
    selected = np.sort(ranked)
    ranks = np.empty(log_adata.n_vars, dtype=np.int64)
    ranks[np.argsort(-score, kind="mergesort")] = np.arange(1, log_adata.n_vars + 1)
    table = pd.DataFrame(
        {
            "gene_id": log_adata.var_names.astype(str),
            "gene_symbol": log_adata.var["gene_symbol"].astype(str).to_numpy(),
            "ensembl_id": log_adata.var["ensembl_id"].astype(str).to_numpy(),
            "hvg_mean": mean,
            "hvg_variance": var,
            "hvg_score": score,
            "hvg_rank": ranks,
            "selected": False,
        }
    )
    table.loc[ranked, "selected"] = True
    return selected, table


def write_mode_a(
    adata: ad.AnnData,
    dataset_name: str,
    output_dir: Path,
    metadata_dir: Path,
    n_hvg: int,
    target_sum: float,
    counts_layer: str | None,
    prefer_raw: bool,
    train_cells_file: str | None,
    allow_all_cells_hvg: bool,
) -> tuple[Path, dict[str, Any]]:
    counts = source_counts_adata(adata, counts_layer, prefer_raw, dataset_name)
    X = normalize_total_log1p(counts.X, target_sum=target_sum)
    log_adata = ad.AnnData(X=X, obs=counts.obs.copy(), var=counts.var.copy(), uns=counts.uns.copy())
    log_adata.uns["hcrc_preprocessing"] = {
        "mode": "log1p_hvg",
        "normalization_target_sum": target_sum,
        "counts_layer": counts_layer or "",
        "prefer_raw": bool(prefer_raw),
    }

    train_mask, train_source = train_mask_from_inputs(log_adata, train_cells_file)
    if train_mask is None:
        if not allow_all_cells_hvg:
            raise ValueError(
                "Mode A requires train cells for HVG selection. Provide --train-cells-file, "
                "run after Step 5 splits add obs.split == train, or pass --allow-all-cells-hvg "
                "only for pilot outputs."
            )
        train_mask = np.ones(log_adata.n_obs, dtype=bool)
        train_source = "all_cells_pilot"

    selected, hvg_table = select_hvg_indices(log_adata, n_hvg=n_hvg, train_mask=train_mask)
    log_adata.var["highly_variable"] = False
    log_adata.var.iloc[selected, log_adata.var.columns.get_loc("highly_variable")] = True
    log_adata.var["hvg_selected_from"] = train_source

    metadata_dir.mkdir(parents=True, exist_ok=True)
    hvg_table_path = metadata_dir / f"{dataset_name}_hvg_genes.csv"
    hvg_table.to_csv(hvg_table_path, index=False)

    hvg_adata = log_adata[:, selected].copy()
    hvg_adata.uns["hcrc_preprocessing"]["n_hvg_requested"] = int(n_hvg)
    hvg_adata.uns["hcrc_preprocessing"]["n_hvg_selected"] = int(hvg_adata.n_vars)
    hvg_adata.uns["hcrc_preprocessing"]["hvg_train_source"] = train_source

    output_path = output_dir / f"{dataset_name}_log1p_hvg.h5ad"
    output_dir.mkdir(parents=True, exist_ok=True)
    hvg_adata.write_h5ad(output_path, compression="gzip")
    return output_path, {
        "mode_a_output": str(output_path),
        "hvg_table": str(hvg_table_path),
        "hvg_train_source": train_source,
        "n_hvg_selected": int(hvg_adata.n_vars),
    }


def write_mode_b(
    adata: ad.AnnData,
    dataset_name: str,
    output_dir: Path,
    counts_layer: str | None,
    prefer_raw: bool,
) -> tuple[Path, dict[str, Any]]:
    counts = source_counts_adata(adata, counts_layer, prefer_raw, dataset_name)
    counts.uns["hcrc_preprocessing"] = {
        "mode": "raw_counts",
        "counts_layer": counts_layer or "",
        "prefer_raw": bool(prefer_raw),
        "batch_covariates": ["donor_id", "study_id", "assay", "disease_status"],
    }
    output_path = output_dir / f"{dataset_name}_raw_counts.h5ad"
    output_dir.mkdir(parents=True, exist_ok=True)
    counts.write_h5ad(output_path, compression="gzip")
    return output_path, {"mode_b_output": str(output_path)}


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standardize and preprocess single-cell H5AD files.")
    parser.add_argument(
        "--config",
        default=None,
        help="Data-source config YAML relative to hcrc_single_cell_experiments/ or absolute path.",
    )
    parser.add_argument("--source-key", default=None, help="Source key from configs/data_sources.yaml.")
    parser.add_argument("--input", default=None, help="Raw input H5AD. Overrides config source path.")
    parser.add_argument("--dataset-name", default=None, help="Output dataset name.")
    parser.add_argument(
        "--mode",
        choices=["standardize", "mode-a", "mode-b", "all"],
        default="all",
        help="Outputs to write.",
    )
    parser.add_argument("--output-dir", default="data_processed")
    parser.add_argument("--metadata-dir", default="metadata")
    parser.add_argument("--tables-dir", default="tables")
    parser.add_argument("--logs-dir", default="logs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dataset-version", default="unknown")
    parser.add_argument("--ontology-version", default="not_applicable")
    parser.add_argument("--min-cells-per-label", type=int, default=100)
    parser.add_argument("--min-split-cells-per-label", type=int, default=30)
    parser.add_argument("--enforce-split-min-counts", action="store_true")
    parser.add_argument("--allow-missing-sample-metadata", action="store_true")
    parser.add_argument("--remove-doublets", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--doublet-column",
        action="append",
        dest="doublet_columns",
        help="Doublet annotation column. May be repeated. Defaults to common names.",
    )
    parser.add_argument("--counts-layer", default=None, help="Layer to use as raw counts.")
    parser.add_argument("--prefer-raw", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--n-hvg", type=int, default=3000)
    parser.add_argument("--target-sum", type=float, default=10000.0)
    parser.add_argument("--train-cells-file", default=None)
    parser.add_argument(
        "--allow-all-cells-hvg",
        action="store_true",
        help="Use all filtered cells for HVG selection when no train split exists. Pilot only.",
    )
    return parser.parse_args()


def main() -> int:
    started_at = time.time()
    args = parse_args()
    np.random.seed(args.seed)

    config_path = resolve_path(args.config) if args.config else None
    source_key, source = resolve_source(config_path, args.source_key)
    input_path = infer_input_path(args, source)
    dataset_name = infer_dataset_name(args, source_key, source)

    output_dir = resolve_path(args.output_dir)
    metadata_dir = resolve_path(args.metadata_dir)
    tables_dir = resolve_path(args.tables_dir)
    logs_dir = resolve_path(args.logs_dir)
    if output_dir is None or metadata_dir is None or tables_dir is None or logs_dir is None:
        raise ValueError("Could not resolve output directories")

    if not input_path.exists():
        raise FileNotFoundError(f"Input H5AD not found: {input_path}")

    adata = ad.read_h5ad(input_path)
    field_sources = standardize_fields(adata, dataset_name)
    filtered, qc, excluded_rows = filter_cells(
        adata,
        dataset_name=dataset_name,
        min_cells_per_label=args.min_cells_per_label,
        allow_missing_sample_metadata=args.allow_missing_sample_metadata,
        remove_doublets=args.remove_doublets,
        doublet_columns=args.doublet_columns,
        enforce_split_min_counts=args.enforce_split_min_counts,
        min_split_cells_per_label=args.min_split_cells_per_label,
    )
    field_sources_after = standardize_fields(filtered, dataset_name)

    outputs: dict[str, Any] = {}
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode in {"standardize", "all"}:
        canonical_path = output_dir / f"{dataset_name}.h5ad"
        filtered.uns["hcrc_preprocessing"] = {
            "mode": "standardized_filtered",
            "seed": args.seed,
            "dataset_version": args.dataset_version,
            "ontology_version": args.ontology_version,
        }
        filtered.write_h5ad(canonical_path, compression="gzip")
        outputs["standardized_output"] = str(canonical_path)

    excluded_table_path = tables_dir / f"excluded_cell_types_{dataset_name}.csv"
    write_excluded_table(excluded_rows, excluded_table_path)
    outputs["excluded_cell_types_table"] = str(excluded_table_path)

    if args.mode in {"mode-a", "all"}:
        mode_a_path, mode_a_meta = write_mode_a(
            filtered,
            dataset_name=dataset_name,
            output_dir=output_dir,
            metadata_dir=metadata_dir,
            n_hvg=args.n_hvg,
            target_sum=args.target_sum,
            counts_layer=args.counts_layer,
            prefer_raw=args.prefer_raw,
            train_cells_file=args.train_cells_file,
            allow_all_cells_hvg=args.allow_all_cells_hvg,
        )
        outputs.update(mode_a_meta)
        outputs["mode_a_output"] = str(mode_a_path)

    if args.mode in {"mode-b", "all"}:
        mode_b_path, mode_b_meta = write_mode_b(
            filtered,
            dataset_name=dataset_name,
            output_dir=output_dir,
            counts_layer=args.counts_layer,
            prefer_raw=args.prefer_raw,
        )
        outputs.update(mode_b_meta)
        outputs["mode_b_output"] = str(mode_b_path)

    qc_path = logs_dir / f"preprocessing_qc_{dataset_name}.json"
    log_path = logs_dir / f"preprocess_{dataset_name}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    payload = {
        "args": vars(args),
        "dataset_name": dataset_name,
        "source_key": source_key,
        "input_path": str(input_path),
        "outputs": outputs,
        "random_seed": args.seed,
        "dataset_version": args.dataset_version,
        "ontology_version": args.ontology_version,
        "field_sources_initial": field_sources,
        "field_sources_final": field_sources_after,
        "qc": qc,
        "software": software_versions(),
        "runtime_seconds": time.time() - started_at,
        "peak_memory_gb": max_rss_gb(),
    }
    write_json(qc_path, payload)
    write_json(log_path, payload)

    print(f"Preprocessed dataset: {dataset_name}")
    print(f"Input:  {input_path}")
    for key, value in outputs.items():
        print(f"{key}: {value}")
    print(f"QC log: {qc_path}")
    print(f"Run log: {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
