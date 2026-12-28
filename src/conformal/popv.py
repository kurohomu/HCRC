"""Adapter for the official popV annotation algorithm.

This module intentionally depends on the external ``popv`` package only when
the adapter is instantiated. The score-level simulation pipeline does not use
popV; use this adapter for real AnnData reference/query experiments.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


DEFAULT_POPV_METHODS = (
    "knn_on_scvi",
    "scanvi",
    "knn_on_bbknn",
    "knn_on_scanorama",
    "knn_on_harmony",
    "svm",
    "rf",
    "xgboost",
    "onclass",
    "celltypist",
)


@dataclass(frozen=True)
class PopVConfig:
    ref_labels_key: str
    ref_batch_key: str | None
    cl_obo_folder: str | list[str] | bool
    query_batch_key: str | None = None
    query_layer_key: str | None = None
    ref_layer_key: str | None = None
    prediction_mode: str = "retrain"
    unknown_celltype_label: str = "unknown"
    n_samples_per_label: int | None = 300
    save_path_trained_models: str = "tmp/"
    pretrained_scvi_path: str | None = None
    relabel_reference_cells: bool = False
    hvg: int | None = 4000
    methods: tuple[str, ...] | None = DEFAULT_POPV_METHODS
    methods_kwargs: dict[str, dict[str, Any]] = field(default_factory=dict)
    save_path: str | None = None


class PopVAnnotator:
    """Thin wrapper around official popV preprocessing and annotation."""

    def __init__(self, config: PopVConfig):
        self.config = config

    def annotate(self, query_adata: Any, ref_adata: Any) -> Any:
        Process_Query, annotate_data = _load_popv()
        processed = Process_Query(
            query_adata=query_adata,
            ref_adata=ref_adata,
            ref_labels_key=self.config.ref_labels_key,
            ref_batch_key=self.config.ref_batch_key,
            cl_obo_folder=self.config.cl_obo_folder,
            query_batch_key=self.config.query_batch_key,
            query_layer_key=self.config.query_layer_key,
            ref_layer_key=self.config.ref_layer_key,
            prediction_mode=self.config.prediction_mode,
            unknown_celltype_label=self.config.unknown_celltype_label,
            n_samples_per_label=self.config.n_samples_per_label,
            save_path_trained_models=self.config.save_path_trained_models,
            pretrained_scvi_path=self.config.pretrained_scvi_path,
            relabel_reference_cells=self.config.relabel_reference_cells,
            hvg=self.config.hvg,
        )
        adata = _processed_adata(processed)
        annotate_data(
            adata,
            methods=list(self.config.methods) if self.config.methods is not None else None,
            save_path=self.config.save_path,
            methods_kwargs=self.config.methods_kwargs or None,
        )
        return adata


def run_popv(
    query_adata: Any,
    ref_adata: Any,
    *,
    ref_labels_key: str,
    ref_batch_key: str | None,
    cl_obo_folder: str | list[str] | bool,
    methods: Iterable[str] | None = DEFAULT_POPV_METHODS,
    **kwargs: Any,
) -> Any:
    """Run official popV on query/reference AnnData objects."""
    config = PopVConfig(
        ref_labels_key=ref_labels_key,
        ref_batch_key=ref_batch_key,
        cl_obo_folder=cl_obo_folder,
        methods=tuple(methods) if methods is not None else None,
        **kwargs,
    )
    return PopVAnnotator(config).annotate(query_adata, ref_adata)


def _load_popv() -> tuple[Any, Any]:
    try:
        from popv.annotation import annotate_data
        from popv.preprocessing import Process_Query
    except ImportError as exc:
        raise ImportError(
            "popV is not installed in this environment. Install the official "
            "popv package before running real-data popV annotation."
        ) from exc
    return Process_Query, annotate_data


def _processed_adata(processed: Any) -> Any:
    if hasattr(processed, "adata"):
        return processed.adata
    if hasattr(processed, "adata_concat"):
        return processed.adata_concat
    if hasattr(processed, "adata_prepared"):
        return processed.adata_prepared
    return processed


def ensure_path(path: str | Path | None) -> str | None:
    return None if path is None else str(path)
