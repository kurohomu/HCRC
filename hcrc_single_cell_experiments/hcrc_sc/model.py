"""Base annotator training for HCRC single-cell experiments."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import anndata as ad
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from .utils import load_yaml, max_rss_gb, package_root, resolve_project_path, write_json


EXPERIMENT_ROOT = package_root()
SPLIT_NAMES = ["train", "temp_cal", "crc_cal", "test"]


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
        "joblib": package_version("joblib"),
        "numpy": package_version("numpy"),
        "pandas": package_version("pandas"),
        "scikit_learn": package_version("scikit-learn"),
        "scipy": package_version("scipy"),
    }


def clean_str(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def clean_series(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna("").astype(str).str.strip()


def infer_split_dir(dataset_name: str, seed: int) -> Path:
    return EXPERIMENT_ROOT / "splits" / dataset_name / f"seed_{seed}"


def infer_tree_path(dataset_name: str) -> Path:
    return EXPERIMENT_ROOT / "ontology" / f"{dataset_name}_tree.json"


def read_lines(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Required split file not found: {path}")
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_ontology_class_order(tree_path: Path) -> tuple[list[str], list[str], pd.DataFrame]:
    with tree_path.open("r", encoding="utf-8") as handle:
        tree = json.load(handle)

    nodes = {str(node["node_id"]): node for node in tree.get("nodes", [])}
    leaf_ids = [str(leaf_id) for leaf_id in tree.get("leaves", [])]
    if not leaf_ids:
        leaf_ids = [
            str(node["node_id"])
            for node in tree.get("nodes", [])
            if node.get("node_type") == "dataset_leaf" or bool(node.get("is_leaf"))
        ]
    if not leaf_ids:
        raise ValueError(f"No dataset leaves found in ontology tree: {tree_path}")

    labels: list[str] = []
    rows: list[dict[str, Any]] = []
    for index, leaf_id in enumerate(leaf_ids):
        node = nodes.get(leaf_id)
        if node is None:
            raise ValueError(f"Ontology tree leaf is missing from nodes table: {leaf_id}")
        label = clean_str(node.get("cell_type_harmonized")) or clean_str(node.get("node_name"))
        if not label:
            raise ValueError(f"Ontology leaf has no cell-type label: {leaf_id}")
        labels.append(label)
        rows.append(
            {
                "class_index": index,
                "cell_type_harmonized": label,
                "leaf_node_id": leaf_id,
                "cell_ontology_id": clean_str(node.get("cell_ontology_id")),
            }
        )

    duplicates = pd.Series(labels)[pd.Series(labels).duplicated()].unique()
    if len(duplicates) > 0:
        raise ValueError(f"Ontology class order contains duplicate labels: {list(duplicates)}")
    return labels, leaf_ids, pd.DataFrame(rows)


def validate_obs_columns(obs: pd.DataFrame, cell_id_col: str, label_col: str) -> None:
    missing = [column for column in [cell_id_col, label_col] if column not in obs.columns]
    if missing:
        raise KeyError(f"AnnData obs is missing required model columns: {missing}")
    cell_ids = clean_series(obs[cell_id_col])
    duplicates = cell_ids[cell_ids.duplicated()].unique()
    if len(duplicates) > 0:
        preview = ", ".join(map(str, duplicates[:5]))
        raise ValueError(f"{cell_id_col} must be unique for training; duplicates include {preview}")


def build_split_indices(
    obs: pd.DataFrame,
    split_dir: Path,
    cell_id_col: str,
) -> tuple[dict[str, np.ndarray], dict[str, list[str]]]:
    cell_ids = clean_series(obs[cell_id_col])
    position_by_cell = {cell_id: index for index, cell_id in enumerate(cell_ids)}
    split_indices: dict[str, np.ndarray] = {}
    split_cells: dict[str, list[str]] = {}
    seen: dict[str, str] = {}

    for split in SPLIT_NAMES:
        cells = read_lines(split_dir / f"{split}_cells.txt")
        duplicate_cells = pd.Series(cells)[pd.Series(cells).duplicated()].unique()
        if len(duplicate_cells) > 0:
            raise ValueError(f"{split}_cells.txt contains duplicate cell IDs: {list(duplicate_cells[:5])}")
        missing = [cell for cell in cells if cell not in position_by_cell]
        if missing:
            raise ValueError(f"{split}_cells.txt contains cells absent from AnnData, e.g. {missing[:5]}")
        overlaps = [cell for cell in cells if cell in seen]
        if overlaps:
            first = overlaps[0]
            raise ValueError(f"Cell {first} appears in both {seen[first]} and {split}")
        for cell in cells:
            seen[cell] = split
        split_cells[split] = cells
        split_indices[split] = np.asarray([position_by_cell[cell] for cell in cells], dtype=np.int64)

    if len(seen) != len(obs):
        missing_count = len(obs) - len(seen)
        raise ValueError(
            f"Split files cover {len(seen)} cells but AnnData contains {len(obs)} cells "
            f"({missing_count} cells are unassigned)."
        )
    return split_indices, split_cells


def encode_labels(
    obs: pd.DataFrame,
    class_order: list[str],
    label_col: str,
) -> np.ndarray:
    label_to_index = {label: index for index, label in enumerate(class_order)}
    labels = clean_series(obs[label_col])
    unknown = sorted(set(labels) - set(label_to_index))
    if unknown:
        raise ValueError(f"AnnData labels are not present in ontology class order: {unknown[:10]}")
    return labels.map(label_to_index).to_numpy(dtype=np.int64)


def check_train_class_coverage(
    y_train: np.ndarray,
    class_order: list[str],
    allow_missing_train_classes: bool,
) -> list[str]:
    present = set(map(int, np.unique(y_train)))
    missing = [label for index, label in enumerate(class_order) if index not in present]
    if missing and not allow_missing_train_classes:
        raise ValueError(
            "Training split does not contain all ontology leaves. Missing labels: "
            + ", ".join(missing[:20])
        )
    return missing


def as_model_matrix(X: Any, indices: np.ndarray) -> Any:
    subset = X[indices, :]
    if sparse.issparse(subset):
        return subset.tocsr().astype(np.float32)
    return np.asarray(subset, dtype=np.float32)


def fit_logistic_regression(
    X_train: Any,
    y_train: np.ndarray,
    args: argparse.Namespace,
) -> tuple[LogisticRegression, list[str]]:
    model = LogisticRegression(
        penalty=args.penalty,
        C=args.C,
        class_weight=args.class_weight,
        multi_class="multinomial",
        solver=args.solver,
        max_iter=args.max_iter,
        n_jobs=args.n_jobs,
        random_state=args.seed,
        tol=args.tol,
        verbose=args.verbose,
    )
    fit_warnings: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        warnings.filterwarnings(
            "ignore",
            message="'multi_class' was deprecated",
            category=FutureWarning,
        )
        model.fit(X_train, y_train)
    for warning in caught:
        fit_warnings.append(str(warning.message))
    return model, fit_warnings


def decision_logits(model: LogisticRegression, X: Any, n_classes: int) -> np.ndarray:
    logits = model.decision_function(X)
    if logits.ndim == 1:
        if n_classes != 2:
            raise ValueError(f"Expected {n_classes} classes but binary decision_function was returned")
        logits = np.column_stack([-logits, logits])
    if logits.shape[1] != n_classes:
        raise ValueError(f"Expected logits with {n_classes} columns, observed {logits.shape[1]}")
    return np.asarray(logits, dtype=np.float32)


def stable_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def metrics_from_logits(logits: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    if len(y_true) == 0:
        return {"n_cells": 0, "top1_accuracy": float("nan"), "raw_softmax_nll": float("nan")}
    probs = stable_softmax(logits.astype(np.float64, copy=False))
    top1 = logits.argmax(axis=1)
    clipped = np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)
    return {
        "n_cells": int(len(y_true)),
        "top1_accuracy": float(np.mean(top1 == y_true)),
        "raw_softmax_nll": float(-np.mean(np.log(clipped))),
    }


def write_text_lines(path: Path, values: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(values) + ("\n" if values else ""), encoding="utf-8")


def write_training_metadata(
    metadata_dir: Path,
    class_order: list[str],
    leaf_order: list[str],
    class_table: pd.DataFrame,
    split_cells: dict[str, list[str]],
    y_by_split: dict[str, np.ndarray],
) -> dict[str, str]:
    outputs: dict[str, str] = {}
    class_order_path = metadata_dir / "class_order.txt"
    write_text_lines(class_order_path, class_order)
    outputs["class_order"] = str(class_order_path)

    leaf_order_path = metadata_dir / "leaf_node_order.txt"
    write_text_lines(leaf_order_path, leaf_order)
    outputs["leaf_node_order"] = str(leaf_order_path)

    class_table_path = metadata_dir / "class_order.tsv"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    class_table.to_csv(class_table_path, sep="\t", index=False)
    outputs["class_order_tsv"] = str(class_table_path)

    for split in SPLIT_NAMES:
        cells_path = metadata_dir / f"{split}_cell_ids.txt"
        labels_path = metadata_dir / f"{split}_label_indices.npy"
        write_text_lines(cells_path, split_cells[split])
        np.save(labels_path, y_by_split[split])
        outputs[f"{split}_cell_ids"] = str(cells_path)
        outputs[f"{split}_label_indices"] = str(labels_path)
    return outputs


def preprocessing_metadata(adata: ad.AnnData) -> dict[str, Any]:
    raw = adata.uns.get("hcrc_preprocessing", {})
    result: dict[str, Any] = {}
    for key, value in dict(raw).items():
        if isinstance(value, np.generic):
            result[key] = value.item()
        else:
            result[key] = value
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the base single-cell annotator.")
    parser.add_argument("--config", default=None, help="Model training config YAML.")
    parser.add_argument("--adata", required=True, help="Mode A log1p/HVG AnnData file.")
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split-dir", default=None)
    parser.add_argument("--ontology-tree", default=None)
    parser.add_argument("--models-dir", default=None)
    parser.add_argument("--logits-dir", default=None)
    parser.add_argument("--metadata-dir", default=None)
    parser.add_argument("--logs-dir", default=None)
    parser.add_argument("--cell-id-col", default=None)
    parser.add_argument("--label-col", default=None)
    parser.add_argument("--C", type=float, default=None)
    parser.add_argument("--penalty", default=None)
    parser.add_argument("--class-weight", default=None)
    parser.add_argument("--solver", default=None)
    parser.add_argument("--max-iter", type=int, default=None)
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--tol", type=float, default=None)
    parser.add_argument("--verbose", type=int, default=None)
    parser.add_argument("--allow-missing-train-classes", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--dataset-version", default="unknown")
    parser.add_argument("--ontology-version", default="unknown")
    return parser.parse_args()


def apply_config_defaults(args: argparse.Namespace) -> argparse.Namespace:
    config: dict[str, Any] = {}
    if args.config:
        config_path = resolve_project_path(args.config)
        if config_path is None:
            raise ValueError(f"Could not resolve config path: {args.config}")
        config = load_yaml(config_path)
    columns = config.get("columns", {}) or {}
    model_cfg = config.get("logistic_regression", {}) or {}
    output_cfg = config.get("outputs", {}) or {}

    if args.cell_id_col is None:
        args.cell_id_col = columns.get("cell_id", "cell_id")
    if args.label_col is None:
        args.label_col = columns.get("label", "cell_type_harmonized")
    if args.C is None:
        args.C = float(model_cfg.get("C", 1.0))
    if args.penalty is None:
        args.penalty = str(model_cfg.get("penalty", "l2"))
    if args.class_weight is None:
        args.class_weight = model_cfg.get("class_weight", "balanced")
    if args.solver is None:
        args.solver = str(model_cfg.get("solver", "saga"))
    if args.max_iter is None:
        args.max_iter = int(model_cfg.get("max_iter", 5000))
    if args.n_jobs is None:
        args.n_jobs = int(model_cfg.get("n_jobs", -1))
    if args.tol is None:
        args.tol = float(model_cfg.get("tol", 1e-4))
    if args.verbose is None:
        args.verbose = int(model_cfg.get("verbose", 0))
    if args.allow_missing_train_classes is None:
        args.allow_missing_train_classes = bool(model_cfg.get("allow_missing_train_classes", False))
    if args.models_dir is None:
        args.models_dir = output_cfg.get("models_dir", "models")
    if args.logits_dir is None:
        args.logits_dir = output_cfg.get("logits_dir", "logits")
    if args.metadata_dir is None:
        args.metadata_dir = output_cfg.get("metadata_dir", "metadata")
    if args.logs_dir is None:
        args.logs_dir = output_cfg.get("logs_dir", "logs")

    args.models_dir = resolve_project_path(args.models_dir)
    args.logits_dir = resolve_project_path(args.logits_dir)
    args.metadata_dir = resolve_project_path(args.metadata_dir)
    args.logs_dir = resolve_project_path(args.logs_dir)
    if None in {args.models_dir, args.logits_dir, args.metadata_dir, args.logs_dir}:
        raise ValueError("Could not resolve one or more output directories")
    return args


def main() -> int:
    started_at = time.time()
    args = apply_config_defaults(parse_args())
    adata_path = resolve_project_path(args.adata)
    if adata_path is None or not adata_path.exists():
        raise FileNotFoundError(f"AnnData file not found: {args.adata}")

    dataset_name = args.dataset_name or adata_path.name.removesuffix("_log1p_hvg.h5ad").removesuffix(".h5ad")
    split_dir = resolve_project_path(args.split_dir) if args.split_dir else infer_split_dir(dataset_name, args.seed)
    tree_path = resolve_project_path(args.ontology_tree) if args.ontology_tree else infer_tree_path(dataset_name)
    if split_dir is None or not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")
    if tree_path is None or not tree_path.exists():
        raise FileNotFoundError(f"Ontology tree not found: {tree_path}")

    class_order, leaf_order, class_table = load_ontology_class_order(tree_path)
    adata = ad.read_h5ad(adata_path)
    validate_obs_columns(adata.obs, args.cell_id_col, args.label_col)
    split_indices, split_cells = build_split_indices(adata.obs, split_dir, args.cell_id_col)
    y_all = encode_labels(adata.obs, class_order, args.label_col)
    y_by_split = {split: y_all[split_indices[split]] for split in SPLIT_NAMES}
    missing_train_classes = check_train_class_coverage(
        y_by_split["train"],
        class_order,
        args.allow_missing_train_classes,
    )

    X_train = as_model_matrix(adata.X, split_indices["train"])
    model, fit_warnings = fit_logistic_regression(X_train, y_by_split["train"], args)
    expected_classes = np.arange(len(class_order), dtype=np.int64)
    if not np.array_equal(model.classes_, expected_classes):
        raise ValueError(
            "Fitted model classes do not match ontology class order. "
            f"Observed {model.classes_.tolist()[:10]}..."
        )

    model_dir = args.models_dir / dataset_name / f"seed_{args.seed}"
    logits_dir = args.logits_dir / dataset_name / f"seed_{args.seed}"
    metadata_dir = args.metadata_dir / dataset_name / f"seed_{args.seed}"
    model_dir.mkdir(parents=True, exist_ok=True)
    logits_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, str] = {}
    split_metrics: dict[str, dict[str, float]] = {}
    for split in ["temp_cal", "crc_cal", "test"]:
        X_split = as_model_matrix(adata.X, split_indices[split])
        logits = decision_logits(model, X_split, len(class_order))
        logits_path = logits_dir / f"logits_{split}.npy"
        np.save(logits_path, logits)
        outputs[f"logits_{split}"] = str(logits_path)
        split_metrics[split] = metrics_from_logits(logits, y_by_split[split])

    model_path = model_dir / "logreg_model.pkl"
    joblib.dump(
        {
            "estimator": model,
            "class_order": class_order,
            "leaf_node_order": leaf_order,
            "label_col": args.label_col,
            "cell_id_col": args.cell_id_col,
            "ontology_tree": str(tree_path),
        },
        model_path,
    )
    outputs["model"] = str(model_path)
    outputs.update(write_training_metadata(metadata_dir, class_order, leaf_order, class_table, split_cells, y_by_split))

    training_qc_path = metadata_dir / "training_qc.json"
    outputs["training_qc"] = str(training_qc_path)

    run_payload = {
        "dataset_name": dataset_name,
        "seed": args.seed,
        "model_name": "multinomial_logistic_regression",
        "dataset_version": args.dataset_version,
        "ontology_version": args.ontology_version,
        "input_adata": str(adata_path),
        "split_dir": str(split_dir),
        "ontology_tree": str(tree_path),
        "outputs": outputs,
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "n_classes": len(class_order),
        "split_sizes": {split: int(len(split_indices[split])) for split in SPLIT_NAMES},
        "missing_train_classes": missing_train_classes,
        "hyperparameters": {
            "penalty": args.penalty,
            "C": args.C,
            "class_weight": args.class_weight,
            "multi_class": "multinomial",
            "solver": args.solver,
            "max_iter": args.max_iter,
            "n_jobs": args.n_jobs,
            "random_state": args.seed,
            "tol": args.tol,
        },
        "model_n_iter": [int(value) for value in np.ravel(model.n_iter_)],
        "fit_warnings": fit_warnings,
        "split_metrics_raw_softmax": split_metrics,
        "preprocessing": preprocessing_metadata(adata),
        "runtime_seconds": time.time() - started_at,
        "peak_memory_gb": max_rss_gb(),
        "software": software_versions(),
    }
    write_json(training_qc_path, run_payload)

    args.logs_dir.mkdir(parents=True, exist_ok=True)
    run_log = args.logs_dir / f"train_logreg_{dataset_name}_seed_{args.seed}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    write_json(run_log, run_payload)

    print(f"Trained multinomial logistic regression for {dataset_name} seed {args.seed}")
    print(f"cells: {adata.n_obs}")
    print(f"genes: {adata.n_vars}")
    print(f"classes: {len(class_order)}")
    print(f"model: {model_path}")
    for split in ["temp_cal", "crc_cal", "test"]:
        metric = split_metrics[split]
        print(
            f"{split}: n={metric['n_cells']} "
            f"top1_accuracy={metric['top1_accuracy']:.4f} "
            f"raw_softmax_nll={metric['raw_softmax_nll']:.4f}"
        )
    print(f"run_log: {run_log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
