"""Loss functions for HCRC single-cell prediction sets."""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import platform
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .utils import load_yaml, max_rss_gb, package_root, resolve_project_path, write_json


EXPERIMENT_ROOT = package_root()
LINEAGE_ORDER = ["myeloid", "lymphoid", "endothelial", "epithelial", "stromal", "immune", "other"]


@dataclass
class LossTree:
    root: str
    parent: dict[str, str | None]
    children: dict[str, list[str]]
    leaves: list[str]
    leaf_covers: dict[str, list[str]]
    node_name: dict[str, str]
    depth: dict[str, int]
    ancestors: dict[str, list[str]]
    d_max: int

    def induced_leaf_set(self, nodes: Iterable[str]) -> set[str]:
        result: set[str] = set()
        for node_id in nodes:
            if node_id not in self.leaf_covers:
                raise KeyError(f"Prediction node is not in ontology tree: {node_id}")
            result.update(self.leaf_covers[node_id])
        return result

    def path_to_root(self, node_id: str) -> list[str]:
        return self.ancestors[node_id]

    def distance(self, left: str, right: str) -> int:
        left_ancestors = set(self.ancestors[left])
        for node_id in self.ancestors[right]:
            if node_id in left_ancestors:
                lca = node_id
                return self.depth[left] + self.depth[right] - 2 * self.depth[lca]
        raise RuntimeError(f"No common ancestor found for {left} and {right}")


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not_installed"


def software_versions() -> dict[str, str]:
    return {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "numpy": package_version("numpy"),
        "pandas": package_version("pandas"),
    }


def clean_str(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def read_lines(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_tsv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def compute_depths(parent: dict[str, str | None], root: str) -> dict[str, int]:
    depths: dict[str, int] = {root: 0}

    def depth(node_id: str) -> int:
        if node_id in depths:
            return depths[node_id]
        parent_id = parent[node_id]
        if parent_id is None:
            raise ValueError(f"non-root node has no parent: {node_id}")
        depths[node_id] = depth(parent_id) + 1
        return depths[node_id]

    for node in parent:
        depth(node)
    return depths


def compute_ancestors(parent: dict[str, str | None]) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for node_id in parent:
        path: list[str] = []
        cursor: str | None = node_id
        seen: set[str] = set()
        while cursor is not None:
            if cursor in seen:
                raise ValueError(f"Cycle detected in ontology tree at {cursor}")
            seen.add(cursor)
            path.append(cursor)
            cursor = parent[cursor]
        result[node_id] = path
    return result


def compute_d_max(leaves: list[str], ancestors: dict[str, list[str]], depth: dict[str, int]) -> int:
    if len(leaves) < 2:
        return 1
    max_distance = 0
    for i, left in enumerate(leaves):
        left_ancestors = set(ancestors[left])
        for right in leaves[i + 1 :]:
            lca = next(node for node in ancestors[right] if node in left_ancestors)
            distance = depth[left] + depth[right] - 2 * depth[lca]
            max_distance = max(max_distance, distance)
    return max(max_distance, 1)


def load_tree(tree_path: Path, leaf_order: list[str] | None = None) -> LossTree:
    with tree_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    parent = {str(key): (None if value is None else str(value)) for key, value in raw["parent"].items()}
    children = {str(key): [str(child) for child in value] for key, value in raw["children"].items()}
    leaves = [str(leaf) for leaf in raw["leaves"]]
    if leaf_order is not None:
        if set(leaves) != set(leaf_order):
            raise ValueError("metadata leaf order and ontology tree leaves do not match")
        leaves = list(leaf_order)
    leaf_covers = {str(key): [str(leaf) for leaf in value] for key, value in raw["leaf_covers"].items()}
    node_name: dict[str, str] = {}
    for node in raw.get("nodes", []):
        node_id = str(node["node_id"])
        node_name[node_id] = clean_str(node.get("node_name")) or node_id
    for node_id in parent:
        children.setdefault(node_id, [])
        leaf_covers.setdefault(node_id, [node_id] if node_id in leaves else [])
        node_name.setdefault(node_id, node_id)
    root = str(raw["root"])
    depth = compute_depths(parent, root)
    ancestors = compute_ancestors(parent)
    d_max = compute_d_max(leaves, ancestors, depth)
    return LossTree(
        root=root,
        parent=parent,
        children=children,
        leaves=leaves,
        leaf_covers=leaf_covers,
        node_name=node_name,
        depth=depth,
        ancestors=ancestors,
        d_max=d_max,
    )


def miss_loss(true_leaf: str, prediction_set: list[str], tree: LossTree) -> int:
    return int(true_leaf not in tree.induced_leaf_set(prediction_set))


def hierarchical_distance_loss(true_leaf: str, prediction_set: list[str], tree: LossTree) -> float:
    covered = tree.induced_leaf_set(prediction_set)
    if not covered:
        return 1.0
    best = min(tree.distance(true_leaf, leaf) for leaf in covered)
    return float(best / tree.d_max)


def path_names(tree: LossTree, leaf_id: str) -> str:
    return " | ".join(tree.node_name.get(node, node) for node in tree.path_to_root(leaf_id))


def infer_major_lineage_for_text(text: str) -> str:
    normalized = text.lower()
    compact = " ".join(normalized.replace("-", " ").replace("_", " ").split())

    def has_term(term: str) -> bool:
        pattern = r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])"
        return re.search(pattern, compact) is not None

    myeloid_terms = [
        "macrophage",
        "monocyte",
        "dendritic",
        "myeloid",
        "mast cell",
        "granulocyte",
        "neutrophil",
        "eosinophil",
        "basophil",
    ]
    lymphoid_terms = [
        "t cell",
        "b cell",
        "lymphocyte",
        "natural killer",
        "nk cell",
        "plasma cell",
        "lymphoid",
    ]
    endothelial_terms = ["endothelial"]
    epithelial_terms = [
        "epithelial",
        "pneumocyte",
        "goblet",
        "ciliated",
        "ciliated cell",
        "club cell",
        "basal cell",
        "ionocyte",
        "secretory",
        "serous",
        "mucus",
        "acinar",
        "brush cell",
        "hillock",
        "neuroendocrine",
    ]
    stromal_terms = [
        "fibroblast",
        "stromal",
        "pericyte",
        "smooth muscle",
        "myofibroblast",
        "mesothelial",
        "contractile cell",
        "muscle cell",
        "connective tissue",
        "interstitial cell",
    ]
    immune_terms = ["hematopoietic", "leukocyte", "immune cell"]

    for lineage, terms in [
        ("myeloid", myeloid_terms),
        ("lymphoid", lymphoid_terms),
        ("endothelial", endothelial_terms),
        ("epithelial", epithelial_terms),
        ("stromal", stromal_terms),
        ("immune", immune_terms),
    ]:
        if any(has_term(term) for term in terms):
            return lineage
    return "other"


def infer_major_lineage_map(tree: LossTree, override_path: Path | None = None) -> dict[str, str]:
    lineage: dict[str, str] = {}
    if override_path is not None and override_path.exists():
        frame = pd.read_csv(override_path, sep=None, engine="python", dtype=str).fillna("")
        required = {"leaf_node_id", "major_lineage"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{override_path} is missing columns: {sorted(missing)}")
        lineage.update(
            {
                clean_str(row["leaf_node_id"]): clean_str(row["major_lineage"])
                for _, row in frame.iterrows()
                if clean_str(row["leaf_node_id"])
            }
        )
    for leaf in tree.leaves:
        if leaf not in lineage or lineage[leaf] not in LINEAGE_ORDER:
            lineage[leaf] = infer_major_lineage_for_text(path_names(tree, leaf))
    return lineage


def major_lineage_miss_loss(
    true_leaf: str,
    prediction_set: list[str],
    tree: LossTree,
    major_lineage: dict[str, str],
) -> int:
    covered = tree.induced_leaf_set(prediction_set)
    if not covered:
        return 1
    true_major = major_lineage[true_leaf]
    covered_major = {major_lineage[leaf] for leaf in covered}
    return int(true_major not in covered_major)


def leaf_lineage_rows(tree: LossTree, major_lineage: dict[str, str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for leaf in tree.leaves:
        rows.append(
            {
                "leaf_node_id": leaf,
                "leaf_name": tree.node_name.get(leaf, leaf),
                "major_lineage": major_lineage[leaf],
                "path_to_root": path_names(tree, leaf),
            }
        )
    return rows


def parse_prediction_file(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "true_leaf" not in row or "prediction_set" not in row:
                raise ValueError(f"{path}:{line_number} is missing true_leaf or prediction_set")
            yield row


def safe_float(value: Any) -> float | str:
    if value is None or value == "":
        return ""
    return float(value)


def evaluate_prediction_file(
    path: Path,
    tree: LossTree,
    major_lineage: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in parse_prediction_file(path):
        true_leaf = str(raw["true_leaf"])
        if true_leaf not in tree.leaves:
            raise ValueError(f"{path} contains true leaf not present in ontology tree: {true_leaf}")
        prediction_set = [str(node) for node in raw.get("prediction_set", [])]
        for node in prediction_set:
            if node not in tree.parent:
                raise ValueError(f"{path} contains prediction node not present in ontology tree: {node}")
        covered = tree.induced_leaf_set(prediction_set)
        loss_miss = miss_loss(true_leaf, prediction_set, tree)
        loss_distance = hierarchical_distance_loss(true_leaf, prediction_set, tree)
        loss_major = major_lineage_miss_loss(true_leaf, prediction_set, tree, major_lineage)
        stored_miss = raw.get("miss", None)
        if stored_miss is not None and int(stored_miss) != loss_miss:
            raise ValueError(
                f"{path} has inconsistent stored miss for cell {raw.get('cell_id')}: "
                f"{stored_miss} vs recomputed {loss_miss}"
            )
        rows.append(
            {
                "prediction_file": path.name,
                "cell_id": raw.get("cell_id", ""),
                "method": raw.get("method", ""),
                "alpha": raw.get("alpha", ""),
                "w": raw.get("w", ""),
                "tau": raw.get("tau", ""),
                "aggregation": raw.get("aggregation", ""),
                "true_leaf": true_leaf,
                "true_label": raw.get("true_label", tree.node_name.get(true_leaf, true_leaf)),
                "true_major_lineage": major_lineage[true_leaf],
                "n_reported_nodes": len(prediction_set),
                "n_covered_leaves": len(covered),
                "loss_miss": loss_miss,
                "loss_hierarchical_distance": loss_distance,
                "loss_major_lineage_miss": loss_major,
            }
        )
    if not rows:
        raise ValueError(f"{path} contains no prediction rows")
    frame = pd.DataFrame(rows)
    summary = {
        "prediction_file": path.name,
        "method": frame["method"].iloc[0],
        "alpha": frame["alpha"].iloc[0],
        "w": frame["w"].iloc[0],
        "tau": frame["tau"].iloc[0],
        "aggregation": frame["aggregation"].iloc[0],
        "n_cells": int(len(frame)),
        "mean_loss_miss": float(frame["loss_miss"].mean()),
        "mean_loss_hierarchical_distance": float(frame["loss_hierarchical_distance"].mean()),
        "mean_loss_major_lineage_miss": float(frame["loss_major_lineage_miss"].mean()),
        "mean_reported_nodes": float(frame["n_reported_nodes"].mean()),
        "mean_covered_leaves": float(frame["n_covered_leaves"].mean()),
    }
    return rows, summary


def discover_prediction_files(prediction_dir: Path, explicit: list[str] | None) -> list[Path]:
    if explicit:
        paths = []
        for value in explicit:
            path = resolve_project_path(value)
            if path is None:
                raise ValueError(f"Could not resolve prediction-set path: {value}")
            paths.append(path)
    else:
        paths = sorted(prediction_dir.glob("*.jsonl"))
    if not paths:
        raise FileNotFoundError(f"No prediction JSONL files found in {prediction_dir}")
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Prediction-set files not found: {missing}")
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute Step 9 losses for prediction sets.")
    parser.add_argument("--config", default=None, help="Loss config YAML.")
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ontology-tree", default=None)
    parser.add_argument("--metadata-dir", default=None)
    parser.add_argument("--prediction-sets-dir", default=None)
    parser.add_argument("--metrics-dir", default=None)
    parser.add_argument("--logs-dir", default=None)
    parser.add_argument("--prediction-set", action="append", default=None)
    parser.add_argument("--major-lineage-map", default=None)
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
    output_cfg = config.get("outputs", {}) or {}

    if args.ontology_tree is None:
        args.ontology_tree = f"ontology/{args.dataset_name}_tree.json"
    if args.metadata_dir is None:
        args.metadata_dir = output_cfg.get("metadata_dir", "metadata")
    if args.prediction_sets_dir is None:
        args.prediction_sets_dir = output_cfg.get("prediction_sets_dir", "prediction_sets")
    if args.metrics_dir is None:
        args.metrics_dir = output_cfg.get("loss_metrics_dir", "metrics/losses")
    if args.logs_dir is None:
        args.logs_dir = output_cfg.get("logs_dir", "logs")

    args.ontology_tree_path = resolve_project_path(args.ontology_tree)
    args.metadata_root = resolve_project_path(args.metadata_dir)
    args.prediction_sets_root = resolve_project_path(args.prediction_sets_dir)
    args.metrics_root = resolve_project_path(args.metrics_dir)
    args.logs_dir_path = resolve_project_path(args.logs_dir)
    args.major_lineage_map_path = resolve_project_path(args.major_lineage_map) if args.major_lineage_map else None
    if None in {
        args.ontology_tree_path,
        args.metadata_root,
        args.prediction_sets_root,
        args.metrics_root,
        args.logs_dir_path,
    }:
        raise ValueError("Could not resolve one or more paths")
    return args


def main() -> int:
    started_at = time.time()
    args = apply_config_defaults(parse_args())
    dataset_name = args.dataset_name
    seed = int(args.seed)
    metadata_dir = args.metadata_root / dataset_name / f"seed_{seed}"
    prediction_dir = args.prediction_sets_root / dataset_name / f"seed_{seed}"
    output_dir = args.metrics_root / dataset_name / f"seed_{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    args.logs_dir_path.mkdir(parents=True, exist_ok=True)

    leaf_order_path = metadata_dir / "leaf_node_order.txt"
    leaf_order = read_lines(leaf_order_path) if leaf_order_path.exists() else None
    tree = load_tree(args.ontology_tree_path, leaf_order=leaf_order)
    major_lineage = infer_major_lineage_map(tree, args.major_lineage_map_path)

    lineage_path = metadata_dir / "leaf_major_lineage.tsv"
    write_tsv(
        lineage_path,
        leaf_lineage_rows(tree, major_lineage),
        ["leaf_node_id", "leaf_name", "major_lineage", "path_to_root"],
    )

    prediction_files = discover_prediction_files(prediction_dir, args.prediction_set)
    per_cell_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for path in prediction_files:
        rows, summary = evaluate_prediction_file(path, tree, major_lineage)
        per_cell_rows.extend(rows)
        summary_rows.append(summary)

    per_cell_path = output_dir / "per_cell_losses.csv"
    summary_path = output_dir / "loss_summary.csv"
    per_cell_fields = [
        "prediction_file",
        "cell_id",
        "method",
        "alpha",
        "w",
        "tau",
        "aggregation",
        "true_leaf",
        "true_label",
        "true_major_lineage",
        "n_reported_nodes",
        "n_covered_leaves",
        "loss_miss",
        "loss_hierarchical_distance",
        "loss_major_lineage_miss",
    ]
    summary_fields = [
        "prediction_file",
        "method",
        "alpha",
        "w",
        "tau",
        "aggregation",
        "n_cells",
        "mean_loss_miss",
        "mean_loss_hierarchical_distance",
        "mean_loss_major_lineage_miss",
        "mean_reported_nodes",
        "mean_covered_leaves",
    ]
    write_csv(per_cell_path, per_cell_rows, per_cell_fields)
    write_csv(summary_path, summary_rows, summary_fields)

    run_log = args.logs_dir_path / f"losses_{dataset_name}_seed_{seed}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    payload = {
        "dataset_name": dataset_name,
        "seed": seed,
        "dataset_version": args.dataset_version,
        "ontology_version": args.ontology_version,
        "ontology_tree": str(args.ontology_tree_path),
        "prediction_dir": str(prediction_dir),
        "prediction_files": [str(path) for path in prediction_files],
        "outputs": {
            "per_cell_losses": str(per_cell_path),
            "loss_summary": str(summary_path),
            "leaf_major_lineage": str(lineage_path),
        },
        "n_prediction_files": len(prediction_files),
        "n_per_cell_rows": len(per_cell_rows),
        "losses": ["miss", "hierarchical_distance", "major_lineage_miss"],
        "d_max": tree.d_max,
        "major_lineage_counts": {
            str(key): int(value)
            for key, value in pd.Series(major_lineage).value_counts().sort_index().items()
        },
        "runtime_seconds": time.time() - started_at,
        "peak_memory_gb": max_rss_gb(),
        "software": software_versions(),
    }
    write_json(run_log, payload)

    print(f"Computed Step 9 losses for {dataset_name} seed {seed}")
    print(f"prediction_files: {len(prediction_files)}")
    print(f"per_cell_rows: {len(per_cell_rows)}")
    print(f"d_max: {tree.d_max}")
    print(f"loss_summary: {summary_path}")
    print(f"run_log: {run_log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
