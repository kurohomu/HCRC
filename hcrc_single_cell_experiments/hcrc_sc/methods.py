"""Prediction-set methods for HCRC single-cell experiments.

This module implements the local Step 8 methods:

* Top-1 classifier baseline.
* Confidence-threshold baseline.
* Leaf-CRC.
* HCRC-Compress.
* HCRC-Cover.

The methods consume calibrated probabilities from Step 7 when available. For
pipeline verification before Step 7 is run, ``--score-source raw-softmax`` or
``--score-source auto`` can derive probabilities from the raw logits emitted by
Step 6. The run log records the score source so formal experiments can enforce
temperature-scaled inputs.
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import math
import platform
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .utils import load_yaml, max_rss_gb, package_root, resolve_project_path, write_json


EXPERIMENT_ROOT = package_root()
DEFAULT_ALPHA_GRID = [0.01, 0.025, 0.05, 0.10, 0.20]
DEFAULT_W_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
DEFAULT_TAU_GRID = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
DEFAULT_AGGREGATIONS = ["max", "sum", "mean"]
EPS = 1e-12


@dataclass
class HCRCTree:
    root: str
    parent: dict[str, str | None]
    children: dict[str, list[str]]
    leaves: list[str]
    leaf_covers: dict[str, list[str]]
    node_name: dict[str, str]
    depth: dict[str, int]
    leaf_to_index: dict[str, int]

    @property
    def nodes(self) -> list[str]:
        return list(self.parent)

    def cover_set(self, node_id: str) -> set[str]:
        return set(self.leaf_covers[node_id])

    def cover_indices(self, node_id: str) -> list[int]:
        return [self.leaf_to_index[leaf] for leaf in self.leaf_covers[node_id]]

    def induced_leaf_set(self, nodes: Iterable[str]) -> set[str]:
        result: set[str] = set()
        for node_id in nodes:
            result.update(self.leaf_covers[node_id])
        return result

    def is_ancestor(self, ancestor: str, node_id: str) -> bool:
        cursor: str | None = node_id
        while cursor is not None:
            if cursor == ancestor:
                return True
            cursor = self.parent[cursor]
        return False

    def is_antichain(self, nodes: Iterable[str]) -> bool:
        node_list = list(nodes)
        for i, left in enumerate(node_list):
            for right in node_list[i + 1 :]:
                if self.is_ancestor(left, right) or self.is_ancestor(right, left):
                    return False
        return True

    def summary_complexity(self, nodes: Iterable[str], w: float) -> float:
        node_list = list(nodes)
        return float(w * len(node_list) + (1.0 - w) * len(self.induced_leaf_set(node_list)))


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


def parse_float_list(values: list[str] | None, default: list[float]) -> list[float]:
    if not values:
        return list(default)
    parsed: list[float] = []
    for value in values:
        for token in str(value).split(","):
            token = token.strip()
            if token:
                parsed.append(float(token))
    return parsed


def parse_str_list(values: list[str] | None, default: list[str]) -> list[str]:
    if not values:
        return list(default)
    parsed: list[str] = []
    for value in values:
        for token in str(value).split(","):
            token = token.strip()
            if token:
                parsed.append(token)
    return parsed


def format_float(value: float) -> str:
    text = f"{value:.12g}"
    return text.replace("-", "m").replace(".", "p")


def stable_softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return (exp / exp.sum(axis=1, keepdims=True)).astype(np.float32)


def load_tree(tree_path: Path, leaf_order: list[str]) -> HCRCTree:
    with tree_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    parent = {str(key): value for key, value in raw["parent"].items()}
    parent = {key: (None if value is None else str(value)) for key, value in parent.items()}
    children = {str(key): [str(child) for child in value] for key, value in raw["children"].items()}
    leaves = [str(leaf) for leaf in raw["leaves"]]
    if leaves != leaf_order:
        if set(leaves) != set(leaf_order):
            raise ValueError("Ontology leaves and model leaf order do not match")
        leaves = list(leaf_order)
    raw_covers = raw.get("leaf_covers") or {}
    leaf_covers = {str(key): [str(leaf) for leaf in value] for key, value in raw_covers.items()}
    node_name: dict[str, str] = {}
    depth: dict[str, int] = {}
    for node in raw.get("nodes", []):
        node_id = str(node["node_id"])
        node_name[node_id] = clean_str(node.get("node_name")) or node_id
        depth[node_id] = int(node.get("depth", 0))
    for node_id in parent:
        children.setdefault(node_id, [])
        node_name.setdefault(node_id, node_id)
        leaf_covers.setdefault(node_id, [node_id] if node_id in leaves else [])
    leaf_to_index = {leaf: index for index, leaf in enumerate(leaf_order)}
    return HCRCTree(
        root=str(raw["root"]),
        parent=parent,
        children=children,
        leaves=leaves,
        leaf_covers=leaf_covers,
        node_name=node_name,
        depth=depth,
        leaf_to_index=leaf_to_index,
    )


def load_model_metadata(metadata_dir: Path) -> tuple[list[str], list[str], dict[str, np.ndarray], dict[str, list[str]]]:
    class_order = read_lines(metadata_dir / "class_order.txt")
    leaf_order = read_lines(metadata_dir / "leaf_node_order.txt")
    labels: dict[str, np.ndarray] = {}
    cells: dict[str, list[str]] = {}
    for split in ["crc_cal", "test"]:
        labels[split] = np.load(metadata_dir / f"{split}_label_indices.npy")
        cells[split] = read_lines(metadata_dir / f"{split}_cell_ids.txt")
        if len(labels[split]) != len(cells[split]):
            raise ValueError(f"{split} labels and cell IDs have different lengths")
    if len(class_order) != len(leaf_order):
        raise ValueError("class_order.txt and leaf_node_order.txt have different lengths")
    return class_order, leaf_order, labels, cells


def load_probabilities(
    dataset_name: str,
    seed: int,
    score_source: str,
    split: str,
    expected_n: int,
    expected_classes: int,
) -> tuple[np.ndarray, str, Path]:
    prob_path = EXPERIMENT_ROOT / "calibrated_probs" / dataset_name / f"seed_{seed}" / f"probs_{split}.npy"
    logits_path = EXPERIMENT_ROOT / "logits" / dataset_name / f"seed_{seed}" / f"logits_{split}.npy"

    if score_source in {"auto", "calibrated"} and prob_path.exists():
        probs = np.load(prob_path)
        source = "calibrated"
        path = prob_path
    elif score_source == "calibrated":
        raise FileNotFoundError(f"Calibrated probabilities not found: {prob_path}")
    elif score_source in {"auto", "raw-softmax"} and logits_path.exists():
        probs = stable_softmax(np.load(logits_path))
        source = "raw-softmax"
        path = logits_path
    else:
        raise FileNotFoundError(f"Neither calibrated probabilities nor logits found for {split}")

    if probs.shape != (expected_n, expected_classes):
        raise ValueError(
            f"{split} probability shape mismatch: expected {(expected_n, expected_classes)}, "
            f"observed {probs.shape} from {path}"
        )
    if not np.isfinite(probs).all():
        raise ValueError(f"{split} probabilities contain non-finite values: {path}")
    row_sums = probs.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-4):
        raise ValueError(f"{split} probabilities do not sum to 1 within tolerance: {path}")
    return np.asarray(probs, dtype=np.float32), source, path


def allowed_misses(n: int, alpha: float, correction: int = 1) -> int:
    if n <= 0:
        raise ValueError("Calibration set is empty")
    if correction <= 0:
        raise ValueError("Correction must be positive")
    alpha_eff = alpha / correction
    if not (0.0 < alpha_eff <= 1.0):
        raise ValueError(f"Invalid effective alpha: {alpha_eff}")
    return max(0, min(n, math.ceil((n + 1) * alpha_eff) - 1))


def calibrate_threshold_from_true_scores(
    true_scores: np.ndarray,
    alpha: float,
    correction: int = 1,
) -> dict[str, float | int]:
    n = int(len(true_scores))
    max_misses = allowed_misses(n, alpha, correction)
    breakpoints = np.clip(1.0 - np.asarray(true_scores, dtype=np.float64), 0.0, 1.0)
    candidates = sorted(set(float(value) for value in breakpoints.tolist()) | {1.0})
    for lam in candidates:
        misses = int(np.sum(breakpoints > lam))
        if misses <= max_misses:
            return {
                "lambda_hat": float(lam),
                "score_threshold": float(1.0 - lam),
                "allowed_misses": int(max_misses),
                "risk_threshold": float(max_misses / n),
                "calibration_misses": misses,
                "calibration_risk": float(misses / n),
            }
    return {
        "lambda_hat": 1.0,
        "score_threshold": 0.0,
        "allowed_misses": int(max_misses),
        "risk_threshold": float(max_misses / n),
        "calibration_misses": 0,
        "calibration_risk": 0.0,
    }


def leaf_set_from_scores(probs: np.ndarray, threshold: float, leaf_order: list[str]) -> list[list[str]]:
    result: list[list[str]] = []
    for row in probs:
        indices = np.flatnonzero(row >= threshold - EPS)
        result.append([leaf_order[int(index)] for index in indices.tolist()])
    return result


def node_names(tree: HCRCTree, node_ids: Iterable[str]) -> list[str]:
    return [tree.node_name.get(node_id, node_id) for node_id in node_ids]


def prediction_record(
    cell_id: str,
    true_leaf: str,
    true_label: str,
    prediction_set: list[str],
    tree: HCRCTree,
    method: str,
    alpha: float | None = None,
    w: float | None = None,
    tau: float | None = None,
    lambda_hat: float | None = None,
    aggregation: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    covered = tree.induced_leaf_set(prediction_set)
    record: dict[str, Any] = {
        "cell_id": cell_id,
        "true_leaf": true_leaf,
        "true_label": true_label,
        "method": method,
        "prediction_set": prediction_set,
        "prediction_names": node_names(tree, prediction_set),
        "n_reported_nodes": len(prediction_set),
        "n_covered_leaves": len(covered),
        "miss": int(true_leaf not in covered),
        "contains_root": tree.root in prediction_set,
        "contains_internal_node": any(node not in tree.leaf_to_index for node in prediction_set),
    }
    if alpha is not None:
        record["alpha"] = alpha
    if w is not None:
        record["w"] = w
        record["summary_complexity"] = tree.summary_complexity(prediction_set, w)
    if tau is not None:
        record["tau"] = tau
    if lambda_hat is not None:
        record["lambda_hat"] = lambda_hat
    if aggregation is not None:
        record["aggregation"] = aggregation
    if extra:
        record.update(extra)
    return record


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def validate_prediction_sets(tree: HCRCTree, path: Path) -> dict[str, int]:
    n_rows = 0
    n_invalid_antichain = 0
    n_missing_node = 0
    n_miss = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            nodes = list(row["prediction_set"])
            n_rows += 1
            if any(node not in tree.parent for node in nodes):
                n_missing_node += 1
            if not tree.is_antichain(nodes):
                n_invalid_antichain += 1
            n_miss += int(row.get("miss", 0))
    return {
        "n_rows": n_rows,
        "n_invalid_antichain": n_invalid_antichain,
        "n_missing_node": n_missing_node,
        "n_miss": n_miss,
    }


def run_top1(
    out_dir: Path,
    probs_test: np.ndarray,
    labels_test: np.ndarray,
    test_cells: list[str],
    class_order: list[str],
    leaf_order: list[str],
    tree: HCRCTree,
) -> dict[str, str]:
    top_indices = probs_test.argmax(axis=1)
    max_probs = probs_test.max(axis=1)

    def rows() -> Iterable[dict[str, Any]]:
        for i, index in enumerate(top_indices.tolist()):
            true_index = int(labels_test[i])
            yield prediction_record(
                cell_id=test_cells[i],
                true_leaf=leaf_order[true_index],
                true_label=class_order[true_index],
                prediction_set=[leaf_order[index]],
                tree=tree,
                method="top1",
                extra={
                    "top_leaf": leaf_order[index],
                    "top_label": class_order[index],
                    "max_probability": float(max_probs[i]),
                },
            )

    path = out_dir / "top1_test.jsonl"
    write_jsonl(path, rows())
    return {"top1": str(path)}


def run_confidence(
    out_dir: Path,
    probs_test: np.ndarray,
    labels_test: np.ndarray,
    test_cells: list[str],
    class_order: list[str],
    leaf_order: list[str],
    tree: HCRCTree,
    tau_grid: list[float],
    abstain_action: str,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    outputs: dict[str, str] = {}
    summary_rows: list[dict[str, Any]] = []
    top_indices = probs_test.argmax(axis=1)
    max_probs = probs_test.max(axis=1)
    for tau in tau_grid:
        tau_token = format_float(tau)
        path = out_dir / f"confidence_tau_{tau_token}_test.jsonl"

        def rows() -> Iterable[dict[str, Any]]:
            for i, index in enumerate(top_indices.tolist()):
                true_index = int(labels_test[i])
                abstained = bool(max_probs[i] < tau)
                if abstained and abstain_action == "root":
                    pred = [tree.root]
                elif abstained:
                    pred = []
                else:
                    pred = [leaf_order[index]]
                yield prediction_record(
                    cell_id=test_cells[i],
                    true_leaf=leaf_order[true_index],
                    true_label=class_order[true_index],
                    prediction_set=pred,
                    tree=tree,
                    method="confidence_threshold",
                    tau=tau,
                    extra={
                        "abstained": abstained,
                        "abstain_action": abstain_action,
                        "top_leaf": leaf_order[index],
                        "top_label": class_order[index],
                        "max_probability": float(max_probs[i]),
                    },
                )

        write_jsonl(path, rows())
        n_abstained = int(np.sum(max_probs < tau))
        summary_rows.append(
            {
                "tau": tau,
                "abstain_action": abstain_action,
                "n_test": int(len(test_cells)),
                "n_abstained": n_abstained,
                "abstention_rate": n_abstained / max(len(test_cells), 1),
                "output": str(path),
            }
        )
        outputs[f"confidence_tau_{tau_token}"] = str(path)
    return outputs, summary_rows


def leaf_crc_threshold_rows(
    probs_crc: np.ndarray,
    labels_crc: np.ndarray,
    alpha_grid: list[float],
) -> list[dict[str, Any]]:
    true_scores = probs_crc[np.arange(len(labels_crc)), labels_crc]
    rows: list[dict[str, Any]] = []
    for alpha in alpha_grid:
        stats = calibrate_threshold_from_true_scores(true_scores, alpha, correction=1)
        rows.append({"alpha": alpha, "n_crc_cal": int(len(labels_crc)), **stats})
    return rows


def run_leaf_crc(
    out_dir: Path,
    probs_test: np.ndarray,
    labels_test: np.ndarray,
    test_cells: list[str],
    class_order: list[str],
    leaf_order: list[str],
    tree: HCRCTree,
    threshold_rows: list[dict[str, Any]],
) -> dict[str, str]:
    outputs: dict[str, str] = {}
    for threshold_row in threshold_rows:
        alpha = float(threshold_row["alpha"])
        threshold = float(threshold_row["score_threshold"])
        lam = float(threshold_row["lambda_hat"])
        leaf_sets = leaf_set_from_scores(probs_test, threshold, leaf_order)
        alpha_token = format_float(alpha)
        path = out_dir / f"leaf_crc_alpha_{alpha_token}.jsonl"

        def rows() -> Iterable[dict[str, Any]]:
            for i, pred in enumerate(leaf_sets):
                true_index = int(labels_test[i])
                yield prediction_record(
                    cell_id=test_cells[i],
                    true_leaf=leaf_order[true_index],
                    true_label=class_order[true_index],
                    prediction_set=pred,
                    tree=tree,
                    method="leaf_crc",
                    alpha=alpha,
                    lambda_hat=lam,
                    extra={"score_threshold": threshold},
                )

        write_jsonl(path, rows())
        outputs[f"leaf_crc_alpha_{alpha_token}"] = str(path)
    return outputs


def compress_leaf_set(tree: HCRCTree, required_leaves: set[str], w: float) -> tuple[list[str], float]:
    if not required_leaves:
        return [], 0.0
    cover_sets = {node: tree.cover_set(node) for node in tree.parent}
    costs: dict[str, float] = {}
    choices: dict[str, str] = {}

    def dp(node_id: str) -> float:
        if node_id in costs:
            return costs[node_id]
        required_here = cover_sets[node_id] & required_leaves
        if not required_here:
            costs[node_id] = 0.0
            choices[node_id] = "skip"
            return 0.0
        include_cost = w + (1.0 - w) * len(cover_sets[node_id])
        children = tree.children.get(node_id, [])
        if not children:
            costs[node_id] = include_cost
            choices[node_id] = "include"
            return include_cost
        split_cost = sum(dp(child) for child in children)
        if include_cost <= split_cost + EPS:
            costs[node_id] = include_cost
            choices[node_id] = "include"
        else:
            costs[node_id] = split_cost
            choices[node_id] = "split"
        return costs[node_id]

    dp(tree.root)
    result: list[str] = []

    def reconstruct(node_id: str) -> None:
        choice = choices[node_id]
        if choice == "skip":
            return
        if choice == "include":
            result.append(node_id)
            return
        for child in tree.children.get(node_id, []):
            reconstruct(child)

    reconstruct(tree.root)
    result = sorted(result, key=lambda node: (tree.depth.get(node, 0), node))
    if not required_leaves <= tree.induced_leaf_set(result):
        raise RuntimeError("HCRC-Compress failed to cover the Leaf-CRC set")
    if not tree.is_antichain(result):
        raise RuntimeError("HCRC-Compress returned a non-antichain")
    return result, float(costs[tree.root])


def sort_compression_nodes(tree: HCRCTree, nodes: Iterable[str]) -> list[str]:
    return sorted(nodes, key=lambda node: (tree.depth.get(node, 0), node))


def validate_compression(tree: HCRCTree, required_leaves: set[str], nodes: Iterable[str], method: str) -> None:
    node_list = list(nodes)
    if not required_leaves <= tree.induced_leaf_set(node_list):
        raise RuntimeError(f"{method} failed to cover the Leaf-CRC set")
    if not tree.is_antichain(node_list):
        raise RuntimeError(f"{method} returned a non-antichain")


def compress_leaf_set_greedy_bottom_up(tree: HCRCTree, required_leaves: set[str], w: float) -> tuple[list[str], float]:
    if not required_leaves:
        return [], 0.0
    selected: set[str] = set(required_leaves)
    nodes_by_depth = sorted(tree.parent, key=lambda node: (tree.depth.get(node, 0), node), reverse=True)
    for node_id in nodes_by_depth:
        if not tree.children.get(node_id):
            continue
        inside = {node for node in selected if node != node_id and tree.is_ancestor(node_id, node)}
        if not inside:
            continue
        candidate = (selected - inside) | {node_id}
        if not tree.is_antichain(candidate):
            continue
        current_cost = tree.summary_complexity(selected, w)
        candidate_cost = tree.summary_complexity(candidate, w)
        if candidate_cost < current_cost - EPS:
            selected = candidate
    result = sort_compression_nodes(tree, selected)
    validate_compression(tree, required_leaves, result, "greedy_bottom_up")
    return result, tree.summary_complexity(result, w)


def compress_leaf_set_greedy_complete_sibling(tree: HCRCTree, required_leaves: set[str], w: float) -> tuple[list[str], float]:
    if not required_leaves:
        return [], 0.0
    selected: set[str] = set(required_leaves)
    nodes_by_depth = sorted(tree.parent, key=lambda node: (tree.depth.get(node, 0), node), reverse=True)
    for node_id in nodes_by_depth:
        children = [child for child in tree.children.get(node_id, []) if tree.cover_set(child)]
        if len(children) < 2:
            continue
        current_covered = tree.induced_leaf_set(selected)
        if not all(tree.cover_set(child) & current_covered for child in children):
            continue
        inside = {node for node in selected if node != node_id and tree.is_ancestor(node_id, node)}
        if len(inside) < 2:
            continue
        candidate = (selected - inside) | {node_id}
        if tree.is_antichain(candidate):
            selected = candidate
    result = sort_compression_nodes(tree, selected)
    validate_compression(tree, required_leaves, result, "greedy_complete_sibling")
    return result, tree.summary_complexity(result, w)


def run_hcrc_compress(
    out_dir: Path,
    runtime_dir: Path,
    dataset_name: str,
    seed: int,
    probs_test: np.ndarray,
    labels_test: np.ndarray,
    test_cells: list[str],
    class_order: list[str],
    leaf_order: list[str],
    tree: HCRCTree,
    threshold_rows: list[dict[str, Any]],
    w_grid: list[float],
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    outputs: dict[str, str] = {}
    runtime_rows: list[dict[str, Any]] = []
    for threshold_row in threshold_rows:
        alpha = float(threshold_row["alpha"])
        threshold = float(threshold_row["score_threshold"])
        lam = float(threshold_row["lambda_hat"])
        leaf_sets = leaf_set_from_scores(probs_test, threshold, leaf_order)
        alpha_token = format_float(alpha)
        for w in w_grid:
            started_at = time.time()
            w_token = format_float(w)
            path = out_dir / f"hcrc_compress_alpha_{alpha_token}_w_{w_token}.jsonl"

            def rows() -> Iterable[dict[str, Any]]:
                for i, leaf_set in enumerate(leaf_sets):
                    true_index = int(labels_test[i])
                    compressed, dp_cost = compress_leaf_set(tree, set(leaf_set), w)
                    yield prediction_record(
                        cell_id=test_cells[i],
                        true_leaf=leaf_order[true_index],
                        true_label=class_order[true_index],
                        prediction_set=compressed,
                        tree=tree,
                        method="hcrc_compress",
                        alpha=alpha,
                        w=w,
                        lambda_hat=lam,
                        extra={
                            "score_threshold": threshold,
                            "leaf_crc_size": len(leaf_set),
                            "dp_objective": dp_cost,
                        },
                    )

            write_jsonl(path, rows())
            elapsed = time.time() - started_at
            runtime_rows.append(
                {
                    "dataset": dataset_name,
                    "seed": seed,
                    "method": "hcrc_compress",
                    "alpha": alpha,
                    "w": w,
                    "n_test": int(len(test_cells)),
                    "n_tree_nodes": int(len(tree.parent)),
                    "n_leaves": int(len(tree.leaves)),
                    "total_seconds": elapsed,
                    "seconds_per_cell": elapsed / max(len(test_cells), 1),
                    "output": str(path),
                }
            )
            outputs[f"hcrc_compress_alpha_{alpha_token}_w_{w_token}"] = str(path)

    runtime_path = runtime_dir / f"hcrc_compress_{dataset_name}_seed_{seed}.csv"
    write_csv(
        runtime_path,
        runtime_rows,
        [
            "dataset",
            "seed",
            "method",
            "alpha",
            "w",
            "n_test",
            "n_tree_nodes",
            "n_leaves",
            "total_seconds",
            "seconds_per_cell",
            "output",
        ],
    )
    outputs["hcrc_compress_runtime"] = str(runtime_path)
    return outputs, runtime_rows


def generate_depth_covers(tree: HCRCTree) -> list[list[str]]:
    max_depth = max(tree.depth.values())
    covers: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()

    def cut_at_depth(depth_limit: int) -> list[str]:
        result: list[str] = []

        def visit(node_id: str) -> None:
            if node_id in tree.leaf_to_index or tree.depth.get(node_id, 0) >= depth_limit:
                result.append(node_id)
                return
            children = tree.children.get(node_id, [])
            if not children:
                result.append(node_id)
                return
            for child in children:
                visit(child)

        visit(tree.root)
        return sorted(result, key=lambda node: (tree.depth.get(node, 0), node))

    for depth_limit in range(max_depth + 2):
        cover = cut_at_depth(depth_limit)
        key = tuple(cover)
        if key not in seen:
            seen.add(key)
            if tree.induced_leaf_set(cover) != set(tree.leaves):
                raise RuntimeError(f"Generated invalid cover at depth {depth_limit}")
            if not tree.is_antichain(cover):
                raise RuntimeError(f"Generated non-antichain cover at depth {depth_limit}")
            covers.append(cover)
    return covers


def aggregate_scores_for_cover(probs: np.ndarray, tree: HCRCTree, cover: list[str], aggregation: str) -> np.ndarray:
    columns: list[np.ndarray] = []
    for node_id in cover:
        indices = tree.cover_indices(node_id)
        values = probs[:, indices]
        if aggregation == "max":
            column = values.max(axis=1)
        elif aggregation == "sum":
            column = values.sum(axis=1)
        elif aggregation == "mean":
            column = values.mean(axis=1)
        else:
            raise ValueError(f"Unknown aggregation: {aggregation}")
        columns.append(np.asarray(column, dtype=np.float32))
    return np.column_stack(columns)


def cover_owner_columns(tree: HCRCTree, cover: list[str]) -> np.ndarray:
    owners = np.full(len(tree.leaves), -1, dtype=np.int64)
    for column, node_id in enumerate(cover):
        for leaf in tree.leaf_covers[node_id]:
            owners[tree.leaf_to_index[leaf]] = column
    if (owners < 0).any():
        raise RuntimeError("Cover does not assign every leaf to one node")
    return owners


def cover_prediction_key(tree: HCRCTree, pred: list[str], w: float, cover_index: int) -> tuple[float, int, int, int]:
    return (
        tree.summary_complexity(pred, w),
        len(pred),
        len(tree.induced_leaf_set(pred)),
        cover_index,
    )


def run_hcrc_cover(
    out_dir: Path,
    metadata_dir: Path,
    runtime_dir: Path,
    dataset_name: str,
    seed: int,
    probs_crc: np.ndarray,
    probs_test: np.ndarray,
    labels_crc: np.ndarray,
    labels_test: np.ndarray,
    test_cells: list[str],
    class_order: list[str],
    leaf_order: list[str],
    tree: HCRCTree,
    alpha_grid: list[float],
    aggregations: list[str],
    cover_w: float,
) -> tuple[dict[str, str], list[dict[str, Any]], list[dict[str, Any]]]:
    covers = generate_depth_covers(tree)
    threshold_rows: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []
    outputs: dict[str, str] = {}
    cover_owner = [cover_owner_columns(tree, cover) for cover in covers]
    cover_sizes = [len(cover) for cover in covers]
    cover_depths = [max(tree.depth.get(node, 0) for node in cover) for cover in covers]

    for aggregation in aggregations:
        cal_scores_by_cover = [
            aggregate_scores_for_cover(probs_crc, tree, cover, aggregation) for cover in covers
        ]
        test_scores_by_cover = [
            aggregate_scores_for_cover(probs_test, tree, cover, aggregation) for cover in covers
        ]
        for alpha in alpha_grid:
            lambdas: list[float] = []
            score_thresholds: list[float] = []
            for m, cover in enumerate(covers):
                owner_cols = cover_owner[m][labels_crc]
                true_scores = cal_scores_by_cover[m][np.arange(len(labels_crc)), owner_cols]
                stats = calibrate_threshold_from_true_scores(true_scores, alpha, correction=len(covers))
                lambdas.append(float(stats["lambda_hat"]))
                score_thresholds.append(float(stats["score_threshold"]))
                threshold_rows.append(
                    {
                        "alpha": alpha,
                        "aggregation": aggregation,
                        "cover_index": m,
                        "n_covers": len(covers),
                        "cover_size": cover_sizes[m],
                        "cover_max_depth": cover_depths[m],
                        "lambda_hat": stats["lambda_hat"],
                        "score_threshold": stats["score_threshold"],
                        "allowed_misses": stats["allowed_misses"],
                        "risk_threshold": stats["risk_threshold"],
                        "calibration_misses": stats["calibration_misses"],
                        "calibration_risk": stats["calibration_risk"],
                        "cover_nodes_json": json.dumps(cover),
                    }
                )

            started_at = time.time()
            alpha_token = format_float(alpha)
            path = out_dir / f"hcrc_cover_alpha_{alpha_token}_agg_{aggregation}.jsonl"

            def rows() -> Iterable[dict[str, Any]]:
                for i in range(len(test_cells)):
                    best_pred: list[str] | None = None
                    best_cover_index = -1
                    best_lambda = 0.0
                    best_threshold = 0.0
                    best_key: tuple[float, int, int, int] | None = None
                    for m, cover in enumerate(covers):
                        selected = [
                            node_id
                            for j, node_id in enumerate(cover)
                            if test_scores_by_cover[m][i, j] >= score_thresholds[m] - EPS
                        ]
                        key = cover_prediction_key(tree, selected, cover_w, m)
                        if best_key is None or key < best_key:
                            best_key = key
                            best_pred = selected
                            best_cover_index = m
                            best_lambda = lambdas[m]
                            best_threshold = score_thresholds[m]
                    if best_pred is None:
                        raise RuntimeError("HCRC-Cover did not produce a candidate prediction")
                    true_index = int(labels_test[i])
                    yield prediction_record(
                        cell_id=test_cells[i],
                        true_leaf=leaf_order[true_index],
                        true_label=class_order[true_index],
                        prediction_set=best_pred,
                        tree=tree,
                        method="hcrc_cover",
                        alpha=alpha,
                        w=cover_w,
                        lambda_hat=best_lambda,
                        aggregation=aggregation,
                        extra={
                            "score_threshold": best_threshold,
                            "cover_index": best_cover_index,
                            "n_covers": len(covers),
                        },
                    )

            write_jsonl(path, rows())
            elapsed = time.time() - started_at
            runtime_rows.append(
                {
                    "dataset": dataset_name,
                    "seed": seed,
                    "method": "hcrc_cover",
                    "alpha": alpha,
                    "aggregation": aggregation,
                    "w": cover_w,
                    "n_test": int(len(test_cells)),
                    "n_tree_nodes": int(len(tree.parent)),
                    "n_leaves": int(len(tree.leaves)),
                    "n_covers": int(len(covers)),
                    "total_seconds": elapsed,
                    "seconds_per_cell": elapsed / max(len(test_cells), 1),
                    "output": str(path),
                }
            )
            outputs[f"hcrc_cover_alpha_{alpha_token}_agg_{aggregation}"] = str(path)

    thresholds_path = metadata_dir / "hcrc_cover_thresholds.csv"
    write_csv(
        thresholds_path,
        threshold_rows,
        [
            "alpha",
            "aggregation",
            "cover_index",
            "n_covers",
            "cover_size",
            "cover_max_depth",
            "lambda_hat",
            "score_threshold",
            "allowed_misses",
            "risk_threshold",
            "calibration_misses",
            "calibration_risk",
            "cover_nodes_json",
        ],
    )
    runtime_path = runtime_dir / f"hcrc_cover_{dataset_name}_seed_{seed}.csv"
    write_csv(
        runtime_path,
        runtime_rows,
        [
            "dataset",
            "seed",
            "method",
            "alpha",
            "aggregation",
            "w",
            "n_test",
            "n_tree_nodes",
            "n_leaves",
            "n_covers",
            "total_seconds",
            "seconds_per_cell",
            "output",
        ],
    )
    outputs["hcrc_cover_thresholds"] = str(thresholds_path)
    outputs["hcrc_cover_runtime"] = str(runtime_path)
    return outputs, threshold_rows, runtime_rows


def handle_popv(
    out_dir: Path,
    metadata_dir: Path,
    popv_input: str | None,
    test_cells: list[str],
) -> dict[str, str]:
    status_path = metadata_dir / "popv_status.json"
    if popv_input:
        source = resolve_project_path(popv_input)
        if source is None or not source.exists():
            raise FileNotFoundError(f"popV input not found: {popv_input}")
        frame = pd.read_csv(source)
        if "cell_id" not in frame.columns:
            raise ValueError("popV input must include a cell_id column")
        missing = sorted(set(test_cells) - set(frame["cell_id"].astype(str)))
        if missing:
            raise ValueError(f"popV input is missing test cells, e.g. {missing[:5]}")
        out_path = out_dir / "popv_test.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, out_path)
        write_json(
            status_path,
            {
                "status": "copied_external_popv_results",
                "source": str(source),
                "output": str(out_path),
                "n_test_cells": len(test_cells),
            },
        )
        return {"popv_test": str(out_path), "popv_status": str(status_path)}

    write_json(
        status_path,
        {
            "status": "not_run",
            "reason": "popV requires an external reference/tool workflow; no --popv-input was provided.",
            "expected_output": str(out_dir / "popv_test.csv"),
            "required_columns": [
                "cell_id",
                "predicted_label",
                "consensus_score",
                "candidate_labels",
                "uncertainty_score",
            ],
            "n_test_cells": len(test_cells),
        },
    )
    return {"popv_status": str(status_path)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Step 8 prediction-set methods.")
    parser.add_argument("--config", default=None, help="Methods config YAML.")
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--score-source", choices=["auto", "calibrated", "raw-softmax"], default=None)
    parser.add_argument("--ontology-tree", default=None)
    parser.add_argument("--metadata-dir", default=None)
    parser.add_argument("--prediction-sets-dir", default=None)
    parser.add_argument("--runtime-dir", default=None)
    parser.add_argument("--logs-dir", default=None)
    parser.add_argument("--method", action="append", default=None)
    parser.add_argument("--alpha", action="append", default=None)
    parser.add_argument("--w", action="append", default=None)
    parser.add_argument("--tau", action="append", default=None)
    parser.add_argument("--aggregation", action="append", default=None)
    parser.add_argument("--cover-w", type=float, default=None)
    parser.add_argument("--abstain-action", choices=["root", "abstain"], default=None)
    parser.add_argument("--popv-input", default=None)
    parser.add_argument("--dataset-version", default="unknown")
    parser.add_argument("--ontology-version", default="unknown")
    parser.add_argument("--strict", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def apply_config_defaults(args: argparse.Namespace) -> argparse.Namespace:
    config: dict[str, Any] = {}
    if args.config:
        config_path = resolve_project_path(args.config)
        if config_path is None:
            raise ValueError(f"Could not resolve config path: {args.config}")
        config = load_yaml(config_path)

    output_cfg = config.get("outputs", {}) or {}
    grid_cfg = config.get("grids", {}) or {}
    baseline_cfg = config.get("confidence_threshold", {}) or {}
    cover_cfg = config.get("hcrc_cover", {}) or {}
    method_cfg = config.get("methods", {}) or {}

    if args.score_source is None:
        args.score_source = config.get("score_source", "auto")
    if args.metadata_dir is None:
        args.metadata_dir = output_cfg.get("metadata_dir", "metadata")
    if args.prediction_sets_dir is None:
        args.prediction_sets_dir = output_cfg.get("prediction_sets_dir", "prediction_sets")
    if args.runtime_dir is None:
        args.runtime_dir = output_cfg.get("runtime_dir", "metrics/runtime")
    if args.logs_dir is None:
        args.logs_dir = output_cfg.get("logs_dir", "logs")
    if args.ontology_tree is None:
        args.ontology_tree = f"ontology/{args.dataset_name}_tree.json"
    if args.method is None:
        args.method = method_cfg.get(
            "default",
            ["top1", "confidence", "leaf_crc", "hcrc_compress", "hcrc_cover", "popv"],
        )
    if args.alpha is None:
        args.alpha = [",".join(str(value) for value in grid_cfg.get("alpha", DEFAULT_ALPHA_GRID))]
    if args.w is None:
        args.w = [",".join(str(value) for value in grid_cfg.get("w", DEFAULT_W_GRID))]
    if args.tau is None:
        args.tau = [",".join(str(value) for value in grid_cfg.get("tau", DEFAULT_TAU_GRID))]
    if args.aggregation is None:
        args.aggregation = [",".join(str(value) for value in grid_cfg.get("aggregation", DEFAULT_AGGREGATIONS))]
    if args.cover_w is None:
        args.cover_w = float(cover_cfg.get("w", 0.5))
    if args.abstain_action is None:
        args.abstain_action = baseline_cfg.get("abstain_action", "root")

    args.methods = parse_str_list(args.method, [])
    if "all" in args.methods:
        args.methods = ["top1", "confidence", "leaf_crc", "hcrc_compress", "hcrc_cover", "popv"]
    args.alpha_grid = parse_float_list(args.alpha, DEFAULT_ALPHA_GRID)
    args.w_grid = parse_float_list(args.w, DEFAULT_W_GRID)
    args.tau_grid = parse_float_list(args.tau, DEFAULT_TAU_GRID)
    args.aggregations = parse_str_list(args.aggregation, DEFAULT_AGGREGATIONS)
    args.metadata_root = resolve_project_path(args.metadata_dir)
    args.prediction_sets_root = resolve_project_path(args.prediction_sets_dir)
    args.runtime_dir = resolve_project_path(args.runtime_dir)
    args.logs_dir = resolve_project_path(args.logs_dir)
    args.ontology_tree_path = resolve_project_path(args.ontology_tree)
    if None in {args.metadata_root, args.prediction_sets_root, args.runtime_dir, args.logs_dir, args.ontology_tree_path}:
        raise ValueError("Could not resolve one or more paths")
    return args


def main() -> int:
    started_at = time.time()
    args = apply_config_defaults(parse_args())
    dataset_name = args.dataset_name
    seed = int(args.seed)
    seed_metadata_dir = args.metadata_root / dataset_name / f"seed_{seed}"
    out_dir = args.prediction_sets_root / dataset_name / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    args.runtime_dir.mkdir(parents=True, exist_ok=True)
    args.logs_dir.mkdir(parents=True, exist_ok=True)

    class_order, leaf_order, labels_by_split, cells_by_split = load_model_metadata(seed_metadata_dir)
    tree = load_tree(args.ontology_tree_path, leaf_order)
    probs_crc, crc_source, crc_path = load_probabilities(
        dataset_name,
        seed,
        args.score_source,
        "crc_cal",
        expected_n=len(labels_by_split["crc_cal"]),
        expected_classes=len(class_order),
    )
    probs_test, test_source, test_path = load_probabilities(
        dataset_name,
        seed,
        args.score_source,
        "test",
        expected_n=len(labels_by_split["test"]),
        expected_classes=len(class_order),
    )
    if crc_source != test_source:
        raise ValueError(f"CRC and test score sources differ: {crc_source} vs {test_source}")

    outputs: dict[str, str] = {}
    threshold_outputs: dict[str, str] = {}
    validation: dict[str, dict[str, int]] = {}
    runtime_rows: list[dict[str, Any]] = []
    cover_threshold_rows: list[dict[str, Any]] = []

    if "top1" in args.methods:
        outputs.update(
            run_top1(
                out_dir,
                probs_test,
                labels_by_split["test"],
                cells_by_split["test"],
                class_order,
                leaf_order,
                tree,
            )
        )

    if "confidence" in args.methods:
        confidence_outputs, confidence_rows = run_confidence(
            out_dir,
            probs_test,
            labels_by_split["test"],
            cells_by_split["test"],
            class_order,
            leaf_order,
            tree,
            args.tau_grid,
            args.abstain_action,
        )
        outputs.update(confidence_outputs)
        confidence_path = seed_metadata_dir / "confidence_thresholds.csv"
        write_csv(
            confidence_path,
            confidence_rows,
            ["tau", "abstain_action", "n_test", "n_abstained", "abstention_rate", "output"],
        )
        threshold_outputs["confidence_thresholds"] = str(confidence_path)

    leaf_threshold_rows: list[dict[str, Any]] = []
    needs_leaf_thresholds = any(method in args.methods for method in ["leaf_crc", "hcrc_compress"])
    if needs_leaf_thresholds:
        leaf_threshold_rows = leaf_crc_threshold_rows(
            probs_crc,
            labels_by_split["crc_cal"],
            args.alpha_grid,
        )
        leaf_threshold_path = seed_metadata_dir / "leaf_crc_thresholds.csv"
        write_csv(
            leaf_threshold_path,
            leaf_threshold_rows,
            [
                "alpha",
                "n_crc_cal",
                "lambda_hat",
                "score_threshold",
                "allowed_misses",
                "risk_threshold",
                "calibration_misses",
                "calibration_risk",
            ],
        )
        threshold_outputs["leaf_crc_thresholds"] = str(leaf_threshold_path)

    if "leaf_crc" in args.methods:
        outputs.update(
            run_leaf_crc(
                out_dir,
                probs_test,
                labels_by_split["test"],
                cells_by_split["test"],
                class_order,
                leaf_order,
                tree,
                leaf_threshold_rows,
            )
        )

    if "hcrc_compress" in args.methods:
        compress_outputs, compress_runtime = run_hcrc_compress(
            out_dir,
            args.runtime_dir,
            dataset_name,
            seed,
            probs_test,
            labels_by_split["test"],
            cells_by_split["test"],
            class_order,
            leaf_order,
            tree,
            leaf_threshold_rows,
            args.w_grid,
        )
        outputs.update(compress_outputs)
        runtime_rows.extend(compress_runtime)

    if "hcrc_cover" in args.methods:
        cover_outputs, cover_threshold_rows, cover_runtime = run_hcrc_cover(
            out_dir,
            seed_metadata_dir,
            args.runtime_dir,
            dataset_name,
            seed,
            probs_crc,
            probs_test,
            labels_by_split["crc_cal"],
            labels_by_split["test"],
            cells_by_split["test"],
            class_order,
            leaf_order,
            tree,
            args.alpha_grid,
            args.aggregations,
            args.cover_w,
        )
        outputs.update(cover_outputs)
        runtime_rows.extend(cover_runtime)
        if "hcrc_cover_thresholds" in cover_outputs:
            threshold_outputs["hcrc_cover_thresholds"] = cover_outputs["hcrc_cover_thresholds"]

    if "popv" in args.methods:
        outputs.update(handle_popv(out_dir, seed_metadata_dir, args.popv_input, cells_by_split["test"]))

    for key, value in outputs.items():
        path = Path(value)
        if path.suffix == ".jsonl":
            validation[key] = validate_prediction_sets(tree, path)

    invalid_outputs = {
        key: stats
        for key, stats in validation.items()
        if stats["n_invalid_antichain"] or stats["n_missing_node"]
    }
    if invalid_outputs and args.strict:
        raise RuntimeError(f"Invalid prediction-set outputs: {invalid_outputs}")

    run_log = args.logs_dir / f"methods_{dataset_name}_seed_{seed}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    payload = {
        "dataset_name": dataset_name,
        "seed": seed,
        "dataset_version": args.dataset_version,
        "ontology_version": args.ontology_version,
        "methods": args.methods,
        "score_source": crc_source,
        "crc_cal_score_path": str(crc_path),
        "test_score_path": str(test_path),
        "ontology_tree": str(args.ontology_tree_path),
        "metadata_dir": str(seed_metadata_dir),
        "prediction_sets_dir": str(out_dir),
        "outputs": {**outputs, **threshold_outputs},
        "alpha_grid": args.alpha_grid,
        "w_grid": args.w_grid,
        "tau_grid": args.tau_grid,
        "aggregations": args.aggregations,
        "cover_w": args.cover_w,
        "n_crc_cal": int(len(labels_by_split["crc_cal"])),
        "n_test": int(len(labels_by_split["test"])),
        "n_classes": int(len(class_order)),
        "n_tree_nodes": int(len(tree.parent)),
        "prediction_validation": validation,
        "runtime_rows": runtime_rows,
        "n_hcrc_cover_threshold_rows": len(cover_threshold_rows),
        "runtime_seconds": time.time() - started_at,
        "peak_memory_gb": max_rss_gb(),
        "software": software_versions(),
    }
    write_json(run_log, payload)

    print(f"Ran Step 8 methods for {dataset_name} seed {seed}")
    print(f"score_source: {crc_source}")
    print(f"methods: {','.join(args.methods)}")
    print(f"prediction_sets_dir: {out_dir}")
    print(f"run_log: {run_log}")
    if invalid_outputs:
        print(f"invalid_outputs: {invalid_outputs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
