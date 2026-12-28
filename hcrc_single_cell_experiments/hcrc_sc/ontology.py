"""Ontology construction for HCRC single-cell experiments."""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import pickle
import platform
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

import anndata as ad
import pandas as pd

from .utils import load_yaml, max_rss_gb, package_root, resolve_project_path, write_json


EXPERIMENT_ROOT = package_root()
DEFAULT_ROOT_ID = "CL:0000000"
DEFAULT_HIERARCHY_COLUMNS = ["ann_level_1", "ann_level_2", "ann_level_3", "ann_level_4", "ann_level_5"]


@dataclass
class OboTerm:
    term_id: str
    name: str = ""
    namespace: str = ""
    is_a: list[str] = field(default_factory=list)
    alt_ids: list[str] = field(default_factory=list)
    replaced_by: list[str] = field(default_factory=list)
    is_obsolete: bool = False


@dataclass
class CellOntology:
    terms: dict[str, OboTerm]
    alt_id_to_id: dict[str, str]
    data_version: str = "unknown"

    def canonical_id(self, term_id: str) -> str:
        candidate = self.alt_id_to_id.get(term_id, term_id)
        seen: set[str] = set()
        while candidate not in seen:
            seen.add(candidate)
            term = self.terms.get(candidate)
            if term is None or not term.is_obsolete or not term.replaced_by:
                return candidate
            candidate = self.alt_id_to_id.get(term.replaced_by[0], term.replaced_by[0])
        return candidate

    def term(self, term_id: str) -> OboTerm | None:
        return self.terms.get(self.canonical_id(term_id))

    def name(self, term_id: str) -> str:
        term = self.term(term_id)
        return term.name if term else ""

    def parents(self, term_id: str) -> list[str]:
        term = self.term(term_id)
        if term is None:
            return []
        return [self.canonical_id(parent) for parent in term.is_a if self.canonical_id(parent) in self.terms]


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
        "pandas": package_version("pandas"),
    }


def parse_obo(path: Path) -> CellOntology:
    terms: dict[str, OboTerm] = {}
    alt_id_to_id: dict[str, str] = {}
    data_version = "unknown"
    current: dict[str, Any] | None = None

    def finish_term(raw: dict[str, Any] | None) -> None:
        if not raw or "id" not in raw:
            return
        term = OboTerm(
            term_id=raw["id"],
            name=raw.get("name", ""),
            namespace=raw.get("namespace", ""),
            is_a=raw.get("is_a", []),
            alt_ids=raw.get("alt_id", []),
            replaced_by=raw.get("replaced_by", []),
            is_obsolete=raw.get("is_obsolete", "false") == "true",
        )
        terms[term.term_id] = term
        for alt_id in term.alt_ids:
            alt_id_to_id[alt_id] = term.term_id

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            if not line:
                continue
            if line == "[Term]":
                finish_term(current)
                current = {}
                continue
            if line.startswith("["):
                finish_term(current)
                current = None
                continue
            if current is None:
                if line.startswith("data-version:"):
                    data_version = line.split(":", 1)[1].strip()
                continue

            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            value = value.strip()
            if key == "is_a":
                parent = value.split("!", 1)[0].split("{", 1)[0].strip()
                current.setdefault("is_a", []).append(parent)
            elif key == "alt_id":
                current.setdefault("alt_id", []).append(value)
            elif key == "replaced_by":
                current.setdefault("replaced_by", []).append(value)
            elif key in {"id", "name", "namespace", "is_obsolete"}:
                current[key] = value
    finish_term(current)
    return CellOntology(terms=terms, alt_id_to_id=alt_id_to_id, data_version=data_version)


def clean_str(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def mode_nonempty(series: pd.Series) -> str:
    values = [clean_str(v) for v in series.tolist()]
    values = [v for v in values if v and v.lower() not in {"nan", "none", "unknown"}]
    if not values:
        return ""
    return pd.Series(values).mode(dropna=True).iloc[0]


def leaf_node_id(label: str) -> str:
    return "leaf:" + quote(label, safe="")


def read_obs_table(adata_path: Path) -> pd.DataFrame:
    adata = ad.read_h5ad(adata_path, backed="r")
    obs = adata.obs.copy()
    adata.file.close()
    return obs


def make_label_mapping(
    obs: pd.DataFrame,
    label_col: str,
    ontology_col: str,
    ontology: CellOntology,
    source: str,
) -> pd.DataFrame:
    if label_col not in obs.columns:
        raise KeyError(f"label column not found: {label_col}")
    if ontology_col not in obs.columns:
        raise KeyError(f"ontology column not found: {ontology_col}")

    rows: list[dict[str, str]] = []
    for label, group in obs.groupby(label_col, observed=True, sort=True):
        label = clean_str(label)
        if not label or label.lower() in {"nan", "none", "unknown"}:
            continue
        raw_cl = mode_nonempty(group[ontology_col])
        cl_id = ontology.canonical_id(raw_cl) if raw_cl else ""
        rows.append(
            {
                "cell_type_harmonized": label,
                "cell_ontology_id": cl_id,
                "cell_ontology_name": ontology.name(cl_id),
                "source": source,
                "manual_review_status": "auto_from_anndata",
            }
        )
    return pd.DataFrame(rows).sort_values("cell_type_harmonized")


def read_label_mapping(path: Path) -> pd.DataFrame:
    required = [
        "cell_type_harmonized",
        "cell_ontology_id",
        "cell_ontology_name",
        "source",
        "manual_review_status",
    ]
    try:
        mapping = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=required)
    missing = [col for col in required if col not in mapping.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    return mapping[required]


def write_label_mapping(mapping: pd.DataFrame, dataset_path: Path, global_path: Path | None) -> None:
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_tmp = dataset_path.with_suffix(dataset_path.suffix + ".tmp")
    mapping.to_csv(dataset_tmp, sep="\t", index=False)
    dataset_tmp.replace(dataset_path)
    if global_path is not None:
        global_path.parent.mkdir(parents=True, exist_ok=True)
        if global_path.exists():
            existing = read_label_mapping(global_path)
            replaced_labels = set(mapping["cell_type_harmonized"].astype(str))
            existing = existing[~existing["cell_type_harmonized"].astype(str).isin(replaced_labels)]
            combined = pd.concat([existing, mapping], ignore_index=True)
            combined = combined.sort_values(["cell_type_harmonized", "source"])
        else:
            combined = mapping
        global_tmp = global_path.with_suffix(global_path.suffix + ".tmp")
        combined.to_csv(global_tmp, sep="\t", index=False)
        global_tmp.replace(global_path)


def ontology_distance_to_root(ontology: CellOntology, root_id: str) -> dict[str, int]:
    root_id = ontology.canonical_id(root_id)
    memo: dict[str, int] = {root_id: 0}
    visiting: set[str] = set()
    inf = 10**9

    def dist(term_id: str) -> int:
        term_id = ontology.canonical_id(term_id)
        if term_id in memo:
            return memo[term_id]
        if term_id in visiting:
            return inf
        visiting.add(term_id)
        parents = ontology.parents(term_id)
        parent_dists = [dist(parent) for parent in parents]
        visiting.remove(term_id)
        best = min(parent_dists) + 1 if parent_dists else inf
        memo[term_id] = best
        return best

    for term_id in ontology.terms:
        dist(term_id)
    return memo


def ancestors_on_is_a_paths(
    ontology: CellOntology,
    term_id: str,
    root_id: str,
    distance_to_root: dict[str, int],
) -> set[str]:
    root_id = ontology.canonical_id(root_id)
    term_id = ontology.canonical_id(term_id)
    if term_id not in ontology.terms or distance_to_root.get(term_id, 10**9) >= 10**9:
        return set()

    memo: dict[str, set[str]] = {}

    def collect(node_id: str) -> set[str]:
        if node_id in memo:
            return memo[node_id]
        if node_id == root_id:
            memo[node_id] = {root_id}
            return memo[node_id]
        result = {node_id}
        for parent in ontology.parents(node_id):
            if distance_to_root.get(parent, 10**9) < 10**9:
                result |= collect(parent)
        memo[node_id] = result
        return result

    return collect(term_id)


def hierarchy_name_set(obs: pd.DataFrame, hierarchy_columns: list[str]) -> set[str]:
    names: set[str] = set()
    for column in hierarchy_columns:
        if column not in obs.columns:
            continue
        for value in obs[column].dropna().astype(str).unique():
            cleaned = value.strip().lower()
            if cleaned and cleaned not in {"nan", "none", "unknown"}:
                names.add(cleaned)
    return names


def choose_tree_parent(
    ontology: CellOntology,
    term_id: str,
    relevant_terms: set[str],
    distance_to_root: dict[str, int],
    hierarchy_names: set[str],
) -> str:
    candidates = [parent for parent in ontology.parents(term_id) if parent in relevant_terms]
    candidates = [parent for parent in candidates if distance_to_root.get(parent, 10**9) < 10**9]
    if not candidates:
        raise ValueError(f"No tree parent found for ontology term {term_id}")

    def sort_key(parent: str) -> tuple[int, int, str]:
        name = ontology.name(parent).strip().lower()
        hierarchy_penalty = 0 if name in hierarchy_names else 1
        return (distance_to_root.get(parent, 10**9), hierarchy_penalty, parent)

    return sorted(candidates, key=sort_key)[0]


def choose_global_tree_parent(
    ontology: CellOntology,
    term_id: str,
    distance_to_root: dict[str, int],
    hierarchy_names: set[str],
) -> str:
    candidates = [parent for parent in ontology.parents(term_id) if distance_to_root.get(parent, 10**9) < 10**9]
    if not candidates:
        raise ValueError(f"No root-reaching is_a parent found for ontology term {term_id}")

    def sort_key(parent: str) -> tuple[int, int, str]:
        name = ontology.name(parent).strip().lower()
        hierarchy_penalty = 0 if name in hierarchy_names else 1
        return (distance_to_root.get(parent, 10**9), hierarchy_penalty, parent)

    return sorted(candidates, key=sort_key)[0]


def retained_labels(obs: pd.DataFrame, label_col: str) -> list[str]:
    labels = sorted(
        {
            clean_str(value)
            for value in obs[label_col].tolist()
            if clean_str(value) and clean_str(value).lower() not in {"nan", "none", "unknown"}
        }
    )
    return labels


def validate_mapping_for_labels(
    labels: list[str],
    mapping: pd.DataFrame,
    ontology: CellOntology,
) -> tuple[dict[str, str], list[str]]:
    by_label: dict[str, str] = {}
    errors: list[str] = []
    for label in labels:
        rows = mapping[mapping["cell_type_harmonized"] == label]
        if rows.empty:
            errors.append(f"missing label_to_cl mapping for label: {label}")
            continue
        cl_id = ontology.canonical_id(clean_str(rows.iloc[0]["cell_ontology_id"]))
        term = ontology.term(cl_id)
        if not cl_id:
            errors.append(f"empty Cell Ontology ID for label: {label}")
        elif term is None:
            errors.append(f"Cell Ontology ID not found in OBO for label {label}: {cl_id}")
        elif term.is_obsolete:
            errors.append(f"obsolete Cell Ontology ID for label {label}: {cl_id}")
        else:
            by_label[label] = cl_id
    return by_label, errors


def build_tree(
    obs: pd.DataFrame,
    labels_to_cl: dict[str, str],
    ontology: CellOntology,
    root_id: str,
    hierarchy_columns: list[str],
) -> dict[str, Any]:
    root_id = ontology.canonical_id(root_id)
    if root_id not in ontology.terms:
        raise ValueError(f"root_id not found in OBO: {root_id}")

    distance_to_root = ontology_distance_to_root(ontology, root_id)
    hierarchy_names = hierarchy_name_set(obs, hierarchy_columns)

    relevant_terms: set[str] = {root_id}
    selected_parent: dict[str, str] = {}
    term_errors: list[str] = []
    for label, cl_id in labels_to_cl.items():
        if cl_id not in ontology.terms or distance_to_root.get(cl_id, 10**9) >= 10**9:
            term_errors.append(f"No is_a path from {cl_id} ({label}) to root {root_id}")
            continue
        current = cl_id
        relevant_terms.add(current)
        while current != root_id:
            parent_id = choose_global_tree_parent(ontology, current, distance_to_root, hierarchy_names)
            if current in selected_parent and selected_parent[current] != parent_id:
                term_errors.append(
                    f"Conflicting selected parents for {current}: {selected_parent[current]} vs {parent_id}"
                )
                break
            selected_parent[current] = parent_id
            relevant_terms.add(parent_id)
            current = parent_id
    if term_errors:
        raise ValueError("\n".join(term_errors))

    parent: dict[str, str | None] = {root_id: None}
    children: dict[str, list[str]] = defaultdict(list)
    edges: list[dict[str, str]] = []

    for term_id in sorted(relevant_terms):
        if term_id == root_id:
            continue
        parent_id = selected_parent.get(term_id)
        if parent_id is None:
            parent_id = choose_tree_parent(ontology, term_id, relevant_terms, distance_to_root, hierarchy_names)
        parent[term_id] = parent_id
        children[parent_id].append(term_id)
        edges.append(
            {
                "parent_id": parent_id,
                "child_id": term_id,
                "relation": "is_a_tree_parent",
                "parent_name": ontology.name(parent_id),
                "child_name": ontology.name(term_id),
            }
        )

    label_counts = obs.groupby("cell_type_harmonized", observed=True).size().to_dict()
    leaf_nodes: list[str] = []
    for label, cl_id in sorted(labels_to_cl.items()):
        leaf_id = leaf_node_id(label)
        if leaf_id in parent:
            raise ValueError(f"duplicate leaf node id generated for label: {label}")
        parent[leaf_id] = cl_id
        children[cl_id].append(leaf_id)
        leaf_nodes.append(leaf_id)
        edges.append(
            {
                "parent_id": cl_id,
                "child_id": leaf_id,
                "relation": "dataset_leaf",
                "parent_name": ontology.name(cl_id),
                "child_name": label,
            }
        )

    for node_id in list(parent):
        children.setdefault(node_id, [])
    for node_id in children:
        children[node_id] = sorted(children[node_id])

    depths = compute_depths(parent, root_id)
    leaf_covers = compute_leaf_covers(root_id, children, set(leaf_nodes))
    descendant_cell_counts = {}
    for node_id, cover in leaf_covers.items():
        descendant_cell_counts[node_id] = int(
            sum(label_counts.get(node_label_from_leaf_id(leaf_id), 0) for leaf_id in cover)
        )

    nodes: list[dict[str, Any]] = []
    for term_id in sorted(relevant_terms):
        nodes.append(
            {
                "node_id": term_id,
                "node_name": ontology.name(term_id),
                "node_type": "ontology",
                "cell_type_harmonized": "",
                "cell_ontology_id": term_id,
                "depth": depths[term_id],
                "is_leaf": False,
                "n_descendant_leaves": len(leaf_covers[term_id]),
                "n_cells": descendant_cell_counts[term_id],
            }
        )
    for label, cl_id in sorted(labels_to_cl.items()):
        leaf_id = leaf_node_id(label)
        nodes.append(
            {
                "node_id": leaf_id,
                "node_name": label,
                "node_type": "dataset_leaf",
                "cell_type_harmonized": label,
                "cell_ontology_id": cl_id,
                "depth": depths[leaf_id],
                "is_leaf": True,
                "n_descendant_leaves": 1,
                "n_cells": int(label_counts.get(label, 0)),
            }
        )

    return {
        "root": root_id,
        "parent": parent,
        "children": dict(children),
        "leaves": leaf_nodes,
        "nodes": nodes,
        "edges": edges,
        "leaf_covers": leaf_covers,
    }


def node_label_from_leaf_id(leaf_id: str) -> str:
    if not leaf_id.startswith("leaf:"):
        return leaf_id
    from urllib.parse import unquote

    return unquote(leaf_id.split(":", 1)[1])


def compute_depths(parent: dict[str, str | None], root_id: str) -> dict[str, int]:
    depths: dict[str, int] = {root_id: 0}

    def depth(node_id: str) -> int:
        if node_id in depths:
            return depths[node_id]
        parent_id = parent[node_id]
        if parent_id is None:
            raise ValueError(f"non-root node has no parent: {node_id}")
        depths[node_id] = depth(parent_id) + 1
        return depths[node_id]

    for node_id in parent:
        depth(node_id)
    return depths


def compute_leaf_covers(
    root_id: str,
    children: dict[str, list[str]],
    leaf_nodes: set[str],
) -> dict[str, list[str]]:
    covers: dict[str, list[str]] = {}

    def cover(node_id: str) -> list[str]:
        if node_id in covers:
            return covers[node_id]
        if node_id in leaf_nodes:
            covers[node_id] = [node_id]
            return covers[node_id]
        result: list[str] = []
        for child in children.get(node_id, []):
            result.extend(cover(child))
        covers[node_id] = sorted(set(result))
        return covers[node_id]

    cover(root_id)
    return covers


def is_ancestor(parent: dict[str, str | None], u: str, v: str) -> bool:
    cursor = v
    while cursor is not None:
        if cursor == u:
            return True
        cursor = parent[cursor]
    return False


def qc_tree(
    dataset_name: str,
    labels: list[str],
    tree: dict[str, Any],
) -> tuple[list[str], list[str]]:
    parent = tree["parent"]
    children = tree["children"]
    leaves = set(tree["leaves"])
    leaf_covers = tree["leaf_covers"]
    root = tree["root"]
    errors: list[str] = []
    warnings: list[str] = []

    expected_leaf_ids = {leaf_node_id(label) for label in labels}
    if expected_leaf_ids != leaves:
        errors.append(
            f"dataset leaves do not match retained labels: missing={sorted(expected_leaf_ids - leaves)}, extra={sorted(leaves - expected_leaf_ids)}"
        )

    for leaf_id in leaves:
        seen: set[str] = set()
        cursor = leaf_id
        while cursor is not None:
            if cursor in seen:
                errors.append(f"cycle detected on path for leaf {leaf_id}")
                break
            seen.add(cursor)
            cursor = parent.get(cursor)
        if root not in seen:
            errors.append(f"leaf {leaf_id} does not have a path to root {root}")

    for node_id, node_children in children.items():
        if node_id not in leaves and not leaf_covers.get(node_id):
            errors.append(f"internal node has empty leaf cover: {node_id}")
        if node_id in leaves and node_children:
            errors.append(f"leaf node has children: {node_id}")

    for node_id, cover in leaf_covers.items():
        if not cover:
            errors.append(f"empty leaf cover: {node_id}")

    # Tree-specific antichain sanity: no pair of leaves can be ancestor/descendant.
    leaf_list = sorted(leaves)
    for i, left in enumerate(leaf_list):
        for right in leaf_list[i + 1 :]:
            if is_ancestor(parent, left, right) or is_ancestor(parent, right, left):
                errors.append(f"leaf ancestor/descendant duplicate: {left}, {right}")

    if len(leaves) < len(labels):
        warnings.append(f"{dataset_name}: fewer leaves than labels; check duplicate labels")
    return errors, warnings


def write_nodes(nodes: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "node_id",
        "node_name",
        "node_type",
        "cell_type_harmonized",
        "cell_ontology_id",
        "depth",
        "is_leaf",
        "n_descendant_leaves",
        "n_cells",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in nodes:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def write_edges(edges: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["parent_id", "child_id", "relation", "parent_name", "child_name"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in edges:
            writer.writerow(row)


def json_safe_tree(tree: dict[str, Any], ontology: CellOntology, dataset_name: str, args: argparse.Namespace) -> dict[str, Any]:
    return {
        "dataset_name": dataset_name,
        "root": tree["root"],
        "root_name": ontology.name(tree["root"]),
        "leaves": tree["leaves"],
        "parent": tree["parent"],
        "children": tree["children"],
        "nodes": tree["nodes"],
        "edges": tree["edges"],
        "leaf_covers": tree["leaf_covers"],
        "metadata": {
            "obo_data_version": ontology.data_version,
            "label_column": args.label_col,
            "ontology_column": args.ontology_col,
            "hierarchy_columns": args.hierarchy_column,
            "leaf_node_policy": "dataset_leaf_child_under_mapped_cell_ontology_term",
        },
    }


def write_qc_report(
    path: Path,
    dataset_name: str,
    tree: dict[str, Any],
    mapping: pd.DataFrame,
    errors: list[str],
    warnings: list[str],
    ontology: CellOntology,
    runtime_seconds: float,
    outputs: dict[str, str],
) -> None:
    lines = [
        f"Ontology QC report for {dataset_name}",
        f"status: {'FAIL' if errors else 'PASS'}",
        f"obo_data_version: {ontology.data_version}",
        f"n_mapping_rows: {len(mapping)}",
        f"n_nodes: {len(tree['nodes'])}",
        f"n_edges: {len(tree['edges'])}",
        f"n_dataset_leaves: {len(tree['leaves'])}",
        f"root: {tree['root']} ({ontology.name(tree['root'])})",
        f"runtime_seconds: {runtime_seconds:.3f}",
        f"peak_memory_gb: {max_rss_gb():.3f}",
        "",
        "outputs:",
    ]
    lines.extend(f"  {key}: {value}" for key, value in sorted(outputs.items()))
    lines.append("")
    lines.append("checks:")
    lines.append("  every retained cell type is represented as a dataset leaf")
    lines.append("  every leaf has exactly one parent path to root")
    lines.append("  every internal node has a non-empty descendant leaf cover")
    lines.append("  leaf covers are non-empty")
    lines.append("  dataset leaves are mutually non-ancestral")
    lines.append("")
    lines.append("warnings:")
    lines.extend([f"  - {warning}" for warning in warnings] or ["  none"])
    lines.append("")
    lines.append("errors:")
    lines.extend([f"  - {error}" for error in errors] or ["  none"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a dataset-specific Cell Ontology tree.")
    parser.add_argument("--config", default=None, help="Ontology config YAML.")
    parser.add_argument("--adata", required=True, help="Processed AnnData file with standardized obs fields.")
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--obo", default="ontology/cl.obo")
    parser.add_argument("--output-dir", default="ontology")
    parser.add_argument("--logs-dir", default="logs")
    parser.add_argument("--label-col", default="cell_type_harmonized")
    parser.add_argument("--ontology-col", default="cell_ontology_id")
    parser.add_argument("--root-id", default=DEFAULT_ROOT_ID)
    parser.add_argument(
        "--hierarchy-column",
        action="append",
        default=None,
        help="Dataset hierarchy column used for tie-breaking. May be repeated.",
    )
    parser.add_argument("--label-map", default=None, help="Existing label_to_cl TSV to use.")
    parser.add_argument(
        "--write-global-label-map",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write ontology/label_to_cl.tsv if it does not already exist.",
    )
    parser.add_argument("--strict", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def apply_config_defaults(args: argparse.Namespace) -> argparse.Namespace:
    if not args.config:
        return args
    config_path = resolve_project_path(args.config)
    if config_path is None:
        return args
    config = load_yaml(config_path)
    ontology_cfg = config.get("cell_ontology", {}) or {}
    column_cfg = config.get("default_columns", {}) or {}
    output_cfg = config.get("outputs", {}) or {}

    if args.obo == "ontology/cl.obo":
        args.obo = ontology_cfg.get("obo_path", args.obo)
    if args.root_id == DEFAULT_ROOT_ID:
        args.root_id = ontology_cfg.get("selected_root_id", args.root_id)
    if args.label_col == "cell_type_harmonized":
        args.label_col = column_cfg.get("label_col", args.label_col)
    if args.ontology_col == "cell_ontology_id":
        args.ontology_col = column_cfg.get("ontology_col", args.ontology_col)
    if args.hierarchy_column is None:
        args.hierarchy_column = column_cfg.get("hierarchy_columns", DEFAULT_HIERARCHY_COLUMNS)
    if args.output_dir == "ontology":
        tree_template = output_cfg.get("tree", "ontology/{dataset}_tree.json")
        args.output_dir = str(Path(tree_template).parent)
    if args.logs_dir == "logs":
        qc_template = output_cfg.get("qc", "logs/ontology_qc_{dataset}.txt")
        args.logs_dir = str(Path(qc_template).parent)
    return args


def main() -> int:
    started_at = time.time()
    args = apply_config_defaults(parse_args())
    adata_path = resolve_project_path(args.adata)
    obo_path = resolve_project_path(args.obo)
    output_dir = resolve_project_path(args.output_dir)
    logs_dir = resolve_project_path(args.logs_dir)
    if adata_path is None or obo_path is None or output_dir is None or logs_dir is None:
        raise ValueError("Could not resolve one or more paths")
    if not adata_path.exists():
        raise FileNotFoundError(f"AnnData file not found: {adata_path}")
    if not obo_path.exists():
        raise FileNotFoundError(f"OBO file not found: {obo_path}")

    dataset_name = args.dataset_name or adata_path.name.removesuffix(".h5ad")
    args.hierarchy_column = args.hierarchy_column or DEFAULT_HIERARCHY_COLUMNS

    ontology = parse_obo(obo_path)
    obs = read_obs_table(adata_path)
    labels = retained_labels(obs, args.label_col)

    dataset_label_map_path = output_dir / f"{dataset_name}_label_to_cl.tsv"
    global_label_map_path = output_dir / "label_to_cl.tsv" if args.write_global_label_map else None
    if args.label_map:
        mapping = read_label_mapping(resolve_project_path(args.label_map))
    else:
        mapping = make_label_mapping(
            obs,
            label_col=args.label_col,
            ontology_col=args.ontology_col,
            ontology=ontology,
            source=f"{adata_path.name}:{args.label_col},{args.ontology_col}",
        )
        write_label_mapping(mapping, dataset_label_map_path, global_label_map_path)

    labels_to_cl, mapping_errors = validate_mapping_for_labels(labels, mapping, ontology)
    if mapping_errors:
        raise ValueError("\n".join(mapping_errors))

    tree = build_tree(
        obs=obs,
        labels_to_cl=labels_to_cl,
        ontology=ontology,
        root_id=args.root_id,
        hierarchy_columns=args.hierarchy_column,
    )
    errors, warnings = qc_tree(dataset_name, labels, tree)

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "nodes": str(output_dir / f"{dataset_name}_nodes.tsv"),
        "edges": str(output_dir / f"{dataset_name}_edges.tsv"),
        "leaf_covers": str(output_dir / f"{dataset_name}_leaf_covers.pkl"),
        "tree": str(output_dir / f"{dataset_name}_tree.json"),
        "label_to_cl": str(dataset_label_map_path if not args.label_map else resolve_project_path(args.label_map)),
        "qc": str(logs_dir / f"ontology_qc_{dataset_name}.txt"),
    }
    write_nodes(tree["nodes"], Path(outputs["nodes"]))
    write_edges(tree["edges"], Path(outputs["edges"]))
    with Path(outputs["leaf_covers"]).open("wb") as handle:
        pickle.dump(tree["leaf_covers"], handle)
    write_json(Path(outputs["tree"]), json_safe_tree(tree, ontology, dataset_name, args))

    runtime_seconds = time.time() - started_at
    write_qc_report(
        Path(outputs["qc"]),
        dataset_name=dataset_name,
        tree=tree,
        mapping=mapping,
        errors=errors,
        warnings=warnings,
        ontology=ontology,
        runtime_seconds=runtime_seconds,
        outputs=outputs,
    )

    run_log = logs_dir / f"ontology_{dataset_name}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    write_json(
        run_log,
        {
            "dataset_name": dataset_name,
            "adata": str(adata_path),
            "obo": str(obo_path),
            "obo_data_version": ontology.data_version,
            "outputs": outputs,
            "n_nodes": len(tree["nodes"]),
            "n_edges": len(tree["edges"]),
            "n_leaves": len(tree["leaves"]),
            "qc_errors": errors,
            "qc_warnings": warnings,
            "runtime_seconds": runtime_seconds,
            "peak_memory_gb": max_rss_gb(),
            "software": software_versions(),
        },
    )

    print(f"Built ontology tree for {dataset_name}")
    print(f"OBO version: {ontology.data_version}")
    print(f"Nodes: {len(tree['nodes'])}")
    print(f"Edges: {len(tree['edges'])}")
    print(f"Dataset leaves: {len(tree['leaves'])}")
    print(f"QC: {'FAIL' if errors else 'PASS'}")
    for key, value in outputs.items():
        print(f"{key}: {value}")
    print(f"run_log: {run_log}")

    if errors and args.strict:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
