"""Train, calibration, and test split construction for HCRC experiments."""
from __future__ import annotations

import argparse
import importlib.metadata
import platform
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import quote

import anndata as ad
import numpy as np
import pandas as pd

from .utils import load_yaml, max_rss_gb, package_root, resolve_project_path, write_json


EXPERIMENT_ROOT = package_root()
SPLIT_NAMES = ["train", "temp_cal", "crc_cal", "test"]
MAIN_PROPORTIONS = {"train": 0.60, "temp_cal": 0.10, "crc_cal": 0.15, "test": 0.15}
REFERENCE_SHIFT_PROPORTIONS = {"train": 0.60, "temp_cal": 0.10, "crc_cal": 0.15}
TARGET_REFERENCE_PROPORTIONS = {"train": 0.60, "temp_cal": 0.10}
DEFAULT_SEEDS = list(range(10))
MISSING_TOKENS = {"", "na", "n/a", "nan", "none", "null", "unknown", "unavailable"}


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
    }


def clean_str(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def clean_series(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna("").astype(str).str.strip()


def is_missing(value: Any) -> bool:
    return clean_str(value).lower() in MISSING_TOKENS


def mode_string(series: pd.Series) -> str:
    values = [clean_str(value) for value in series.tolist()]
    values = [value for value in values if value.lower() not in MISSING_TOKENS]
    if not values:
        return ""
    counts = pd.Series(values).value_counts(sort=False)
    best_count = counts.max()
    return sorted(counts[counts == best_count].index.astype(str))[0]


def safe_token(value: str) -> str:
    value = clean_str(value)
    if not value:
        return "missing"
    token = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")
    if token:
        return token[:160]
    return quote(value, safe="")[:160] or "value"


def parse_proportions(raw: dict[str, Any] | None, defaults: dict[str, float]) -> dict[str, float]:
    values = dict(defaults)
    if raw:
        values.update({str(key): float(value) for key, value in raw.items()})
    if any(value < 0 for value in values.values()):
        raise ValueError(f"Split proportions must be non-negative: {values}")
    total = sum(values.values())
    if total <= 0:
        raise ValueError("At least one split proportion must be positive")
    return values


def normalize_proportions(proportions: dict[str, float], split_names: list[str]) -> np.ndarray:
    weights = np.asarray([float(proportions.get(name, 0.0)) for name in split_names], dtype=float)
    if (weights < 0).any() or weights.sum() <= 0:
        raise ValueError(f"Invalid proportions for {split_names}: {proportions}")
    return weights / weights.sum()


def read_obs(adata_path: Path, cell_id_col: str) -> pd.DataFrame:
    adata = ad.read_h5ad(adata_path, backed="r")
    obs = adata.obs.copy()
    adata.file.close()
    if cell_id_col not in obs.columns:
        obs[cell_id_col] = obs.index.astype(str)
    for column in obs.columns:
        if isinstance(obs[column].dtype, pd.CategoricalDtype) or pd.api.types.is_object_dtype(obs[column]):
            obs[column] = clean_series(obs[column])
    return obs


def require_columns(obs: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in obs.columns]
    if missing:
        raise KeyError(f"AnnData obs is missing required split columns: {missing}")


def validate_cell_ids(obs: pd.DataFrame, cell_id_col: str) -> None:
    cell_ids = clean_series(obs[cell_id_col])
    if cell_ids.isin(MISSING_TOKENS).any():
        n_missing = int(cell_ids.isin(MISSING_TOKENS).sum())
        raise ValueError(f"{cell_id_col} contains {n_missing} missing values")
    duplicates = cell_ids[cell_ids.duplicated()].unique()
    if len(duplicates) > 0:
        preview = ", ".join(map(str, duplicates[:5]))
        raise ValueError(f"{cell_id_col} must be unique; duplicated examples: {preview}")


def donor_table(
    obs: pd.DataFrame,
    donor_col: str,
    label_col: str,
    lineage_col: str,
    disease_col: str,
    study_col: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for donor_id, group in obs.groupby(donor_col, observed=True, sort=True):
        donor = clean_str(donor_id)
        if is_missing(donor):
            raise ValueError("Cannot create donor-blocked splits with missing donor_id values")
        lineage = mode_string(group[lineage_col]) if lineage_col in group else ""
        if not lineage:
            lineage = mode_string(group[label_col]) if label_col in group else "unknown_lineage"
        disease = mode_string(group[disease_col]) if disease_col in group else ""
        if not disease:
            disease = "unknown_disease"
        rows.append(
            {
                "donor_id": donor,
                "n_cells": int(len(group)),
                "study_id": mode_string(group[study_col]) if study_col in group else "",
                "lineage": lineage,
                "disease_status": disease,
                "stratum": f"{lineage} | {disease}",
            }
        )
    if not rows:
        raise ValueError("No donors available for splitting")
    return pd.DataFrame(rows)


def move_smallest_donor_to_missing_split(
    assignments: dict[str, str],
    donors: pd.DataFrame,
    split_names: list[str],
) -> None:
    counts = defaultdict(int)
    cells = defaultdict(int)
    n_cells_by_donor = dict(zip(donors["donor_id"], donors["n_cells"]))
    for donor_id, split in assignments.items():
        counts[split] += 1
        cells[split] += int(n_cells_by_donor[donor_id])

    for split in split_names:
        if counts[split] > 0:
            continue
        source_candidates = [name for name in split_names if counts[name] > 1]
        if not source_candidates:
            return
        source = max(source_candidates, key=lambda name: (cells[name], counts[name], name))
        movable = [
            donor_id
            for donor_id, assigned_split in assignments.items()
            if assigned_split == source
        ]
        if not movable:
            return
        donor_to_move = min(movable, key=lambda donor_id: (n_cells_by_donor[donor_id], donor_id))
        assignments[donor_to_move] = split
        counts[source] -= 1
        counts[split] += 1
        cells[source] -= int(n_cells_by_donor[donor_to_move])
        cells[split] += int(n_cells_by_donor[donor_to_move])


def assign_donor_blocks(
    obs: pd.DataFrame,
    proportions: dict[str, float],
    seed: int,
    donor_col: str,
    label_col: str,
    lineage_col: str,
    disease_col: str,
    study_col: str,
    split_names: list[str],
) -> tuple[pd.Series, pd.DataFrame]:
    donors = donor_table(obs, donor_col, label_col, lineage_col, disease_col, study_col)
    weights = normalize_proportions(proportions, split_names)
    edges = np.cumsum(weights)
    edges[-1] = 1.0

    rng = np.random.default_rng(seed)
    assignments: dict[str, str] = {}
    for stratum, frame in donors.groupby("stratum", sort=True, observed=True):
        del stratum
        frame = frame.copy()
        frame["_random"] = rng.random(len(frame))
        frame = frame.sort_values(["_random", "donor_id"]).reset_index(drop=True)
        total_cells = float(frame["n_cells"].sum())
        offset = float(rng.random())
        cumulative = 0.0
        for row in frame.itertuples(index=False):
            midpoint = ((cumulative + (float(row.n_cells) / 2.0)) / total_cells + offset) % 1.0
            split_index = int(np.searchsorted(edges, midpoint, side="right"))
            split_index = min(split_index, len(split_names) - 1)
            assignments[str(row.donor_id)] = split_names[split_index]
            cumulative += float(row.n_cells)

    move_smallest_donor_to_missing_split(assignments, donors, split_names)
    split_series = clean_series(obs[donor_col]).map(assignments)
    if split_series.isna().any():
        missing = sorted(clean_series(obs.loc[split_series.isna(), donor_col]).unique())[:5]
        raise RuntimeError(f"Internal split assignment error for donors: {missing}")

    donor_assignments = donors.copy()
    donor_assignments["split"] = donor_assignments["donor_id"].map(assignments)
    return split_series.astype(str), donor_assignments.sort_values(["split", "stratum", "donor_id"])


def label_count_table(
    obs: pd.DataFrame,
    assignment: pd.Series,
    label_col: str,
    split_names: list[str] = SPLIT_NAMES,
) -> pd.DataFrame:
    frame = pd.DataFrame({"label": clean_series(obs[label_col]), "split": assignment.astype(str)})
    table = pd.crosstab(frame["label"], frame["split"]).reset_index()
    table = table.rename(columns={"label": label_col})
    for split in split_names:
        if split not in table.columns:
            table[split] = 0
    table["total"] = table[split_names].sum(axis=1)
    ordered = [label_col, "total"] + split_names
    return table[ordered].sort_values(label_col)


def split_summary_table(
    obs: pd.DataFrame,
    assignment: pd.Series,
    donor_col: str,
    study_col: str,
    label_col: str,
    split_names: list[str] = SPLIT_NAMES,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    total = max(len(obs), 1)
    for split in split_names:
        mask = assignment.astype(str) == split
        subset = obs.loc[mask]
        rows.append(
            {
                "split": split,
                "n_cells": int(mask.sum()),
                "proportion": float(mask.sum() / total),
                "n_donors": int(subset[donor_col].nunique()) if donor_col in subset else 0,
                "n_studies": int(subset[study_col].nunique()) if study_col in subset else 0,
                "n_cell_types": int(subset[label_col].nunique()) if label_col in subset else 0,
            }
        )
    return pd.DataFrame(rows)


def donor_split_count_table(
    obs: pd.DataFrame,
    assignment: pd.Series,
    donor_col: str,
    split_names: list[str] = SPLIT_NAMES,
) -> pd.DataFrame:
    frame = pd.DataFrame({"donor_id": clean_series(obs[donor_col]), "split": assignment.astype(str)})
    table = pd.crosstab(frame["donor_id"], frame["split"]).reset_index()
    for split in split_names:
        if split not in table.columns:
            table[split] = 0
    table["n_splits_used"] = (table[split_names] > 0).sum(axis=1)
    ordered = ["donor_id"] + split_names + ["n_splits_used"]
    return table[ordered].sort_values("donor_id")


def qc_payload(
    obs: pd.DataFrame,
    assignment: pd.Series,
    label_counts: pd.DataFrame,
    split_summary: pd.DataFrame,
    args: argparse.Namespace,
    dataset_name: str,
    split_kind: str,
    seed: int,
    started_at: float,
    outputs: dict[str, str],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    counts_by_split = dict(zip(split_summary["split"], split_summary["n_cells"].astype(int)))
    min_required = int(args.min_split_cells_per_label)
    low_count_rows: list[dict[str, Any]] = []
    for row in label_counts.to_dict(orient="records"):
        label = str(row[args.label_col])
        for split in ("crc_cal", "test"):
            count = int(row.get(split, 0))
            if count < min_required:
                low_count_rows.append(
                    {
                        "cell_type_harmonized": label,
                        "split": split,
                        "n_cells": count,
                        "minimum": min_required,
                    }
                )
    payload = {
        "dataset_name": dataset_name,
        "split_kind": split_kind,
        "seed": int(seed),
        "dataset_version": args.dataset_version,
        "ontology_version": args.ontology_version,
        "input_adata": str(resolve_project_path(args.adata)),
        "outputs": outputs,
        "n_cells": int(len(obs)),
        "counts_by_split": counts_by_split,
        "all_cells_assigned_once": bool(assignment.notna().all() and len(assignment) == len(obs)),
        "low_count_label_split_violations": low_count_rows,
        "n_low_count_label_split_violations": len(low_count_rows),
        "runtime_seconds": time.time() - started_at,
        "peak_memory_gb": max_rss_gb(),
        "software": software_versions(),
    }
    if extra:
        payload.update(extra)
    return payload


def write_tsv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, sep="\t", index=False)


def write_split_outputs(
    split_dir: Path,
    obs: pd.DataFrame,
    assignment: pd.Series,
    args: argparse.Namespace,
    dataset_name: str,
    split_kind: str,
    seed: int,
    started_at: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    split_dir.mkdir(parents=True, exist_ok=True)
    cell_ids = clean_series(obs[args.cell_id_col])
    assignment = assignment.astype(str)

    outputs: dict[str, str] = {}
    for split in SPLIT_NAMES:
        path = split_dir / f"{split}_cells.txt"
        ids = cell_ids[assignment == split].sort_values(kind="mergesort")
        path.write_text("\n".join(ids.tolist()) + ("\n" if len(ids) else ""), encoding="utf-8")
        outputs[f"{split}_cells"] = str(path)

    cell_split = pd.DataFrame(
        {
            "cell_id": cell_ids,
            "split": assignment,
            "donor_id": clean_series(obs[args.donor_col]),
            "study_id": clean_series(obs[args.study_col]),
            "cell_type_harmonized": clean_series(obs[args.label_col]),
        }
    ).sort_values(["split", "cell_id"])
    cell_split_path = split_dir / "cell_splits.tsv"
    write_tsv(cell_split_path, cell_split)
    outputs["cell_splits"] = str(cell_split_path)

    summary = split_summary_table(obs, assignment, args.donor_col, args.study_col, args.label_col)
    summary_path = split_dir / "split_summary.tsv"
    write_tsv(summary_path, summary)
    outputs["split_summary"] = str(summary_path)

    labels = label_count_table(obs, assignment, args.label_col)
    label_counts_path = split_dir / "label_counts.tsv"
    write_tsv(label_counts_path, labels)
    outputs["label_counts"] = str(label_counts_path)

    donors = donor_split_count_table(obs, assignment, args.donor_col)
    donor_counts_path = split_dir / "donor_split_counts.tsv"
    write_tsv(donor_counts_path, donors)
    outputs["donor_split_counts"] = str(donor_counts_path)

    qc = qc_payload(
        obs=obs,
        assignment=assignment,
        label_counts=labels,
        split_summary=summary,
        args=args,
        dataset_name=dataset_name,
        split_kind=split_kind,
        seed=seed,
        started_at=started_at,
        outputs=outputs,
        extra=extra,
    )
    qc_path = split_dir / "split_qc.json"
    write_json(qc_path, qc)
    outputs["split_qc"] = str(qc_path)
    qc["outputs"] = outputs
    return qc


def choose_holdout_studies(
    obs: pd.DataFrame,
    study_col: str,
    configured: list[str] | None,
    max_studies: int,
) -> list[str]:
    if configured:
        available = set(clean_series(obs[study_col]).unique())
        missing = [study for study in configured if study not in available]
        if missing:
            raise ValueError(f"Configured held-out studies not found: {missing}")
        return configured[:max_studies] if max_studies else configured
    counts = clean_series(obs[study_col]).value_counts()
    counts = counts[~counts.index.str.lower().isin(MISSING_TOKENS)]
    if counts.empty:
        raise ValueError("No non-missing studies are available for leave-one-study splits")
    if max_studies > 0:
        counts = counts.head(max_studies)
    return counts.index.astype(str).tolist()


def sample_target_calibration(
    target_obs: pd.DataFrame,
    label_col: str,
    cell_id_col: str,
    seed: int,
    n_per_leaf: int,
    min_test_cells_per_leaf: int,
) -> tuple[set[str], pd.DataFrame]:
    rng = np.random.default_rng(seed)
    selected: set[str] = set()
    rows: list[dict[str, Any]] = []
    for label, group in target_obs.groupby(label_col, observed=True, sort=True):
        label_text = clean_str(label)
        cell_ids = clean_series(group[cell_id_col]).to_numpy()
        max_select = max(len(cell_ids) - min_test_cells_per_leaf, 0)
        n_select = min(int(n_per_leaf), max_select)
        if len(cell_ids) <= min_test_cells_per_leaf:
            rows.append(
                {
                    "cell_type_harmonized": label_text,
                    "n_target_cells": int(len(cell_ids)),
                    "requested_n_per_leaf": int(n_per_leaf),
                    "selected_crc_cal_cells": 0,
                    "remaining_test_cells": int(len(cell_ids)),
                    "min_test_cells_per_leaf": int(min_test_cells_per_leaf),
                    "selection_capped_by_availability": bool(int(n_per_leaf) > max_select),
                }
            )
            continue
        if n_select <= 0:
            rows.append(
                {
                    "cell_type_harmonized": label_text,
                    "n_target_cells": int(len(cell_ids)),
                    "requested_n_per_leaf": int(n_per_leaf),
                    "selected_crc_cal_cells": 0,
                    "remaining_test_cells": int(len(cell_ids)),
                    "min_test_cells_per_leaf": int(min_test_cells_per_leaf),
                    "selection_capped_by_availability": bool(int(n_per_leaf) > max_select),
                }
            )
            continue
        chosen = rng.choice(cell_ids, size=n_select, replace=False)
        selected.update(map(str, chosen.tolist()))
        rows.append(
            {
                "cell_type_harmonized": label_text,
                "n_target_cells": int(len(cell_ids)),
                "requested_n_per_leaf": int(n_per_leaf),
                "selected_crc_cal_cells": int(n_select),
                "remaining_test_cells": int(len(cell_ids) - n_select),
                "min_test_cells_per_leaf": int(min_test_cells_per_leaf),
                "selection_capped_by_availability": bool(int(n_per_leaf) > max_select),
            }
        )
    return selected, pd.DataFrame(rows)


def make_main_split(
    obs: pd.DataFrame,
    dataset_name: str,
    seed: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    started_at = time.time()
    proportions = parse_proportions(args.main_proportions, MAIN_PROPORTIONS)
    assignment, donor_assignments = assign_donor_blocks(
        obs=obs,
        proportions=proportions,
        seed=seed,
        donor_col=args.donor_col,
        label_col=args.label_col,
        lineage_col=args.lineage_col,
        disease_col=args.disease_col,
        study_col=args.study_col,
        split_names=SPLIT_NAMES,
    )
    split_dir = args.output_dir / dataset_name / f"seed_{seed}"
    qc = write_split_outputs(
        split_dir=split_dir,
        obs=obs,
        assignment=assignment,
        args=args,
        dataset_name=dataset_name,
        split_kind="main_in_distribution",
        seed=seed,
        started_at=started_at,
        extra={"split_proportions": proportions},
    )
    donor_path = split_dir / "donor_assignments.tsv"
    write_tsv(donor_path, donor_assignments)
    qc["outputs"]["donor_assignments"] = str(donor_path)
    write_json(split_dir / "split_qc.json", qc)
    return qc


def make_leave_one_study_split(
    obs: pd.DataFrame,
    dataset_name: str,
    heldout_study: str,
    seed: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    started_at = time.time()
    study_values = clean_series(obs[args.study_col])
    test_mask = study_values == heldout_study
    if not test_mask.any():
        raise ValueError(f"Held-out study has no cells: {heldout_study}")
    reference = obs.loc[~test_mask].copy()
    proportions = parse_proportions(args.reference_shift_proportions, REFERENCE_SHIFT_PROPORTIONS)
    reference_assignment, donor_assignments = assign_donor_blocks(
        obs=reference,
        proportions=proportions,
        seed=seed,
        donor_col=args.donor_col,
        label_col=args.label_col,
        lineage_col=args.lineage_col,
        disease_col=args.disease_col,
        study_col=args.study_col,
        split_names=["train", "temp_cal", "crc_cal"],
    )
    assignment = pd.Series("test", index=obs.index, dtype="object")
    assignment.loc[reference.index] = reference_assignment
    split_dir = args.output_dir / f"{dataset_name}_leave_one_study" / safe_token(heldout_study) / f"seed_{seed}"
    qc = write_split_outputs(
        split_dir=split_dir,
        obs=obs,
        assignment=assignment,
        args=args,
        dataset_name=dataset_name,
        split_kind="leave_one_study",
        seed=seed,
        started_at=started_at,
        extra={
            "heldout_study": heldout_study,
            "reference_shift_proportions": proportions,
            "n_reference_cells": int((~test_mask).sum()),
            "n_target_test_cells": int(test_mask.sum()),
            "exchangeability_note": "calibration/reference cells and held-out-study test cells are not assumed exchangeable",
        },
    )
    donor_path = split_dir / "reference_donor_assignments.tsv"
    write_tsv(donor_path, donor_assignments)
    qc["outputs"]["reference_donor_assignments"] = str(donor_path)
    write_json(split_dir / "split_qc.json", qc)
    return qc


def make_target_calibrated_split(
    obs: pd.DataFrame,
    dataset_name: str,
    heldout_study: str,
    seed: int,
    n_per_leaf: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    started_at = time.time()
    study_values = clean_series(obs[args.study_col])
    target_mask = study_values == heldout_study
    if not target_mask.any():
        raise ValueError(f"Held-out study has no cells: {heldout_study}")
    reference = obs.loc[~target_mask].copy()
    target = obs.loc[target_mask].copy()

    proportions = parse_proportions(args.target_reference_proportions, TARGET_REFERENCE_PROPORTIONS)
    reference_assignment, donor_assignments = assign_donor_blocks(
        obs=reference,
        proportions=proportions,
        seed=seed,
        donor_col=args.donor_col,
        label_col=args.label_col,
        lineage_col=args.lineage_col,
        disease_col=args.disease_col,
        study_col=args.study_col,
        split_names=["train", "temp_cal"],
    )

    target_crc_cells, target_calibration_by_label = sample_target_calibration(
        target_obs=target,
        label_col=args.label_col,
        cell_id_col=args.cell_id_col,
        seed=seed,
        n_per_leaf=n_per_leaf,
        min_test_cells_per_leaf=args.target_min_test_cells_per_leaf,
    )
    target_assignment = pd.Series("test", index=target.index, dtype="object")
    target_cell_ids = clean_series(target[args.cell_id_col])
    target_assignment.loc[target_cell_ids.isin(target_crc_cells).to_numpy()] = "crc_cal"

    assignment = pd.Series("", index=obs.index, dtype="object")
    assignment.loc[reference.index] = reference_assignment
    assignment.loc[target.index] = target_assignment
    split_dir = (
        args.output_dir
        / f"{dataset_name}_target_calibrated"
        / safe_token(heldout_study)
        / f"n_per_leaf_{n_per_leaf}"
        / f"seed_{seed}"
    )
    qc = write_split_outputs(
        split_dir=split_dir,
        obs=obs,
        assignment=assignment,
        args=args,
        dataset_name=dataset_name,
        split_kind="target_calibrated_leave_one_study",
        seed=seed,
        started_at=started_at,
        extra={
            "heldout_study": heldout_study,
            "target_calibration_n_per_leaf": int(n_per_leaf),
            "target_min_test_cells_per_leaf": int(args.target_min_test_cells_per_leaf),
            "target_reference_proportions": proportions,
            "n_reference_cells": int((~target_mask).sum()),
            "n_target_crc_cal_cells": int((assignment == "crc_cal").sum()),
            "n_target_test_cells": int((assignment == "test").sum()),
            "n_target_labels_observed": int(len(target_calibration_by_label)),
            "n_target_labels_with_crc_cal": int(
                (target_calibration_by_label["selected_crc_cal_cells"] > 0).sum()
            )
            if not target_calibration_by_label.empty
            else 0,
            "n_target_labels_capped_by_availability": int(
                target_calibration_by_label["selection_capped_by_availability"].sum()
            )
            if not target_calibration_by_label.empty
            else 0,
            "exchangeability_note": "CRC calibration and test cells are both sampled from the held-out target study",
        },
    )
    target_calibration_path = split_dir / "target_calibration_by_label.tsv"
    write_tsv(target_calibration_path, target_calibration_by_label)
    qc["outputs"]["target_calibration_by_label"] = str(target_calibration_path)
    donor_path = split_dir / "reference_donor_assignments.tsv"
    write_tsv(donor_path, donor_assignments)
    qc["outputs"]["reference_donor_assignments"] = str(donor_path)
    write_json(split_dir / "split_qc.json", qc)
    return qc


def list_arg(values: list[str] | None) -> list[str] | None:
    if not values:
        return None
    result: list[str] = []
    for value in values:
        for token in str(value).split(","):
            token = token.strip()
            if token:
                result.append(token)
    return result or None


def int_list_arg(values: list[str] | None) -> list[int] | None:
    raw = list_arg(values)
    if raw is None:
        return None
    return [int(value) for value in raw]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create train/temp_cal/crc_cal/test splits.")
    parser.add_argument("--config", default=None, help="Split policy YAML.")
    parser.add_argument("--adata", required=True, help="Processed AnnData file with standardized obs fields.")
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument(
        "--mode",
        choices=["main", "leave-one-study", "target-calibrated", "all"],
        default="main",
    )
    parser.add_argument("--output-dir", default="splits")
    parser.add_argument("--logs-dir", default="logs")
    parser.add_argument("--seed", action="append", default=None, help="Seed, or comma-separated seeds.")
    parser.add_argument("--cell-id-col", default="cell_id")
    parser.add_argument("--donor-col", default="donor_id")
    parser.add_argument("--study-col", default="study_id")
    parser.add_argument("--label-col", default="cell_type_harmonized")
    parser.add_argument("--lineage-col", default="ann_level_1")
    parser.add_argument("--disease-col", default="disease_status")
    parser.add_argument("--heldout-study", action="append", default=None)
    parser.add_argument("--max-heldout-studies", type=int, default=5)
    parser.add_argument("--target-cal-per-leaf", action="append", default=None)
    parser.add_argument("--target-min-test-cells-per-leaf", type=int, default=1)
    parser.add_argument("--min-split-cells-per-label", type=int, default=30)
    parser.add_argument("--dataset-version", default="unknown")
    parser.add_argument("--ontology-version", default="unknown")
    return parser.parse_args()


def apply_config_defaults(args: argparse.Namespace) -> argparse.Namespace:
    args.main_proportions = dict(MAIN_PROPORTIONS)
    args.reference_shift_proportions = dict(REFERENCE_SHIFT_PROPORTIONS)
    args.target_reference_proportions = dict(TARGET_REFERENCE_PROPORTIONS)
    if args.config:
        config_path = resolve_project_path(args.config)
        if config_path is None:
            raise ValueError(f"Could not resolve config path: {args.config}")
        config = load_yaml(config_path)
        columns = config.get("columns", {}) or {}
        split_cfg = config.get("main_in_distribution", {}) or {}
        shift_cfg = config.get("leave_one_study", {}) or {}
        target_cfg = config.get("target_calibrated_shift", {}) or {}

        args.cell_id_col = columns.get("cell_id", args.cell_id_col)
        args.donor_col = columns.get("donor_id", args.donor_col)
        args.study_col = columns.get("study_id", args.study_col)
        args.label_col = columns.get("label", args.label_col)
        args.lineage_col = columns.get("lineage", args.lineage_col)
        args.disease_col = columns.get("disease_status", args.disease_col)

        args.main_proportions = parse_proportions(split_cfg.get("proportions"), MAIN_PROPORTIONS)
        args.reference_shift_proportions = parse_proportions(
            shift_cfg.get("reference_proportions"),
            REFERENCE_SHIFT_PROPORTIONS,
        )
        args.target_reference_proportions = parse_proportions(
            target_cfg.get("reference_proportions"),
            TARGET_REFERENCE_PROPORTIONS,
        )
        if args.seed is None and split_cfg.get("seeds") is not None:
            args.seed = [",".join(str(seed) for seed in split_cfg["seeds"])]
        if args.heldout_study is None and shift_cfg.get("heldout_studies") is not None:
            args.heldout_study = [",".join(str(study) for study in shift_cfg["heldout_studies"])]
        if args.max_heldout_studies == 5:
            args.max_heldout_studies = int(shift_cfg.get("max_heldout_studies", args.max_heldout_studies))
        if args.target_cal_per_leaf is None and target_cfg.get("n_per_leaf") is not None:
            args.target_cal_per_leaf = [",".join(str(value) for value in target_cfg["n_per_leaf"])]
        if args.target_min_test_cells_per_leaf == 1:
            args.target_min_test_cells_per_leaf = int(
                target_cfg.get("min_test_cells_per_leaf", args.target_min_test_cells_per_leaf)
            )
        if args.min_split_cells_per_label == 30:
            args.min_split_cells_per_label = int(
                config.get("quality_control", {}).get(
                    "min_crc_cal_and_test_cells_per_label",
                    args.min_split_cells_per_label,
                )
            )
        if args.output_dir == "splits":
            args.output_dir = config.get("outputs", {}).get("split_dir", args.output_dir)
        if args.logs_dir == "logs":
            args.logs_dir = config.get("outputs", {}).get("logs_dir", args.logs_dir)

    args.seeds = int_list_arg(args.seed) or DEFAULT_SEEDS
    args.heldout_studies = list_arg(args.heldout_study)
    args.target_cal_per_leaf_values = int_list_arg(args.target_cal_per_leaf) or [25, 50, 100]
    args.output_dir = resolve_project_path(args.output_dir)
    args.logs_dir = resolve_project_path(args.logs_dir)
    if args.output_dir is None or args.logs_dir is None:
        raise ValueError("Could not resolve output or log directories")
    return args


def main() -> int:
    started_at = time.time()
    args = apply_config_defaults(parse_args())
    adata_path = resolve_project_path(args.adata)
    if adata_path is None:
        raise ValueError(f"Could not resolve AnnData path: {args.adata}")
    if not adata_path.exists():
        raise FileNotFoundError(f"AnnData file not found: {adata_path}")
    dataset_name = args.dataset_name or adata_path.name.removesuffix(".h5ad")

    obs = read_obs(adata_path, args.cell_id_col)
    require_columns(
        obs,
        [args.cell_id_col, args.donor_col, args.study_col, args.label_col, args.disease_col],
    )
    if args.lineage_col not in obs.columns:
        args.lineage_col = args.label_col
    validate_cell_ids(obs, args.cell_id_col)

    generated: list[dict[str, Any]] = []
    if args.mode in {"main", "all"}:
        for seed in args.seeds:
            generated.append(make_main_split(obs, dataset_name, seed, args))

    if args.mode in {"leave-one-study", "target-calibrated", "all"}:
        heldout_studies = choose_holdout_studies(
            obs=obs,
            study_col=args.study_col,
            configured=args.heldout_studies,
            max_studies=args.max_heldout_studies,
        )
        if args.mode in {"leave-one-study", "all"}:
            for heldout_study in heldout_studies:
                for seed in args.seeds:
                    generated.append(make_leave_one_study_split(obs, dataset_name, heldout_study, seed, args))
        if args.mode in {"target-calibrated", "all"}:
            for heldout_study in heldout_studies:
                for n_per_leaf in args.target_cal_per_leaf_values:
                    for seed in args.seeds:
                        generated.append(
                            make_target_calibrated_split(
                                obs=obs,
                                dataset_name=dataset_name,
                                heldout_study=heldout_study,
                                seed=seed,
                                n_per_leaf=n_per_leaf,
                                args=args,
                            )
                        )

    args.logs_dir.mkdir(parents=True, exist_ok=True)
    run_log = args.logs_dir / f"splits_{dataset_name}_{args.mode}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    write_json(
        run_log,
        {
            "dataset_name": dataset_name,
            "mode": args.mode,
            "adata": str(adata_path),
            "dataset_version": args.dataset_version,
            "ontology_version": args.ontology_version,
            "seeds": args.seeds,
            "n_generated_split_sets": len(generated),
            "generated_qc_files": [entry["outputs"]["split_qc"] for entry in generated],
            "runtime_seconds": time.time() - started_at,
            "peak_memory_gb": max_rss_gb(),
            "software": software_versions(),
        },
    )

    print(f"Generated {len(generated)} split set(s) for {dataset_name}")
    print(f"mode: {args.mode}")
    print(f"seeds: {','.join(str(seed) for seed in args.seeds)}")
    print(f"output_dir: {args.output_dir}")
    print(f"run_log: {run_log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
