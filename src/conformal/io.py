"""CSV writing and result-row utilities used by experiment runners."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from conformal.calibration import CalibrationRule
from conformal.simulation import SimulationParams


def with_common(
    row: dict[str, Any],
    rep: int,
    alpha: float,
    sim_params: SimulationParams,
    calibration_rule: CalibrationRule,
) -> dict[str, Any]:
    return {
        "rep": rep,
        "alpha": alpha,
        "calibration_rule": calibration_rule,
        "n_cal": sim_params.n_cal,
        "n_test": sim_params.n_test,
        "delta_leaf": sim_params.delta_leaf,
        "test_delta_leaf": sim_params.test_delta_leaf if sim_params.test_delta_leaf is not None else sim_params.delta_leaf,
        "sigma": sim_params.sigma,
        "test_sigma": sim_params.test_sigma if sim_params.test_sigma is not None else sim_params.sigma,
        "prior_gamma": sim_params.prior_gamma if sim_params.prior_gamma is not None else "",
        **row,
    }


def mean_field(rows: list[dict[str, Any]], field_name: str) -> float:
    values = np.array([float(row[field_name]) for row in rows if row.get(field_name, "") != ""], dtype=float)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if len(values) else float("nan")


def write_csv_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
