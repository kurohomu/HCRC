"""TOML configuration for validity pipeline runs."""
from __future__ import annotations

import ast
import os
import re
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from conformal.calibration import parse_calibration_rule
from conformal.nonconformity import parse_nonconformity_config
from conformal.pipeline import METHODS
from conformal.simulation import SimulationParams
from experiments.runner import ValidityExperimentParams


def parse_methods(text: str, allowed_methods: tuple[str, ...]) -> tuple[str, ...]:
    methods = tuple(token.strip() for token in text.split(",") if token.strip())
    unknown = sorted(set(methods) - set(allowed_methods))
    if unknown:
        raise ValueError(f"unknown methods: {unknown}")
    return methods


@dataclass(frozen=True)
class ValidityRunConfig:
    params: ValidityExperimentParams
    rows_csv: Path | None = None
    summary_csv: Path | None = None


def load_validity_run_config(path: Path) -> ValidityRunConfig:
    return validity_run_config_from_mapping(read_toml_file(path))


def read_toml_file(path: Path) -> dict[str, Any]:
    return _load_toml(path)


def validity_run_config_from_mapping(raw: dict[str, Any]) -> ValidityRunConfig:
    experiment = dict(raw.get("experiment", {}))
    simulation = dict(raw.get("simulation", {}))
    nonconformity = dict(raw.get("nonconformity", {}))
    output = dict(raw.get("output", {}))

    unknown_sections = set(raw) - {"experiment", "simulation", "nonconformity", "output"}
    if unknown_sections:
        raise ValueError(f"unknown TOML sections: {sorted(unknown_sections)}")

    simulation_params = _simulation_params_from_config(simulation)
    alpha_grid = _experiment_alpha_grid(experiment)
    params = ValidityExperimentParams(
        simulation=simulation_params,
        alpha_grid=alpha_grid,
        reps=int(experiment.pop("reps", 3)),
        w=float(experiment.pop("w", 0.5)),
        seed=int(experiment.pop("seed", simulation_params.seed or 0)),
        methods=_methods(experiment.pop("methods", ",".join(METHODS))),
        n_workers=resolve_worker_count(experiment.pop("workers", experiment.pop("n_workers", 1))),
        calibration_rule=parse_calibration_rule(str(experiment.pop("calibration_rule", "paper"))),
        show_progress=bool(experiment.pop("progress", True)),
        topk_k=int(experiment.pop("topk_k", 5)),
        nonconformity=parse_nonconformity_config(_nonconformity_config(experiment, nonconformity)),
    )
    if experiment:
        raise ValueError(f"unknown [experiment] keys: {sorted(experiment)}")

    rows_csv = _optional_path(output.pop("rows_csv", output.pop("out_csv", None)))
    summary_csv = _optional_path(output.pop("summary_csv", None))
    if output:
        raise ValueError(f"unknown [output] keys: {sorted(output)}")
    return ValidityRunConfig(params=params, rows_csv=rows_csv, summary_csv=summary_csv)


def _simulation_params_from_config(config: dict[str, Any]) -> SimulationParams:
    allowed = {field.name for field in fields(SimulationParams)}
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"unknown [simulation] keys: {sorted(unknown)}")
    config = {key: _none_if_requested(value) for key, value in config.items()}
    return SimulationParams(**config)


def _nonconformity_config(experiment: dict[str, Any], nonconformity: dict[str, Any]) -> dict[str, Any]:
    if "nonconformity" in experiment:
        if "type" in nonconformity:
            raise ValueError("use either [experiment].nonconformity or [nonconformity].type, not both")
        nonconformity["type"] = experiment.pop("nonconformity")
    return nonconformity


def _none_if_requested(value: Any) -> Any:
    if isinstance(value, str) and value.strip().lower() in {"none", "null"}:
        return None
    return value


def _alpha_grid(value: Any) -> tuple[float, ...]:
    if value is None:
        return (0.05,)
    if isinstance(value, str):
        return tuple(float(token.strip()) for token in value.split(",") if token.strip())
    return tuple(float(item) for item in value)


def _experiment_alpha_grid(experiment: dict[str, Any]) -> tuple[float, ...]:
    has_alpha = "alpha" in experiment
    has_alpha_grid = "alpha_grid" in experiment
    if has_alpha and has_alpha_grid:
        raise ValueError("use either [experiment].alpha or [experiment].alpha_grid, not both")
    if has_alpha:
        return (float(experiment.pop("alpha")),)
    return _alpha_grid(experiment.pop("alpha_grid", None))


def _methods(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        return parse_methods(value, METHODS)
    return parse_methods(",".join(str(item) for item in value), METHODS)


def resolve_worker_count(value: Any) -> int:
    if value is None:
        return 1
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"max", "auto"}:
            return _available_worker_count()
        value = text
    count = int(value)
    if count < 1:
        raise ValueError("workers must be positive or 'max'")
    return count


def _available_worker_count() -> int:
    for env_name in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE", "SLURM_JOB_CPUS_PER_NODE"):
        count = _parse_positive_int(os.environ.get(env_name))
        if count is not None:
            return count
    if hasattr(os, "sched_getaffinity"):
        try:
            return max(1, len(os.sched_getaffinity(0)))
        except OSError:
            pass
    return max(1, os.cpu_count() or 1)


def _parse_positive_int(value: str | None) -> int | None:
    if not value:
        return None
    match = re.match(r"\s*(\d+)", value)
    if not match:
        return None
    count = int(match.group(1))
    return count if count > 0 else None


def _optional_path(value: Any) -> Path | None:
    if value is None or value == "":
        return None
    return Path(str(value))


def _load_toml(path: Path) -> dict[str, Any]:
    try:
        import tomllib  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        tomllib = None
    if tomllib is not None:
        with path.open("rb") as handle:
            return tomllib.load(handle)

    try:
        import tomli
    except ModuleNotFoundError:
        return _parse_minimal_toml(path.read_text(encoding="utf-8"))
    with path.open("rb") as handle:
        return tomli.load(handle)


def _parse_minimal_toml(text: str) -> dict[str, Any]:
    data: dict[str, Any] = {}
    current = data
    for line_number, original_line in enumerate(text.splitlines(), start=1):
        line = _strip_comment(original_line).strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            table = line[1:-1].strip()
            if not table:
                raise ValueError(f"empty TOML table at line {line_number}")
            current = data
            for part in table.split("."):
                current = current.setdefault(part.strip(), {})
            continue
        if "=" not in line:
            raise ValueError(f"invalid TOML line {line_number}: {original_line}")
        key, raw_value = line.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"empty TOML key at line {line_number}")
        current[key] = _parse_minimal_value(raw_value.strip(), line_number)
    return data


def _parse_minimal_value(text: str, line_number: int) -> Any:
    if text in {"true", "false"}:
        return text == "true"
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_parse_minimal_value(item.strip(), line_number) for item in _split_array(inner) if item.strip()]
    if text.startswith(("'", '"')):
        return ast.literal_eval(text)
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError as exc:
        raise ValueError(f"unsupported TOML value at line {line_number}: {text}") from exc


def _strip_comment(line: str) -> str:
    quote: str | None = None
    escaped = False
    for index, char in enumerate(line):
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if quote:
            if char == quote:
                quote = None
            continue
        if char in {"'", '"'}:
            quote = char
            continue
        if char == "#":
            return line[:index]
    return line


def _split_array(text: str) -> list[str]:
    items: list[str] = []
    start = 0
    depth = 0
    quote: str | None = None
    escaped = False
    for index, char in enumerate(text):
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if quote:
            if char == quote:
                quote = None
            continue
        if char in {"'", '"'}:
            quote = char
            continue
        if char == "[":
            depth += 1
            continue
        if char == "]":
            depth -= 1
            continue
        if char == "," and depth == 0:
            items.append(text[start:index])
            start = index + 1
    items.append(text[start:])
    return items
