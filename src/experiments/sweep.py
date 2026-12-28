"""Run a validity experiment sweep from TOML config."""
from __future__ import annotations

import argparse
import copy
from dataclasses import replace
from itertools import product
from pathlib import Path
from typing import Any

from conformal.io import write_csv_rows
from experiments.manifest import write_manifest
from experiments.runner import run_validity_experiment
from experiments.validity_config import (
    read_toml_file,
    resolve_worker_count,
    validity_run_config_from_mapping,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run an HCRC validity sweep from TOML config.")
    parser.add_argument("--config", required=True, help="Path to a sweep TOML config file.")
    parser.add_argument("--workers", default=None, help="Override [experiment].workers; use an integer or 'max'.")
    parser.add_argument("--no-progress", action="store_true", help="Disable progress output.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned runs without executing them.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = Path(args.config)
    raw = read_toml_file(config_path)
    sweep = dict(raw.pop("sweep", {}))
    output = dict(raw.get("output", {}))
    base_dir = Path(str(output.pop("base_dir", config_path.parent / "results")))
    combined_rows_csv = Path(str(output.pop("combined_rows_csv", base_dir / "all_rows.csv")))
    combined_summary_csv = Path(str(output.pop("combined_summary_csv", base_dir / "all_summary.csv")))
    raw["output"] = {}
    if output:
        raise ValueError(f"unknown sweep [output] keys: {sorted(output)}")

    planned = _planned_overrides(sweep)
    if args.dry_run:
        for index, overrides in enumerate(planned):
            print(f"{index + 1}: {_variant_label(overrides)}")
        return 0

    all_rows: list[dict[str, Any]] = []
    all_summary: list[dict[str, Any]] = []
    for index, overrides in enumerate(planned):
        label = _variant_label(overrides)
        print(f"[sweep] {index + 1}/{len(planned)} {label}", flush=True)
        run_raw = copy.deepcopy(raw)
        for dotted_key, value in overrides:
            _set_dotted(run_raw, dotted_key, value)
        run_config = validity_run_config_from_mapping(run_raw)
        params = run_config.params
        if args.workers is not None:
            params = replace(params, n_workers=resolve_worker_count(args.workers))
        if args.no_progress:
            params = replace(params, show_progress=False)

        rows, summary = run_validity_experiment(params)
        metadata = _sweep_metadata(index, overrides)
        for row in rows:
            row.update(metadata)
        for row in summary:
            row.update(metadata)

        variant_dir = base_dir / label
        write_csv_rows(variant_dir / "rows.csv", rows)
        write_csv_rows(variant_dir / "summary.csv", summary)
        all_rows.extend(rows)
        all_summary.extend(summary)

    write_csv_rows(combined_rows_csv, all_rows)
    write_csv_rows(combined_summary_csv, all_summary)
    write_manifest(base_dir, config_path=config_path)
    print(f"[sweep] wrote {combined_summary_csv}")
    return 0


def _planned_overrides(sweep: dict[str, Any]) -> list[list[tuple[str, Any]]]:
    if not sweep:
        raise ValueError("sweep config requires a [sweep] section")

    if "parameter" in sweep:
        parameter = str(sweep.pop("parameter"))
        values = list(sweep.pop("values"))
        if sweep:
            raise ValueError(f"unknown [sweep] keys: {sorted(sweep)}")
        return [[(parameter, value)] for value in values]

    if "parameters" in sweep:
        parameters = [str(parameter) for parameter in sweep.pop("parameters")]
        values = list(sweep.pop("values"))
        mode = str(sweep.pop("mode", "paired"))
        if sweep:
            raise ValueError(f"unknown [sweep] keys: {sorted(sweep)}")
        if mode == "grid":
            return [
                list(zip(parameters, value_tuple))
                for value_tuple in product(*values)
            ]
        if mode != "paired":
            raise ValueError("sweep mode must be 'paired' or 'grid'")
        planned = []
        for value_tuple in values:
            if len(value_tuple) != len(parameters):
                raise ValueError("paired sweep values must match parameters length")
            planned.append(list(zip(parameters, value_tuple)))
        return planned

    raise ValueError("[sweep] requires either parameter or parameters")


def _set_dotted(raw: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    if len(parts) != 2 or parts[0] not in {"experiment", "simulation", "nonconformity"}:
        raise ValueError(f"unsupported sweep parameter: {dotted_key}")
    section, key = parts
    raw.setdefault(section, {})[key] = value


def _variant_label(overrides: list[tuple[str, Any]]) -> str:
    return "__".join(f"{key.split('.')[-1]}_{_value_label(value)}" for key, value in overrides)


def _value_label(value: Any) -> str:
    text = str(value).strip().lower()
    text = text.replace("-", "neg").replace(".", "p")
    return "".join(char if char.isalnum() else "_" for char in text).strip("_")


def _sweep_metadata(index: int, overrides: list[tuple[str, Any]]) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "sweep_index": index,
        "sweep_label": _variant_label(overrides),
    }
    for key, value in overrides:
        metadata[f"sweep_{key.replace('.', '_')}"] = value
    return metadata


if __name__ == "__main__":
    raise SystemExit(main())
