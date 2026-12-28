"""CLI entrypoint for real single-cell validity runs from TOML config."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from conformal.io import write_csv_rows
from experiments.runner import run_dataset_validity_experiment
from experiments.single_cell_config import load_single_cell_run_config
from experiments.validity_config import resolve_worker_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run real single-cell HCRC validity from TOML config.")
    parser.add_argument("--config", required=True, help="Path to a TOML config file.")
    parser.add_argument("--workers", default=None, help="Override [experiment].workers; use an integer or 'max'.")
    parser.add_argument("--no-progress", action="store_true", help="Disable progress output.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_single_cell_run_config(Path(args.config))
    params = config.params
    if args.workers is not None:
        params = replace(params, n_workers=resolve_worker_count(args.workers))
    if args.no_progress:
        params = replace(params, show_progress=False)

    rows, summary = run_dataset_validity_experiment(params, config.provider, config.model_factory)
    if config.rows_csv:
        write_csv_rows(config.rows_csv, rows)
    if config.summary_csv:
        write_csv_rows(config.summary_csv, summary)

    print("dataset,calibration_rule,method,alpha,mean_risk,mean_risk_minus_alpha,controlled,mean_nodes,mean_covered,internal_fraction")
    for row in summary:
        print(
            f"{row.get('dataset', config.provider.name)},{row['calibration_rule']},"
            f"{row['method']},{row['alpha']:.3g},{row['mean_risk']:.4f},"
            f"{row['mean_risk_minus_alpha']:.4f},{row['mean_risk_controlled']},"
            f"{row['mean_reported_nodes']:.3f},{row['mean_covered_leaves']:.3f},"
            f"{row['internal_node_fraction']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
