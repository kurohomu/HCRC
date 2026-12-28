"""CLI entrypoint for running the validity pipeline from TOML config."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from conformal.io import write_csv_rows
from experiments.manifest import write_manifest
from experiments.runner import run_validity_experiment
from experiments.validity_config import load_validity_run_config, resolve_worker_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the HCRC validity pipeline from TOML config.")
    parser.add_argument("--config", required=True, help="Path to a TOML config file.")
    parser.add_argument("--workers", default=None, help="Override [experiment].workers from config; use an integer or 'max'.")
    parser.add_argument("--no-progress", action="store_true", help="Disable progress output.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = Path(args.config)
    config = load_validity_run_config(config_path)
    params = config.params
    if args.workers is not None:
        params = replace(params, n_workers=resolve_worker_count(args.workers))
    if args.no_progress:
        params = replace(params, show_progress=False)
    rows, summary = run_validity_experiment(params)

    if config.rows_csv:
        write_csv_rows(config.rows_csv, rows)
    if config.summary_csv:
        write_csv_rows(config.summary_csv, summary)
    manifest_dir = (config.summary_csv or config.rows_csv)
    if manifest_dir is not None:
        write_manifest(manifest_dir.parent, config_path=config_path)

    print("calibration_rule,method,alpha,mean_risk,mean_risk_minus_alpha,theory_mean_risk_se_at_alpha,controlled,mean_nodes,mean_covered")
    for row in summary:
        print(
            f"{row['calibration_rule']},{row['method']},{row['alpha']:.3g},{row['mean_risk']:.4f},"
            f"{row['mean_risk_minus_alpha']:.4f},{row['theory_mean_risk_se_at_alpha']:.4f},"
            f"{row['mean_risk_controlled']},"
            f"{row['mean_reported_nodes']:.3f},{row['mean_covered_leaves']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
