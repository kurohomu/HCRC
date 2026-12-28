#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$EXPERIMENT_DIR/../../.." && pwd)"
SUMMARY="$EXPERIMENT_DIR/results/all_summary.csv"
ROWS="$EXPERIMENT_DIR/results/all_rows.csv"

if [[ ! -f "$SUMMARY" || ! -f "$ROWS" ]]; then
    echo "Missing results; run $EXPERIMENT_DIR/run.sh first." >&2
    exit 1
fi

cd "$ROOT_DIR"
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl}" python -m experiments.plot \
    sweep \
    --summary "$SUMMARY" \
    --rows "$ROWS" \
    --out-dir "$EXPERIMENT_DIR/figures" \
    --prefix "sweep_prior_gamma" \
    --alpha 0.1 \
    --x "sweep_simulation_prior_gamma"
