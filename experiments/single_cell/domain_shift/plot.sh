#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$EXPERIMENT_DIR/../../.." && pwd)"
SUMMARY="$EXPERIMENT_DIR/results/all_summary.csv"

if [[ ! -f "$SUMMARY" ]]; then
    echo "Missing results; run $EXPERIMENT_DIR/run.sh first." >&2
    exit 1
fi

cd "$ROOT_DIR"
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl}" python "$EXPERIMENT_DIR/plot_shift.py" \
    --summary "$SUMMARY" \
    --out "$EXPERIMENT_DIR/figures/exp3_domain_shift"
