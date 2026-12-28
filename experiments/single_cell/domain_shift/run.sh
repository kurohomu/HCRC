#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$EXPERIMENT_DIR/../../.." && pwd)"

cd "$ROOT_DIR"
python "$EXPERIMENT_DIR/run_exp3.py" --out-dir "$EXPERIMENT_DIR/results"
"$EXPERIMENT_DIR/plot.sh"
