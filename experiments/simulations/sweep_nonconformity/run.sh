#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$EXPERIMENT_DIR/../../.." && pwd)"

cd "$ROOT_DIR"
python -m experiments.sweep \
    --config "$EXPERIMENT_DIR/config.toml"

bash "$EXPERIMENT_DIR/plot.sh"
