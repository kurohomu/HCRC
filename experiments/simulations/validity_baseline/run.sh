#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$EXPERIMENT_DIR/../../.." && pwd)"
CONFIG_PATH="${1:-$EXPERIMENT_DIR/config.toml}"

cd "$ROOT_DIR"
python -m experiments.validity --config "$CONFIG_PATH"
"$EXPERIMENT_DIR/plot.sh"
