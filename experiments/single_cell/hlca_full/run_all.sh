#!/usr/bin/env bash
# Sequential pipeline: train → run conformal → plot.
# Assumes prepare_hlca_full_subset.py has already produced the h5ad.
set -euo pipefail

cd "$(dirname "$0")/../../.."

LOGDIR=experiments/single_cell/hlca_full/logs

echo "=== Step 1: train + calibrate ==="
PYTHONUNBUFFERED=1 python -u experiments/single_cell/hlca_full/train_and_calibrate.py \
  > "$LOGDIR/train.log" 2>&1
echo "  trained — see $LOGDIR/train.log"

echo "=== Step 2: run Exp1 conformal (100 reps) ==="
PYTHONUNBUFFERED=1 python -u experiments/single_cell/hlca_full/run_exp.py \
  > "$LOGDIR/exp.log" 2>&1
echo "  exp done — see $LOGDIR/exp.log"

echo "=== Step 3: plot Figure 8 ==="
MPLCONFIGDIR=/tmp/mpl python experiments/single_cell/hlca_full/plot_figure8.py
echo "  done."
