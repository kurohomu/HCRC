#!/bin/bash
# Run extended sensitivity, donor/study split, DAG, and batch-correction analyses.
# Usage (from anywhere):
#   bash experiments/analyses/run_all.sh          # all steps sequentially
#   bash experiments/analyses/run_all.sh 02 07    # selected steps only
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$ROOT_DIR"

export PYTHONPATH="src:experiments/analyses${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export SCCONFORM_RSCRIPT="${SCCONFORM_RSCRIPT:-Rscript}"

PY="${PYTHON:-python}"
PY_SKLEARN="${PYTHON_SKLEARN:-$PY}"
PY_GPU="${PYTHON_GPU:-$PY}"

LOG="experiments/analyses/logs"
mkdir -p "$LOG"

step() {
  echo "[$(date +%T)] start $1"
  if "$2" -u "experiments/analyses/$3" > "$LOG/$1.log" 2>&1; then
    echo "[$(date +%T)] done  $1"
  else
    echo "[$(date +%T)] FAILED $1 (see $LOG/$1.log)"
  fi
}

declare -A SCRIPT=(
  [01]=01_donor_splits.py
  [01b]=01b_donor_size.py
  [02]=02_dispersion.py
  [03]=03_tree_sensitivity.py
  [03b]=03b_dag.py
  [04]=04_empty_reports.py
  [05]=05_heldout_celltype.py
  [06]=06_scconform_small_alpha.py
  [07]=07_loss_ablation.py
  [08]=08_w_pareto.py
  [09]=09_tables.py
  [11]=11_main_figure_rows.py
  [12a]=12a_scvi_scores.py
  [12b]=12b_batch_eval.py
)

STEPS=${*:-01 01b 02 03 03b 04 05 06 07 08 12a 12b 09 11}
for s in $STEPS; do
  if [ "$s" = 05 ]; then
    step "$s" "$PY_SKLEARN" "${SCRIPT[$s]}"
  elif [ "$s" = 12a ]; then
    step "$s" "$PY_GPU" "${SCRIPT[$s]}"
  elif [ "$s" = 06 ]; then
    for task in check_0.005 check_low window_0.01; do
      echo "[$(date +%T)] start 06 ($task)"
      "$PY" -u "experiments/analyses/${SCRIPT[06]}" --task "$task" > "$LOG/06_${task}.log" 2>&1 \
        && echo "[$(date +%T)] done  06 ($task)" \
        || echo "[$(date +%T)] FAILED 06 ($task) (see $LOG/06_${task}.log)"
    done
  else
    step "$s" "$PY" "${SCRIPT[$s]}"
  fi
done
