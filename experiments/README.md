# Experiments

This directory organizes all benchmark, single-cell, sensitivity, and figure scripts for the HCRC paper.

## Structure

- **`simulations/`** — Controlled tree-structured simulations and parameter sweeps driven by TOML configs (`src/experiments/`):
  - `validity_baseline/`, `validity_alpha/`, `complexity/`, `ncal_sensitivity/`
  - Parameter sweeps: `sweep_alpha/`, `sweep_w/`, `sweep_n_cal/`, `sweep_delta_leaf/`, `sweep_sigma/`, `sweep_prior_gamma/`, `sweep_domain_shift/`, `sweep_nonconformity/`
- **`single_cell/`** — Real single-cell atlas experiments on HLCA (107,746 cells, 50 types) and Tabula Sapiens (Lung & Heart):
  - `hlca_full/`, `hlca_validity_alpha/`, `tabula_sapiens_lung/`, `tabula_sapiens_heart/`
  - `domain_shift/` (leave-one-study-out and target-calibrated transfer), `popv_baseline/`, `triage_curation/`
  - `w_sensitivity/`, `tree_mismatch/`, `class_conditional/`, `conditional_coverage/`, `efficiency/`
  - `configs/` — TOML configs for single-cell CLI runs (`python -m experiments.single_cell`) and a user-data template (`real_data_template/`)
- **`analyses/`** — Extended analyses on exchangeable units (donor/study splits & donor-level CRC), multi-node dispersion, alternative DAG-to-tree reductions, exact DAG integer programming, no-calls and withheld cell types, strict-alpha `scConform`, graded losses, and `scVI` batch correction. See [analyses/README.md](analyses/README.md).
- **`figures/`** — Publication figure generation scripts (`render_all.py`, shared styling in `style.py`, and individual figure scripts).

## Running TOML-Driven Experiments

Run from the repository root:

```bash
# Single simulation or sweep
bash experiments/simulations/sweep_w/run.sh

# Dry-run a sweep without executing
python -m experiments.sweep --config experiments/simulations/sweep_w/config.toml --dry-run

# Plot existing results
bash experiments/simulations/sweep_w/plot.sh
```

Compared methods available in the pipeline (`src/conformal/pipeline.py`):
- `top1`, `topk`
- `maxprob_uncertainty`, `margin_uncertainty`, `entropy_uncertainty`
- `leaf_crc`, `hcrc_compress`, `hcrc_cover`
- `scconform` (official R/Bioconductor implementation via `SCCONFORM_RSCRIPT`)

Supported non-conformity scores: `thr` (`1 - p_y`), `aps`, and `raps`.

## Running Publication Figures

```bash
python experiments/figures/render_all.py --check-only
python experiments/figures/render_all.py
```

Outputs are written to `figures/` at the repository root (gitignored).
