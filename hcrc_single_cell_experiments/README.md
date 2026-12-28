# Single-Cell Data & Ontology Utilities (`hcrc_sc`)

Companion package providing single-cell atlas preprocessing, Cell Ontology (`cl.obo`) parsing and tree reduction, donor-level split construction, and base annotator training/temperature scaling for the HLCA and Tabula Sapiens benchmarks.

## Layout

- `hcrc_sc/` — Python package (`ontology.py`, `preprocessing.py`, `splits.py`, `model.py`, `calibration.py`, `methods.py`, `metrics.py`, `losses.py`, `experiments.py`, `cli.py`).
- `configs/` — YAML configuration files for datasets, preprocessing, splits, calibration, and experiments.
- `ontology/` — Pre-built reduced tree JSONs (`hlca_full_125k_tree.json`, `hlca_pilot_10000_tree.json`, `tabula_sapiens_lung_tree.json`, `tabula_sapiens_heart_tree.json`) and label-to-CL mappings. Download `cl.obo` from OBO Foundry (<http://purl.obolibrary.org/obo/cl.obo>) to rebuild trees from scratch.
- `tables/` — Compact summary CSV tables reported in the manuscript.

Heavy raw/processed `.h5ad` files, splits, models, logits, calibrated probabilities, and per-cell metric tables (`data_raw/`, `data_processed/`, `splits/`, `models/`, `logits/`, `calibrated_probs/`, `prediction_sets/`, `metrics/`, `results/`, `logs/`) are excluded from git.

## Install

```bash
pip install -e hcrc_single_cell_experiments/
```
