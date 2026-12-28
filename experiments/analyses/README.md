# Extended Sensitivity and Diagnostic Analyses

Additional analyses on the HLCA benchmark (reading the same cached HLCA scores, ontology tree, and calibration code as `experiments/single_cell/hlca_full/`).

## Scripts

| Step | Topic | Description |
|---|---|---|
| `01`, `01b` | Exchangeable unit | Donor- and study-blocked splits; per-donor miss rates and donor-level CRC |
| `02` | Multi-node dispersion | Tree distance, LCA, and cross-compartment frequency of multi-node reports |
| `03`, `03b` | Ontology structure | Alternative DAG-to-tree rules, HLCA expert tree, and exact DAG antichain cover via integer programming |
| `04` | Empty reports (no-calls) | Enrichment for annotation errors, depth/study stratification, and never-empty variant |
| `05` | Unseen cell types | Retraining without held-out cell types and inspecting report behavior |
| `06` | `scConform` at strict $\alpha$ | Official `scConform` evaluation at $\alpha = 0.01$ and default-grid check at $\alpha = 0.005$ |
| `07` | Alternative CRC losses | Graded tree-distance loss and binary compartment-miss loss |
| `08` | Weight $w$ trade-off | Empirical nodes-vs-leaves frontier across $w \in [0, 0.9]$ at strict $\alpha$ |
| `09`, `11`, `13` | Tables and figures | Generate supplementary tables and panel figures from `results/` |
| `12a`, `12b` | Batch correction (`scVI`) | Train matched `scVI` representations with/without study batch covariate and evaluate LOSO risk |

## Running

From the repository root:

```bash
# Run all steps sequentially
bash experiments/analyses/run_all.sh

# Run selected steps
bash experiments/analyses/run_all.sh 02 07
```

Environment overrides supported by `run_all.sh`:
- `PYTHON` (default: `python`) — Python interpreter for core steps
- `PYTHON_SKLEARN` (default: `$PYTHON`) — environment with `scikit-learn` for step `05`
- `PYTHON_GPU` (default: `$PYTHON`) — environment with GPU PyTorch + `scvi-tools` for step `12a`
- `SCCONFORM_RSCRIPT` (default: `Rscript`) — R >= 4.6 executable with `scConform` installed for step `06`
- `REV1_REPS=1` — fast single-split smoke run
