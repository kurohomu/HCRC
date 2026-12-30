# HCRC: Hierarchical Conformal Risk Control for Ontology-Guided Cell-Type Annotation

Official implementation and experiment suite for **Hierarchical Conformal Risk Control for Ontology-Guided Cell-Type Annotation** (*Bioinformatics*, 2026; Yuanjie Zou, Yunpeng Xu, and Zhi Wei — New Jersey Institute of Technology).

HCRC separates statistical risk calibration from hierarchical reporting on the Cell Ontology:

1. **Calibration** — calibrate a leaf-level conformal risk control threshold $\hat{\lambda}$ for a target risk $\alpha$ under any bounded leaf-cover-monotone loss.
2. **Compression** — summarize each calibrated leaf set as the exact minimum-cost ontology antichain minimizing $\mathcal{J}(S) = w\,|S| + (1 - w)\,|\mathrm{LC}(S)|$ in linear time on a tree (or via integer programming on the ontology DAG).

## Repository Layout

```text
HCRC/
├── src/
│   ├── conformal/                   # Core Python library (tree ops, CRC calibration, DP compression, baselines, metrics)
│   └── experiments/                 # TOML-driven CLI runners (validity, sweep, single_cell, plot)
├── tests/                           # Unit and pipeline smoke tests
├── experiments/
│   ├── simulations/                 # Controlled simulation benchmarks and parameter sweeps
│   ├── single_cell/                 # HLCA, Tabula Sapiens, popV, domain shift, triage, and sensitivity scripts
│   ├── analyses/                    # Donor/study splits, DAG IP solver, scVI batch correction, graded losses, scConform
│   └── figures/                     # Manuscript figure scripts (render_all.py)
└── hcrc_single_cell_experiments/    # Single-cell preprocessing, ontology construction, and split utilities (hcrc_sc)
```

## Installation

Requires Python >= 3.9. From the repository root:

```bash
pip install -e .              # core library (numpy, scipy, pandas, matplotlib, tomli)
pip install -e ".[figures]"   # pyarrow, seaborn for manuscript figures
pip install -e ".[torch]"     # PyTorch MLP score model
pip install -e ".[popv]"      # popV and scanpy for single-cell baselines
pip install -e ".[dev]"       # pytest for running the test suite
```

### Optional: `scConform` R/Bioconductor Baseline

The `scconform` comparator in `src/conformal/scconform.py` calls the official R/Bioconductor `scConform` package (Corbetta et al., 2026), which requires **R >= 4.6** (Bioconductor 3.23) with `igraph` and `scConform` installed. Point `SCCONFORM_RSCRIPT` at that `Rscript` executable before running experiments that include `scconform`:

```bash
export SCCONFORM_RSCRIPT=/path/to/Rscript
```

## Quickstart

```python
import numpy as np
from conformal.tree import Tree
from conformal.calibration import calibrate_leaf_threshold
from conformal.compress import compress

# Build a small ontology tree: root -> {immune -> {t_cell, b_cell}, epithelial}
tree = Tree(
    parent={"root": None, "immune": "root", "epithelial": "root", "t_cell": "immune", "b_cell": "immune"},
    children={"root": ["immune", "epithelial"], "immune": ["t_cell", "b_cell"]},
    root="root",
    leaves=["t_cell", "b_cell", "epithelial"],
)

# Given calibration scores P_cal (n_cal x K) aligned with tree.leaves and true indices y_cal,
# calibrate the score threshold for target risk alpha = 0.05 and compress a test cell's leaf set:
threshold, info = calibrate_leaf_threshold(P_cal, y_cal, alpha=0.05)
leaf_set = frozenset(tree.leaves[i] for i in np.where(p_test >= threshold)[0])
report_nodes, cost = compress(tree, leaf_set, w=0.5)
```

## Running Tests

```bash
pytest
```

The `scConform` parity test (`tests/test_scconform.py`) is skipped automatically when `SCCONFORM_RSCRIPT` is not set.

## Reproducing Experiments & Figures

### Simulations & Sweeps

Each directory under `experiments/simulations/` contains a `config.toml`, `run.sh`, and `plot.sh`:

```bash
bash experiments/simulations/validity_baseline/run.sh
bash experiments/simulations/sweep_alpha/run.sh
```

Or invoke the CLI runners directly:

```bash
python -m experiments.validity    --config experiments/simulations/validity_baseline/config.toml
python -m experiments.sweep       --config experiments/simulations/sweep_alpha/config.toml
python -m experiments.single_cell --config experiments/single_cell/configs/hlca_pilot_precomputed/config.toml
```

See [experiments/README.md](experiments/README.md) for the full list of simulation, single-cell, and sensitivity experiments.

### Manuscript Figures

Lightweight summary tables and the UMAP cache needed for the main manuscript figures are tracked in this repository. To check inputs and render figures into `figures/`:

```bash
python experiments/figures/render_all.py --check-only
python experiments/figures/render_all.py
# Render specific figures:
python experiments/figures/render_all.py --only fig2 fig3 fig5 fig8
```

> **Note:** Figure 4 (`fig6_popv_triage.py`) also reads two per-cell triage CSVs (`hcrc_single_cell_experiments/results/main/experiment5_per_cell_triage_scores.csv` and `hcrc_single_cell_experiments/metrics/hlca_pilot_10000/seed_0/per_cell_metrics.csv`) generated by the single-cell pipeline below.

## External Datasets & Cell Ontology

Raw single-cell atlases and the full Cell Ontology file (`cl.obo`) are excluded from git due to size:

- **Human Lung Cell Atlas (HLCA)**: CELLxGENE collection [6f6d381a-7701-4781-935c-db10d30de293](https://cellxgene.cziscience.com/collections/6f6d381a-7701-4781-935c-db10d30de293) (`hlca_full.h5ad`) -> place under `hcrc_single_cell_experiments/data_raw/hlca/hlca_full.h5ad`.
- **Tabula Sapiens (Lung & Heart)**: CELLxGENE Tabula Sapiens release -> place under `hcrc_single_cell_experiments/data_raw/tabula_sapiens/`.
- **Cell Ontology (`cl.obo`)**: OBO Foundry (<http://purl.obolibrary.org/obo/cl.obo>) -> place at `hcrc_single_cell_experiments/ontology/cl.obo`.

Pre-built tree JSON files for HLCA and Tabula Sapiens are already included in `hcrc_single_cell_experiments/ontology/`.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`):

```bibtex
@article{zou2026hcrc,
  title   = {Hierarchical Conformal Risk Control for Ontology-Guided Cell-Type Annotation},
  author  = {Zou, Yuanjie and Xu, Yunpeng and Wei, Zhi},
  journal = {Bioinformatics},
  year    = {2026}
}
```

## License

Released under the [MIT License](LICENSE).
