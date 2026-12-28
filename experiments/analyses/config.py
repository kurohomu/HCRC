"""Settings shared by every step of the revision-1 reviewer analyses.

The defaults match the submitted paper (HLCA 32,345-cell pool, 50 cell-level re-partitions,
w = 0.5, threshold score, the repository's default calibration rule), so the new analyses sit next
to the published numbers without changing them.
"""
import os
from pathlib import Path

HLCA_ROOT = Path("hcrc_single_cell_experiments")
DATASET = "hlca_full_125k"
RESULTS = Path(os.environ.get("REV1_RESULTS", "experiments/analyses/results"))

REPS = int(os.environ.get("REV1_REPS", 50))   # re-partitions, as in the paper (override for quick tests)
CAL_FRACTION = 0.5            # half of the pool calibrates, half is tested
W = 0.5                       # summary weight
ALPHAS = [0.005, 0.01, 0.025, 0.05, 0.1, 0.2]

# Step 05: cell types removed from training to act as unseen types.
HELDOUT_TYPES = [
    "elicited macrophage",               # close relatives in the reference (other macrophages)
    "CD8-positive, alpha-beta T cell",   # relatives: CD4 T cells, NK cells
    "mesothelial cell",                  # no close relative in the reference
]
HELDOUT_ALPHAS = [0.01, 0.05, 0.1]
HELDOUT_REPS = int(os.environ.get("REV1_HELDOUT_REPS", 10))
HELDOUT_MAX_ITER = int(os.environ.get("REV1_MAX_ITER", 2000))   # the paper's setting; lower only for quick tests
