"""End-to-end smoke test that the pipeline runs and produces well-formed rows."""
from __future__ import annotations

from conformal.datasets import SimulationDatasetProvider
from conformal.models import PrecomputedScoreModel
from conformal.nonconformity import NonconformityConfig
from conformal.pipeline import ExperimentResult, run_one_experiment
from conformal.simulation import SimulationParams
from experiments.runner import ValidityExperimentParams


def test_run_one_experiment_smoke():
    sim_params = SimulationParams(n_cal=200, n_test=300)
    params = ValidityExperimentParams(
        simulation=sim_params,
        alpha_grid=(0.1,),
        reps=1,
        seed=0,
        methods=("top1", "leaf_crc"),
        nonconformity=NonconformityConfig(),
    )
    provider = SimulationDatasetProvider(sim_params)

    result = run_one_experiment(params, provider, PrecomputedScoreModel, rep=0)

    assert isinstance(result, ExperimentResult)
    assert result.rep == 0
    assert len(result.rows) == 2  # 2 methods × 1 alpha
    assert {row["method"] for row in result.rows} == {"top1", "leaf_crc"}
    for row in result.rows:
        assert 0.0 <= row["risk"] <= 1.0
        assert row["alpha"] == 0.1
        assert row["rep"] == 0
        assert row["n_cal"] == 200
        assert row["n_test"] == 300
