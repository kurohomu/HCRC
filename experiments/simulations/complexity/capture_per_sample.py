"""Capture per-sample reported-node counts at a fixed alpha (for Figure 3 panel b).

Runs one rep on the simulated dataset, executes each method, and records
`len(reported_nodes)` per test sample for each method. Output CSV columns:
``method, sample_idx, n_reported_nodes``.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from conformal.datasets import SimulationDatasetProvider
from conformal.methods import build_method
from conformal.models import PrecomputedScoreModel
from conformal.nonconformity import NonconformityConfig
from conformal.simulation import SimulationParams

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Cfg:
    seed: int = 0
    alpha_grid: tuple[float, ...] = (0.1,)
    w: float = 0.5
    topk_k: int = 5
    calibration_rule: str = "paper"
    nonconformity: NonconformityConfig = field(default_factory=NonconformityConfig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--methods", nargs="+",
                        default=["topk", "leaf_crc", "scconform", "hcrc_compress", "hcrc_cover"])
    parser.add_argument("--out", type=Path,
                        default=Path("experiments/simulations/complexity/results/per_sample_sizes.csv"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    sim = SimulationParams(n_cal=500, n_test=2000)
    provider = SimulationDatasetProvider(sim)
    dataset = provider.generate(seed=args.seed)

    model = PrecomputedScoreModel().fit(dataset)
    cal_scores = model.predict_scores(dataset, "cal")
    test_scores = model.predict_scores(dataset, "test")

    cfg = Cfg(alpha_grid=(args.alpha,))
    rows = []
    for method_name in args.methods:
        method = build_method(method_name, cfg)
        method.fit(cal_scores, dataset.cal.labels, dataset, args.alpha)
        predictions = method.predict(test_scores)
        for idx, nodes in enumerate(predictions.reported_nodes):
            rows.append({
                "method": method.name,
                "sample_idx": idx,
                "n_reported_nodes": len(nodes),
            })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["method", "sample_idx", "n_reported_nodes"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.out} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
