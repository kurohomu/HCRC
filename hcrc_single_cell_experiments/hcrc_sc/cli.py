"""Unified command-line entry point for HCRC single-cell experiments."""
from __future__ import annotations

import argparse
import sys

from . import calibration, data_sources, experiments, losses, methods, metrics, model, ontology, preprocessing, splits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hcrc-sc")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("data-sources", help="Create manifests and acquire public atlas sources")
    subparsers.add_parser("ontology", help="Build a dataset-specific Cell Ontology tree")
    subparsers.add_parser("preprocess", help="Standardize and preprocess AnnData files")
    subparsers.add_parser("splits", help="Create donor-blocked train/calibration/test splits")
    subparsers.add_parser("train", help="Train the base single-cell annotator")
    subparsers.add_parser("calibrate", help="Fit temperature scaling and calibrated probabilities")
    subparsers.add_parser("methods", help="Run Step 8 prediction-set methods")
    subparsers.add_parser("losses", help="Compute Step 9 loss functions")
    subparsers.add_parser("metrics", help="Compute Step 10 benchmark metrics")
    subparsers.add_parser("experiments", help="Compute main manuscript experiment summaries")

    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        parser.print_help()
        return 2

    command = argv[0]
    if command == "data-sources":
        sys.argv = ["hcrc-sc data-sources", *argv[1:]]
        return data_sources.main()
    if command == "ontology":
        sys.argv = ["hcrc-sc ontology", *argv[1:]]
        return ontology.main()
    if command == "preprocess":
        sys.argv = ["hcrc-sc preprocess", *argv[1:]]
        return preprocessing.main()
    if command == "splits":
        sys.argv = ["hcrc-sc splits", *argv[1:]]
        return splits.main()
    if command == "train":
        sys.argv = ["hcrc-sc train", *argv[1:]]
        return model.main()
    if command == "calibrate":
        sys.argv = ["hcrc-sc calibrate", *argv[1:]]
        return calibration.main()
    if command == "methods":
        sys.argv = ["hcrc-sc methods", *argv[1:]]
        return methods.main()
    if command == "losses":
        sys.argv = ["hcrc-sc losses", *argv[1:]]
        return losses.main()
    if command == "metrics":
        sys.argv = ["hcrc-sc metrics", *argv[1:]]
        return metrics.main()
    if command == "experiments":
        sys.argv = ["hcrc-sc experiments", *argv[1:]]
        return experiments.main()

    parser.parse_args(argv)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
