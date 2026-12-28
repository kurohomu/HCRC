"""Tests for the per-rep summary aggregation."""
from __future__ import annotations

import pytest

from conformal.metrics import summarize


def _row(method: str, alpha: float, risk: float, *, n_test: int = 100, calibration_rule: str = "paper") -> dict:
    return {
        "method": method,
        "alpha": alpha,
        "risk": risk,
        "n_test": n_test,
        "calibration_rule": calibration_rule,
        "mean_reported_nodes": 1.0,
        "mean_covered_leaves": 1.0,
        "mean_summary_complexity": 1.0,
        "internal_node_fraction": 0.0,
        "root_fraction": 0.0,
    }


def test_summarize_groups_by_method_alpha_rule():
    rows = [
        _row("top1", 0.1, 0.10),
        _row("top1", 0.1, 0.12),
        _row("top1", 0.05, 0.04),
        _row("topk", 0.1, 0.02),
    ]
    summary = summarize(rows)
    by_key = {(item["method"], item["alpha"]): item for item in summary}

    assert len(summary) == 3
    assert by_key[("top1", 0.1)]["reps"] == 2
    assert by_key[("top1", 0.1)]["mean_risk"] == pytest.approx(0.11)
    assert by_key[("top1", 0.1)]["total_test_n"] == 200
    assert by_key[("top1", 0.05)]["reps"] == 1
    assert by_key[("topk", 0.1)]["mean_risk"] == pytest.approx(0.02)


def test_summarize_marks_controlled_correctly():
    summary = summarize([_row("X", 0.1, 0.08), _row("X", 0.1, 0.05)])
    assert summary[0]["mean_risk_controlled"] is True
    assert summary[0]["mean_risk_minus_alpha"] == pytest.approx(-0.035)

    summary = summarize([_row("Y", 0.1, 0.15), _row("Y", 0.1, 0.20)])
    assert summary[0]["mean_risk_controlled"] is False
