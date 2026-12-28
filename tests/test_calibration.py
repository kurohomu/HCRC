"""Tests for calibration helpers (allowed misses and threshold calibration)."""
from __future__ import annotations

import numpy as np
import pytest

from conformal.calibration import allowed_misses, calibrate_threshold_from_true_scores


def test_allowed_misses_paper_rule():
    # ceil((n+1)*alpha) - 1
    assert allowed_misses(100, 0.1, rule="paper") == 10  # ceil(10.1)-1
    assert allowed_misses(20, 0.05, rule="paper") == 1  # ceil(1.05)-1
    assert allowed_misses(50, 0.2, rule="paper") == 10  # ceil(10.2)-1


def test_allowed_misses_strict_rule_at_least_as_strict():
    for n, alpha in [(100, 0.1), (50, 0.2), (20, 0.05)]:
        assert allowed_misses(n, alpha, rule="strict") <= allowed_misses(n, alpha, rule="paper")


def test_allowed_misses_monotone_in_alpha():
    for n in (10, 100, 1000):
        previous = -1
        for alpha in (0.01, 0.05, 0.1, 0.2, 0.5):
            current = allowed_misses(n, alpha, rule="paper")
            assert current >= previous
            previous = current


def test_allowed_misses_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        allowed_misses(0, 0.1)
    with pytest.raises(ValueError):
        allowed_misses(10, 0.0)
    with pytest.raises(ValueError):
        allowed_misses(10, 0.1, correction=0)


def test_calibrate_threshold_increases_as_alpha_grows():
    """Larger alpha tolerates more misses, so a higher (stricter) threshold suffices."""
    rng = np.random.default_rng(0)
    scores = rng.uniform(0.0, 1.0, size=200)
    thresholds = [
        calibrate_threshold_from_true_scores(scores, alpha)[0]
        for alpha in (0.01, 0.05, 0.1, 0.2, 0.5)
    ]
    for previous, current in zip(thresholds, thresholds[1:]):
        assert current >= previous - 1e-9
