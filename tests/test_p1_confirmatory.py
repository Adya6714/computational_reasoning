"""CPU confirmatory-analysis unit tests (no GPU; archive optional)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rc.analysis.p1.bootstrap import PRED_SEED, paired_brier_diff_ci
from rc.analysis.p1.classify import EndpointLabel, classify_generation
from rc.analysis.p1.confirmatory import (
    ARCHIVE_SHA256_EXPECTED,
    average_precision,
    odds_ratio,
    primary_analysis,
    reliability_curve,
    verify_archive,
)
from rc.analysis.p1.logistic import brier


def test_classify_assigned_correct_other_invalid():
    assert classify_generation(7, 7, 3) == EndpointLabel.ASSIGNED
    assert classify_generation(3, 7, 3) == EndpointLabel.CORRECT
    assert classify_generation(9, 7, 3) == EndpointLabel.OTHER
    assert classify_generation(None, 7, 3) == EndpointLabel.INVALID
    assert classify_generation(7, 7, 7) == EndpointLabel.INVALID


def test_average_precision_perfect():
    y = np.array([0.0, 1.0, 0.0, 1.0])
    p = np.array([0.1, 0.9, 0.2, 0.8])
    assert average_precision(y, p) == pytest.approx(1.0)


def test_reliability_curve_bins():
    y = np.array([0.0, 0.0, 1.0, 1.0])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    curve = reliability_curve(y, p, n_bins=2)
    assert len(curve) == 2
    assert sum(c["n"] for c in curve) == 4


def test_odds_ratio_and_haldane():
    assert odds_ratio(31, 34, 6, 64) > 1
    # Zero cell uses continuity correction and remains finite.
    assert np.isfinite(odds_ratio(10, 10, 0, 10))


def test_primary_analysis_synthetic_ci_excludes_zero():
    rng = np.random.default_rng(0)
    n = 120
    families = np.array([f"f{i // 3}" for i in range(n)])
    y = rng.binomial(1, 0.4, size=n).astype(float)
    # M4 much better than M3
    p3 = np.clip(y * 0.2 + 0.4 + rng.normal(0, 0.05, n), 0.01, 0.99)
    p4 = np.clip(y * 0.8 + 0.1 + rng.normal(0, 0.05, n), 0.01, 0.99)
    cohort = pd.DataFrame(
        {
            "family_id": families,
            "y": y,
            "p_features": p3,
            "p_plus": p4,
        }
    )
    out = primary_analysis(cohort, n_boot=500)
    assert out["absolute_improvement"] == pytest.approx(brier(y, p3) - brier(y, p4))
    assert out["ci_excludes_zero"] is True
    assert "SUPPORT" in out["preregistered_hypothesis_verdict"]


def test_paired_brier_seed_deterministic():
    y = np.array([0.0, 1.0, 0.0, 1.0, 1.0, 0.0])
    a = np.array([0.2, 0.7, 0.3, 0.6, 0.8, 0.4])
    b = np.array([0.1, 0.9, 0.2, 0.8, 0.85, 0.15])
    fam = np.array(["a", "a", "b", "b", "c", "c"])
    r1 = paired_brier_diff_ci((a - y) ** 2, (b - y) ** 2, fam, n_boot=200, seed=PRED_SEED)
    r2 = paired_brier_diff_ci((a - y) ** 2, (b - y) ** 2, fam, n_boot=200, seed=PRED_SEED)
    assert r1 == r2


def test_archive_hash_when_present():
    archive = Path.home() / "Projects/rc_notes/results/p1_production_3b47527/results.tgz"
    if not archive.exists():
        pytest.skip("production archive not available")
    got = verify_archive(archive)
    assert got["match"] is True
    assert got["sha256"] == ARCHIVE_SHA256_EXPECTED
