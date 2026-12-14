"""Persistence controls, stale transfer leakage, and prediction locking."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rc.analysis.p1.bootstrap import risk_difference_ci
from rc.analysis.p1.classify import EndpointLabel, classify_generation
from rc.analysis.p1.dataset import capacity_report, enumerate_family_space
from rc.analysis.p1.persistence import label_dead_generations, wide_labels
from rc.analysis.p1.predictors import freeze_predictors, locked_predictions_template

ANALYSIS = Path.home() / "Documents/ChatGPT/Computational Reasoning/analysis_phase1_2026-12-14"
RESULTS = Path.home() / "Projects/rc_notes/results"


@pytest.fixture(scope="module")
def generated() -> pd.DataFrame:
    path = ANALYSIS / "generated.csv"
    if not path.exists():
        pytest.skip("generated.csv unavailable")
    return pd.read_csv(path)


def test_wide_labels_cover_320(generated):
    dead = label_dead_generations(generated)
    labels = wide_labels(dead)
    assert len(labels) == 320
    assert set(labels.columns) >= {"SFT", "DPO", "final", "family_id"}
    assert set(labels["DPO"].unique()) <= {e.value for e in EndpointLabel}


def test_risk_difference_ci_shape():
    df = pd.DataFrame(
        {
            "family_id": ["a", "a", "b", "b", "c", "c"],
            "SFT": [1, 0, 1, 0, 1, 0],
            "final": [1, 0, 1, 0, 0, 0],
        }
    )
    rd = risk_difference_ci(df, outcome="final", exposure="SFT", n_boot=200, seed=1)
    assert rd["n1"] == 3 and rd["n0"] == 3
    assert rd["lo"] is not None and rd["hi"] is not None


def test_capacity_dev_unused_is_small():
    blocked = set()
    # Without blocked, d0-1 DEV should be large; with a synthetic block of all but 42, check enumeration works
    space = enumerate_family_space([0, 1])
    assert len(space) == 1792
    cap = capacity_report(blocked)
    assert cap["panel_a_same_distribution"]["dev_unused"] > 40
    assert cap["panel_b_harder_generalisation"]["overlap_with_blocked"] == 0


def test_prediction_lock_excludes_final(generated):
    forecast = ANALYSIS / "forecast.csv"
    if not forecast.exists():
        pytest.skip("forecast unavailable")
    df = pd.read_csv(forecast)
    models = freeze_predictors(df)
    # Build a fake pre-final frame without final
    items = df.drop(columns=["final"]).copy()
    locked = locked_predictions_template(models, items)
    assert "final" not in locked.columns
    assert "plus" in locked.columns
    assert np.isfinite(locked["plus"]).all()


def test_classify_invalid_missing():
    assert classify_generation(None, 1, 2) == EndpointLabel.INVALID
