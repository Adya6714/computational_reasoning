"""Dataset capacity, leakage guards, and prediction-lock rules."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from rc.analysis.p1.dataset import audit_panel, capacity_report, load_blocked_families
from rc.analysis.p1.paths import default_paths
from rc.analysis.p1.predictors import freeze_predictors, load_eligible_cohort, locked_predictions_template
from rc.gen.splits import split_of_family

OUT = Path(__file__).resolve().parents[1] / "research" / "p1" / "outputs" / "datasets"


def test_capacity_matches_known_dev_residual():
    paths = default_paths()
    if not paths.item_trajectories.exists():
        pytest.skip("phase0 trajectories unavailable")
    blocked = load_blocked_families(paths)
    cap = capacity_report(blocked)
    assert cap["panel_a_same_distribution"]["dev_unused"] == 42
    assert cap["panel_a_same_distribution"]["train_unused"] == 740
    assert cap["panel_b_harder_generalisation"]["overlap_with_blocked"] == 0


@pytest.mark.parametrize("panel", ["panel_a", "panel_b"])
def test_built_panels_pass_audit_and_no_test_split(panel):
    panel_dir = OUT / panel
    if not (panel_dir / "main" / "roster.csv").exists():
        pytest.skip(f"{panel} not built")
    paths = default_paths()
    blocked = load_blocked_families(paths)
    audit = audit_panel(panel_dir, blocked)
    assert audit["ok"], audit["issues"]
    rost = pd.read_csv(panel_dir / "main" / "roster.csv")
    assert len(rost) == 1000
    assert all(split_of_family(f) != "test" for f in rost.family_id)
    assert len(set(rost.family_id) & blocked) == 0


def test_panel_a_same_distractors():
    rost = OUT / "panel_a" / "main" / "roster.csv"
    if not rost.exists():
        pytest.skip("panel_a missing")
    df = pd.read_csv(rost)
    assert set(df.distractors.astype(int)) <= {0, 1}
    assert df.split.nunique() == 1 and df.split.iloc[0] == "train"


def test_panel_b_shifted_distractors():
    rost = OUT / "panel_b" / "main" / "roster.csv"
    if not rost.exists():
        pytest.skip("panel_b missing")
    df = pd.read_csv(rost)
    assert set(df.distractors.astype(int)) <= {2, 3, 4, 5}
    assert set(df.distractors.astype(int)).isdisjoint({0, 1})


def test_locked_predictions_reject_final_column():
    paths = default_paths()
    if not (paths.analysis_dir / "forecast.csv").exists():
        pytest.skip("forecast unavailable")
    df = load_eligible_cohort(paths)
    models = freeze_predictors(df)
    with pytest.raises(ValueError, match="final"):
        locked_predictions_template(models, df)


def test_capacity_report_file_written():
    path = OUT / "capacity_report.json"
    if not path.exists():
        pytest.skip("capacity report missing")
    cap = json.loads(path.read_text())
    assert "panel_a_same_distribution" in cap
