"""Phase 2 trajectory grouping — corrected taxonomy."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from rc.exp.phase2.panel_trajectories import reconstruct_all
from rc.exp.phase2.trajectories import (
    TrajectoryGroup,
    assign_group,
    from_wide_frame,
    load_historical_dead_labels,
    summary_table,
)

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "research/p1/outputs/persistence/dead_labels.csv"


def test_assign_group_definitions():
    assert assign_group({"SFT": "assigned", "DPO": "assigned", "final": "assigned"}) == (
        TrajectoryGroup.PERSISTENT_ASSIGNED_ERROR
    )
    assert assign_group({"SFT": "assigned", "DPO": "correct", "final": "assigned"}) == (
        TrajectoryGroup.TRUE_RECURRENCE
    )
    assert assign_group({"SFT": "correct", "DPO": "correct", "final": "assigned"}) == (
        TrajectoryGroup.NEWLY_INTRODUCED_ASSIGNED_ERROR
    )
    assert assign_group({"SFT": "assigned", "DPO": "correct", "final": "correct"}) == (
        TrajectoryGroup.DURABLE_RECOVERY
    )
    assert assign_group({"SFT": "correct", "DPO": "correct", "final": "correct"}) == (
        TrajectoryGroup.STABLE_CORRECTNESS
    )
    assert assign_group({"SFT": "other", "DPO": "other", "final": "other"}) == (
        TrajectoryGroup.OTHER_MULTICLASS
    )
    # Never collapse other into correct paths
    assert assign_group({"SFT": "assigned", "DPO": "other", "final": "assigned"}) == (
        TrajectoryGroup.OTHER_MULTICLASS
    )


def test_historical_classic_recurrence_31_and_newly_introduced_6():
    if not LABELS.is_file():
        return
    rows = load_historical_dead_labels(LABELS)
    summary = summary_table(rows)
    assert summary["n"] == 320
    assert summary["true_recurrence_among_dpo_correct"] == 31
    assert summary["newly_introduced_assigned_error_among_dpo_correct"] == 6
    assert summary["groups_all"]["true_recurrence"] == 31
    assert summary["groups_all"]["newly_introduced_assigned_error"] == 6


def test_panel_reconstruction_available_and_unpooled():
    report = reconstruct_all()
    assert report["pooling_policy"].startswith("FORBIDDEN")
    assert report["historical"]["matches_expected"]["true_recurrence_n31"] is True
    assert report["historical"]["matches_expected"]["newly_introduced_n6"] is True
    assert report["panel_a"]["available"] is True
    assert report["panel_b"]["available"] is True
    assert report["panel_a"]["summary"]["n"] == 1000
    assert report["panel_b"]["summary"]["n"] == 1000
    # Structural breakdowns present
    assert report["panel_a"]["by_tier"]
    assert report["panel_a"]["by_template"]


def test_from_wide_retains_gens_and_labels():
    df = pd.DataFrame(
        [
            {
                "pair_id": "a",
                "family_id": "f1",
                "SFT": "assigned",
                "DPO": "correct",
                "final": "assigned",
                "assigned": 7,
                "base": 3,
                "gen_SFT": 7,
                "gen_DPO": 3,
                "gen_final": 7,
            }
        ]
    )
    rows = from_wide_frame(df)
    assert rows[0].gens["DPO"] == 3
    assert rows[0].group == TrajectoryGroup.TRUE_RECURRENCE
