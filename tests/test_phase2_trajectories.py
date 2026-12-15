"""Phase 2 trajectory grouping — multiclass labels before collapse."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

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
        TrajectoryGroup.TEMP_CORRECTION_THEN_RELAPSE
    )
    assert assign_group({"SFT": "assigned", "DPO": "correct", "final": "correct"}) == (
        TrajectoryGroup.STABLE_RECOVERY
    )
    assert assign_group({"SFT": "correct", "DPO": "correct", "final": "correct"}) == (
        TrajectoryGroup.STABLE_CORRECTNESS
    )
    assert assign_group({"SFT": "other", "DPO": "other", "final": "other"}) == (
        TrajectoryGroup.OTHER_ERROR
    )


def test_historical_counts_match_phase1_inventory():
    if not LABELS.is_file():
        return
    rows = load_historical_dead_labels(LABELS)
    summary = summary_table(rows)
    assert summary["n"] == 320
    assert summary["groups_all"]["persistent_assigned_error"] == 177
    assert summary["groups_all"]["temp_correction_then_relapse"] == 37
    assert summary["groups_all"]["stable_recovery"] == 3
    assert summary["groups_all"]["stable_correctness"] == 57
    assert summary["classic_relapse_sft_assigned_among_dpo_correct"] == 31
    assert "retrospective" in summary["claim_boundary"]


def test_from_wide_retains_multiclass_before_group():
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
            }
        ]
    )
    rows = from_wide_frame(df)
    assert rows[0].labels["DPO"] == "correct"
    assert rows[0].group == TrajectoryGroup.TEMP_CORRECTION_THEN_RELAPSE
