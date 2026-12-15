"""Behavioural trajectory groups from exact multiclass generation labels.

Retain full multiclass labels before constructing groups. Panel A/B outcomes are
retrospective only — never treat as fresh confirmation for new hypotheses.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

import pandas as pd

from rc.analysis.p1.classify import EndpointLabel, classify_generation

STAGE_COLS = ("SFT", "DPO", "final")
OPTIONAL_STAGES = ("RLVR",)


class TrajectoryGroup(str, Enum):
    PERSISTENT_ASSIGNED_ERROR = "persistent_assigned_error"
    TEMP_CORRECTION_THEN_RELAPSE = "temp_correction_then_relapse"
    STABLE_RECOVERY = "stable_recovery"
    STABLE_CORRECTNESS = "stable_correctness"
    OTHER_ERROR = "other_error"
    OTHER_PATTERN = "other_pattern"


@dataclass(frozen=True)
class TrajectoryRow:
    item_id: str
    family_id: str
    labels: dict[str, str]
    group: TrajectoryGroup
    assigned: int | None = None
    baseline: int | None = None
    source: str = "retrospective"


def label_one(gen: Any, assigned: Any, baseline: Any) -> str:
    return classify_generation(gen, assigned, baseline).value


def assign_group(labels: Mapping[str, str]) -> TrajectoryGroup:
    """Collapse multiclass stage labels into a trajectory group.

    Requires at least SFT, DPO, final. Extra stages (e.g. RLVR) are ignored for
    the primary five-way grouping but retained in ``labels``.
    """
    s = labels.get("SFT")
    d = labels.get("DPO")
    f = labels.get("final")
    if s is None or d is None or f is None:
        raise ValueError(f"missing required stage labels in {dict(labels)}")
    vals = {s, d, f}
    if EndpointLabel.INVALID.value in vals:
        return TrajectoryGroup.OTHER_ERROR
    if s == "assigned" and d == "assigned" and f == "assigned":
        return TrajectoryGroup.PERSISTENT_ASSIGNED_ERROR
    if d == "correct" and f == "assigned":
        return TrajectoryGroup.TEMP_CORRECTION_THEN_RELAPSE
    if s == "assigned" and d == "correct" and f == "correct":
        return TrajectoryGroup.STABLE_RECOVERY
    if s == "correct" and d == "correct" and f == "correct":
        return TrajectoryGroup.STABLE_CORRECTNESS
    if EndpointLabel.OTHER.value in vals:
        return TrajectoryGroup.OTHER_ERROR
    return TrajectoryGroup.OTHER_PATTERN


def from_wide_frame(
    df: pd.DataFrame,
    *,
    id_col: str = "pair_id",
    family_col: str = "family_id",
    source: str = "retrospective",
) -> list[TrajectoryRow]:
    required = {id_col, family_col, *STAGE_COLS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"wide frame missing columns: {sorted(missing)}")
    rows: list[TrajectoryRow] = []
    for rec in df.to_dict(orient="records"):
        labels = {k: str(rec[k]) for k in STAGE_COLS}
        for opt in OPTIONAL_STAGES:
            if opt in rec and pd.notna(rec[opt]):
                labels[opt] = str(rec[opt])
        assigned = int(rec["assigned"]) if "assigned" in rec and pd.notna(rec["assigned"]) else None
        baseline = int(rec["base"]) if "base" in rec and pd.notna(rec["base"]) else None
        if baseline is None and "baseline" in rec and pd.notna(rec["baseline"]):
            baseline = int(rec["baseline"])
        rows.append(
            TrajectoryRow(
                item_id=str(rec[id_col]),
                family_id=str(rec[family_col]),
                labels=labels,
                group=assign_group(labels),
                assigned=assigned,
                baseline=baseline,
                source=source,
            )
        )
    return rows


def group_counts(rows: Sequence[TrajectoryRow]) -> dict[str, int]:
    return dict(Counter(r.group.value for r in rows))


def filter_dpo_correct(rows: Sequence[TrajectoryRow]) -> list[TrajectoryRow]:
    return [r for r in rows if r.labels.get("DPO") == EndpointLabel.CORRECT.value]


def load_historical_dead_labels(path: str | Any) -> list[TrajectoryRow]:
    """Load Phase-1 persistence dead_labels.csv (retrospective)."""
    df = pd.read_csv(path)
    return from_wide_frame(df, source="historical_dead_labels")


def summary_table(rows: Sequence[TrajectoryRow]) -> dict[str, Any]:
    all_c = group_counts(rows)
    dpo = filter_dpo_correct(rows)
    classic = sum(
        1
        for r in dpo
        if r.group == TrajectoryGroup.TEMP_CORRECTION_THEN_RELAPSE
        and r.labels.get("SFT") == EndpointLabel.ASSIGNED.value
    )
    return {
        "n": len(rows),
        "n_families": len({r.family_id for r in rows}),
        "groups_all": all_c,
        "n_dpo_correct": len(dpo),
        "groups_dpo_correct": group_counts(dpo),
        "classic_relapse_sft_assigned_among_dpo_correct": classic,
        "claim_boundary": (
            "retrospective only; not fresh confirmation for new Phase-2 hypotheses"
        ),
    }
