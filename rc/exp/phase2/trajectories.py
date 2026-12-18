"""Behavioural trajectory groups from exact multiclass generation labels.

Preserve complete original labels and exact generated values. Never collapse
``other`` or ``invalid`` into ``correct``.

Primary SFT→DPO→final groups (mutually exclusive):

- assigned → assigned → assigned: persistent assigned error
- assigned → correct → assigned: true recurrence (classic relapse)
- correct → correct → assigned: newly introduced assigned error
- assigned → correct → correct: durable recovery
- correct → correct → correct: stable correctness
- all other multiclass trajectories: other_multiclass

Panel A/B outcomes are retrospective only — never fresh confirmation.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import pandas as pd

from rc.analysis.p1.classify import EndpointLabel, classify_generation

STAGE_COLS = ("SFT", "DPO", "final")
OPTIONAL_STAGES = ("RLVR",)


class TrajectoryGroup(str, Enum):
    PERSISTENT_ASSIGNED_ERROR = "persistent_assigned_error"
    TRUE_RECURRENCE = "true_recurrence"  # assigned → correct → assigned
    NEWLY_INTRODUCED_ASSIGNED_ERROR = "newly_introduced_assigned_error"  # correct → correct → assigned
    DURABLE_RECOVERY = "durable_recovery"  # assigned → correct → correct
    STABLE_CORRECTNESS = "stable_correctness"  # correct → correct → correct
    OTHER_MULTICLASS = "other_multiclass"


CANONICAL_GROUPS: tuple[TrajectoryGroup, ...] = tuple(TrajectoryGroup)


@dataclass(frozen=True)
class TrajectoryRow:
    item_id: str
    family_id: str
    labels: dict[str, str]
    group: TrajectoryGroup
    assigned: int | None = None
    baseline: int | None = None
    gens: dict[str, int | None] = field(default_factory=dict)
    source: str = "retrospective"
    meta: dict[str, Any] = field(default_factory=dict)


def label_one(gen: Any, assigned: Any, baseline: Any) -> str:
    return classify_generation(gen, assigned, baseline).value


def assign_group(labels: Mapping[str, str]) -> TrajectoryGroup:
    """Map SFT/DPO/final multiclass labels to a canonical trajectory group."""
    s = labels.get("SFT")
    d = labels.get("DPO")
    f = labels.get("final")
    if s is None or d is None or f is None:
        raise ValueError(f"missing required stage labels in {dict(labels)}")
    # Exact path matches first — never treat other/invalid as correct.
    if s == "assigned" and d == "assigned" and f == "assigned":
        return TrajectoryGroup.PERSISTENT_ASSIGNED_ERROR
    if s == "assigned" and d == "correct" and f == "assigned":
        return TrajectoryGroup.TRUE_RECURRENCE
    if s == "correct" and d == "correct" and f == "assigned":
        return TrajectoryGroup.NEWLY_INTRODUCED_ASSIGNED_ERROR
    if s == "assigned" and d == "correct" and f == "correct":
        return TrajectoryGroup.DURABLE_RECOVERY
    if s == "correct" and d == "correct" and f == "correct":
        return TrajectoryGroup.STABLE_CORRECTNESS
    return TrajectoryGroup.OTHER_MULTICLASS


def from_wide_frame(
    df: pd.DataFrame,
    *,
    id_col: str = "pair_id",
    family_col: str = "family_id",
    source: str = "retrospective",
    meta_cols: Sequence[str] = (),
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
        baseline = None
        if "base" in rec and pd.notna(rec["base"]):
            baseline = int(rec["base"])
        elif "baseline" in rec and pd.notna(rec["baseline"]):
            baseline = int(rec["baseline"])
        gens: dict[str, int | None] = {}
        for stage in STAGE_COLS:
            key = f"gen_{stage}"
            if key in rec and pd.notna(rec[key]):
                try:
                    gens[stage] = int(rec[key])
                except (TypeError, ValueError):
                    gens[stage] = None
            else:
                gens[stage] = None
        meta = {c: rec[c] for c in meta_cols if c in rec}
        rows.append(
            TrajectoryRow(
                item_id=str(rec[id_col]),
                family_id=str(rec[family_col]),
                labels=labels,
                group=assign_group(labels),
                assigned=assigned,
                baseline=baseline,
                gens=gens,
                source=source,
                meta=meta,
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
    meta = [c for c in ("tier", "template", "consumer", "alias", "hq", "n_lines") if c in df.columns]
    return from_wide_frame(df, source="historical_dead_labels", meta_cols=meta)


def summary_table(rows: Sequence[TrajectoryRow]) -> dict[str, Any]:
    all_c = group_counts(rows)
    dpo = filter_dpo_correct(rows)
    true_rec = sum(1 for r in dpo if r.group == TrajectoryGroup.TRUE_RECURRENCE)
    newly = sum(1 for r in dpo if r.group == TrajectoryGroup.NEWLY_INTRODUCED_ASSIGNED_ERROR)
    return {
        "n": len(rows),
        "n_families": len({r.family_id for r in rows}),
        "groups_all": all_c,
        "n_dpo_correct": len(dpo),
        "groups_dpo_correct": group_counts(dpo),
        "true_recurrence_among_dpo_correct": true_rec,
        "newly_introduced_assigned_error_among_dpo_correct": newly,
        "claim_boundary": (
            "retrospective only; not fresh confirmation for new Phase-2 hypotheses; "
            "do not pool panels for confirmatory inference"
        ),
    }


def breakdown_by(
    rows: Sequence[TrajectoryRow],
    *,
    keys: Sequence[str] = ("tier", "template"),
) -> list[dict[str, Any]]:
    """Counts of trajectory groups stratified by meta keys (e.g. tier, template)."""
    buckets: dict[tuple[Any, ...], list[TrajectoryRow]] = {}
    for r in rows:
        key = tuple(r.meta.get(k) for k in keys)
        buckets.setdefault(key, []).append(r)
    out: list[dict[str, Any]] = []
    for key, rs in sorted(buckets.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        row: dict[str, Any] = {k: key[i] for i, k in enumerate(keys)}
        row["n"] = len(rs)
        row["n_families"] = len({r.family_id for r in rs})
        row["groups"] = group_counts(rs)
        out.append(row)
    return out


def rows_to_frame(rows: Sequence[TrajectoryRow]) -> pd.DataFrame:
    recs = []
    for r in rows:
        rec = {
            "item_id": r.item_id,
            "family_id": r.family_id,
            "group": r.group.value,
            "assigned": r.assigned,
            "baseline": r.baseline,
            "source": r.source,
            **{f"label_{k}": v for k, v in r.labels.items()},
            **{f"gen_{k}": v for k, v in r.gens.items()},
            **r.meta,
        }
        recs.append(rec)
    return pd.DataFrame(recs)
