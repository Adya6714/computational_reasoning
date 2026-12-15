"""Deterministic stratified sampling by family and trajectory (no first-N pilots)."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from rc.exp.phase2.trajectories import TrajectoryGroup, TrajectoryRow


@dataclass(frozen=True)
class SamplePlan:
    name: str
    seed: int
    item_ids: tuple[str, ...]
    family_ids: tuple[str, ...]
    group_counts: dict[str, int]
    n_live: int
    n_dead: int
    digest: str


def _stable_key(seed: int, family_id: str, item_id: str) -> str:
    return hashlib.sha256(f"{seed}|{family_id}|{item_id}".encode()).hexdigest()


def stratified_by_group_and_family(
    rows: Sequence[TrajectoryRow],
    *,
    per_group: Mapping[str, int] | int,
    seed: int,
    name: str = "sample",
    exclude_families: set[str] | None = None,
) -> SamplePlan:
    """Sample up to ``per_group`` items per trajectory group, ≤1 item per family.

    Ordering within a group is a deterministic hash of (seed, family, item).
    Never uses first-N positional selection.
    """
    exclude = exclude_families or set()
    quotas: dict[str, int]
    if isinstance(per_group, int):
        quotas = {g.value: per_group for g in TrajectoryGroup}
    else:
        quotas = {str(k): int(v) for k, v in per_group.items()}

    by_group: dict[str, list[TrajectoryRow]] = defaultdict(list)
    for r in rows:
        if r.family_id in exclude:
            continue
        by_group[r.group.value].append(r)

    chosen: list[TrajectoryRow] = []
    used_families: set[str] = set()
    for group, quota in sorted(quotas.items()):
        pool = sorted(
            by_group.get(group, []),
            key=lambda r: _stable_key(seed, r.family_id, r.item_id),
        )
        n = 0
        for r in pool:
            if r.family_id in used_families:
                continue
            chosen.append(r)
            used_families.add(r.family_id)
            n += 1
            if n >= quota:
                break

    chosen = sorted(chosen, key=lambda r: _stable_key(seed, r.family_id, r.item_id))
    item_ids = tuple(r.item_id for r in chosen)
    family_ids = tuple(r.family_id for r in chosen)
    gcounts = {g: 0 for g in quotas}
    for r in chosen:
        gcounts[r.group.value] = gcounts.get(r.group.value, 0) + 1
    digest = hashlib.sha256("\n".join(item_ids).encode()).hexdigest()
    return SamplePlan(
        name=name,
        seed=seed,
        item_ids=item_ids,
        family_ids=family_ids,
        group_counts=gcounts,
        n_live=0,
        n_dead=len(chosen),
        digest=digest,
    )


def counterbalance_live_dead(
    dead_plan: SamplePlan,
    live_ids_by_family: Mapping[str, str],
    *,
    name: str | None = None,
) -> SamplePlan:
    """Attach matched LIVE item ids (one per selected DEAD family) when available."""
    live_ids = []
    for fam in dead_plan.family_ids:
        if fam not in live_ids_by_family:
            raise KeyError(f"missing LIVE match for family {fam}")
        live_ids.append(live_ids_by_family[fam])
    item_ids = tuple(list(dead_plan.item_ids) + live_ids)
    digest = hashlib.sha256("\n".join(item_ids).encode()).hexdigest()
    return SamplePlan(
        name=name or f"{dead_plan.name}_live_dead",
        seed=dead_plan.seed,
        item_ids=item_ids,
        family_ids=dead_plan.family_ids,
        group_counts=dict(dead_plan.group_counts),
        n_live=len(live_ids),
        n_dead=len(dead_plan.item_ids),
        digest=digest,
    )


def pilot_vs_production_designs() -> dict[str, Any]:
    """Prespecified pilot and production sampling designs (no first-N)."""
    return {
        "pilot": {
            "seed": 20261215,
            "per_group": {
                TrajectoryGroup.TRUE_RECURRENCE.value: 12,
                TrajectoryGroup.NEWLY_INTRODUCED_ASSIGNED_ERROR.value: 6,
                TrajectoryGroup.DURABLE_RECOVERY.value: 3,
                TrajectoryGroup.STABLE_CORRECTNESS.value: 12,
                TrajectoryGroup.PERSISTENT_ASSIGNED_ERROR.value: 12,
                TrajectoryGroup.OTHER_MULTICLASS.value: 8,
            },
            "live_dead_counterbalance": True,
            "note": "Stratified by group+family hash; not first-N.",
        },
        "production": {
            "seed": 20261216,
            "per_group": {
                TrajectoryGroup.TRUE_RECURRENCE.value: 40,
                TrajectoryGroup.NEWLY_INTRODUCED_ASSIGNED_ERROR.value: 20,
                TrajectoryGroup.DURABLE_RECOVERY.value: 10,
                TrajectoryGroup.STABLE_CORRECTNESS.value: 40,
                TrajectoryGroup.PERSISTENT_ASSIGNED_ERROR.value: 40,
                TrajectoryGroup.OTHER_MULTICLASS.value: 30,
            },
            "live_dead_counterbalance": True,
            "discovery_eval_family_split": "hash_seed_20261217_eval_frac_0.4",
            "note": "Pilot families excluded from production via exclude_families.",
        },
    }
