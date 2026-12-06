"""Three S0 executable excerpts (docs/05 Stage S0 step 1).

Cases:
1. stored intermediate vs recomputation
2. update applied to the wrong entity
3. changed downstream reader (queue snapshot vs DB refetch)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    value: Any
    entity: str
    component: str
    ok: bool
    detail: str


def case_stored_vs_recompute(*, use_stored: bool) -> CaseResult:
    """Wrong stored intermediate versus recomputation from current inputs."""
    current_inputs = {"x": 3, "y": 4}
    stored_intermediate = 10  # stale: previously 2*3 + 4
    fresh = current_inputs["x"] * current_inputs["y"]  # 12
    value = stored_intermediate if use_stored else fresh
    expected = stored_intermediate if use_stored else fresh
    return CaseResult(
        case_id="stored_vs_recompute",
        value=value,
        entity="job-A",
        component="intermediate",
        ok=value == expected,
        detail=f"use_stored={use_stored} value={value} expected={expected}",
    )


def case_wrong_entity_update(*, update_entity: str, read_entity: str) -> CaseResult:
    """Update lands on the wrong entity; reader observes the affected entity."""
    state = {"project-A": "draft", "project-B": "draft"}
    state[update_entity] = "final"
    value = state[read_entity]
    # Symptom for affected project-A remains draft when update hit B.
    return CaseResult(
        case_id="wrong_entity_update",
        value=value,
        entity=read_entity,
        component="project_setting",
        ok=True,
        detail=f"updated={update_entity} read={read_entity} value={value}",
    )


def case_downstream_reader(*, worker: str) -> CaseResult:
    """DB is final, queue snapshot is draft; reader policy selects the output."""
    db_row = "final"
    queue_snapshot = "draft"
    if worker == "export_snapshot":
        value = queue_snapshot
    elif worker == "refetch_db":
        value = db_row
    else:
        raise ValueError(f"unknown worker={worker!r}")
    return CaseResult(
        case_id="downstream_reader",
        value=value,
        entity="project-A",
        component="export_worker",
        ok=value in {"final", "draft"},
        detail=f"worker={worker} value={value}",
    )


ORACLE_CHECKS: list[tuple[str, Callable[[], CaseResult], Any]] = [
    (
        "stored_vs_recompute/stored",
        lambda: case_stored_vs_recompute(use_stored=True),
        10,
    ),
    (
        "stored_vs_recompute/recompute",
        lambda: case_stored_vs_recompute(use_stored=False),
        12,
    ),
    (
        "wrong_entity_update/update_B_read_A",
        lambda: case_wrong_entity_update(update_entity="project-B", read_entity="project-A"),
        "draft",
    ),
    (
        "wrong_entity_update/update_A_read_A",
        lambda: case_wrong_entity_update(update_entity="project-A", read_entity="project-A"),
        "final",
    ),
    (
        "downstream_reader/export_snapshot",
        lambda: case_downstream_reader(worker="export_snapshot"),
        "draft",
    ),
    (
        "downstream_reader/refetch_db",
        lambda: case_downstream_reader(worker="refetch_db"),
        "final",
    ),
]


def run_oracle_checks() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, fn, expected in ORACLE_CHECKS:
        result = fn()
        passed = result.ok and result.value == expected
        rows.append(
            {
                "check": name,
                "case_id": result.case_id,
                "value": result.value,
                "expected": expected,
                "entity": result.entity,
                "component": result.component,
                "pass": passed,
                "detail": result.detail,
            }
        )
    return rows
