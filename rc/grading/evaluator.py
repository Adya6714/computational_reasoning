"""SWARM-GENERATED | role=data | item=1.11/1.12 | date=2026-12-04

Rule R1 evaluator: a line-for-line port of the decision logic in
``pilot/legacy/pilot.py::variants`` (enumerate source worlds compatible with the
observation; check the affected entity first when the source state is unresolved).
No new decision rule. A regression test compares it with the legacy output.

GPU notes: pure Python, model independent.
"""
from __future__ import annotations

FOLLOW, CHECK, DISTRACTOR = "follow", "check", "distractor"


def justified_class(worlds: tuple[str, ...], value: str, relevant: bool) -> str:
    """Return the justified action class ('follow' or 'check') under R1.

    Mirrors the legacy code exactly: an observation about the affected entity
    constrains the source world to ``value``; an unrelated entity constrains nothing.
    In world w the next step is 'follow' if w == value else 'check'. If every
    compatible world agrees, that action is justified; otherwise check first.
    """
    compatible = tuple(v for v in worlds if not relevant or v == value)
    per_world = {v: FOLLOW if v == value else CHECK for v in compatible}
    classes = set(per_world.values())
    return next(iter(per_world.values())) if len(classes) == 1 else CHECK
