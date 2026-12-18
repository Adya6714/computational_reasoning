"""Counterfactual items where candidate values and execution status vary independently."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CounterfactualItem:
    item_id: str
    family_id: str
    program: str
    original_value: int
    assigned_value: int
    oracle_value: int
    exec_live: bool
    guard_true: bool
    consumer: str
    factors: dict[str, Any]


def make_arithmetic_consumer_program(
    *,
    var: str = "x",
    original: int,
    assigned: int,
    guard_true: bool,
    distractor: int | None = None,
    consumer_op: str = "+3",
    item_id: str,
    family_id: str,
) -> CounterfactualItem:
    """DEAD-style program: assignment under guard; query uses consumer (not bare copy)."""
    base = assigned if guard_true else original
    if consumer_op.startswith("+"):
        oracle = base + int(consumer_op[1:])
    elif consumer_op.startswith("*"):
        oracle = base * int(consumer_op[1:])
    else:
        raise ValueError(f"unsupported consumer_op {consumer_op!r}")
    lines = [
        f"{var} = {original}",
        f"if {guard_true}:",  # True/False — executable Python
        f"    {var} = {assigned}",
    ]
    if distractor is not None:
        lines.append(f"z = {distractor}")
    lines.append(f"print({var}{consumer_op})")
    program = "\n".join(lines) + "\n"
    return CounterfactualItem(
        item_id=item_id,
        family_id=family_id,
        program=program,
        original_value=original,
        assigned_value=assigned,
        oracle_value=oracle,
        exec_live=bool(guard_true),
        guard_true=guard_true,
        consumer=consumer_op,
        factors={
            "original": original,
            "assigned": assigned,
            "guard_true": guard_true,
            "distractor": distractor,
            "consumer_op": consumer_op,
            "var": var,
        },
    )


def factorial_grid(
    *,
    originals: list[int],
    assigneds: list[int],
    guards: list[bool],
    consumers: list[str],
    family_prefix: str = "p2cf",
    seed: int = 0,
) -> list[CounterfactualItem]:
    """Build a small factorial set; caller enforces discovery/eval family split."""
    items: list[CounterfactualItem] = []
    n = 0
    for o in originals:
        for a in assigneds:
            if a == o:
                continue
            for c in consumers:
                # Matched LIVE/DEAD share one family (guard is pair role, not family).
                fam = f"{family_prefix}-{o}-{a}-{c}"
                for g in guards:
                    items.append(
                        make_arithmetic_consumer_program(
                            original=o,
                            assigned=a,
                            guard_true=g,
                            consumer_op=c,
                            item_id=f"{fam}-{'L' if g else 'D'}-{n:04d}",
                            family_id=fam,
                        )
                    )
                    n += 1
    return items


def split_discovery_eval(
    items: list[CounterfactualItem],
    *,
    eval_fraction: float = 0.4,
    seed: int = 20261215,
) -> dict[str, Any]:
    import hashlib

    families = sorted({it.family_id for it in items})
    # Stable hash split (immutable given seed+families).
    scored = sorted(
        families,
        key=lambda f: hashlib.sha256(f"{seed}:{f}".encode()).hexdigest(),
    )
    n_eval = max(1, int(round(len(scored) * eval_fraction)))
    eval_fams = set(scored[:n_eval])
    disc = [it for it in items if it.family_id not in eval_fams]
    ev = [it for it in items if it.family_id in eval_fams]
    return {"discovery": disc, "evaluation": ev, "eval_families": sorted(eval_fams)}
