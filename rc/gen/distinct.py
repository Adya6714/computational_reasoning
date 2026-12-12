"""Distinctness and signature checks for the rival predictions of one triad under one operator (runbook S2.3).

``check_operator`` returns None when the (triad, operator) combination is usable, otherwise the first reason:

- ``collision:<a>=<b>``: two rivals give the same integer for the same donor;
- ``signature:<rule>``: the triad cannot separate the explanations (value needs D1 = D2 and D1 != D3; instruction
  needs D1 = D3 and D1 != D2; binding needs D1 = D2 = D3 and a difference from ``none``).

``alias_as_copy`` and ``call_skipped`` both say "the donor's update is lost", so they predict the same integer by
construction and are exempt from comparison with each other (``EXEMPT_PAIRS``).

A conditional rival (``decoy_applied``, ``call_skipped``, ``condition_ignored``) is *inert* when its edit leaves every
donor's answer unchanged, for example "apply the conditional update unconditionally" on a ``written`` update, which
assigns the same number every time. An inert rival describes a mistake that cannot happen in that program, so it is
left out of the comparison instead of being counted as a collision with ``value`` (``inert_rivals``).
"""
from __future__ import annotations

from collections.abc import Mapping

from rc.gen.rivals import ALL_RIVALS, CONDITIONAL_RIVALS, DONORS

EXEMPT_PAIRS: frozenset[frozenset[str]] = frozenset({frozenset({"alias_as_copy", "call_skipped"})})

Predictions = Mapping[str, Mapping[str, int]]  # rival -> donor -> prediction


def inert_rivals(predictions: Predictions) -> list[str]:
    """Conditional rivals that predict the donor's own value for every donor."""
    value = predictions.get("value")
    if value is None:
        return []
    return [
        r for r in CONDITIONAL_RIVALS
        if r in predictions and all(predictions[r].get(d) == value.get(d) for d in DONORS)
    ]


def collisions(predictions: Predictions) -> list[tuple[str, str, str]]:
    """Every (rival a, rival b, donor) with equal predictions, in rival order, ignoring inert rivals."""
    inert = set(inert_rivals(predictions))
    names = [r for r in ALL_RIVALS if r in predictions and r not in inert]
    found: list[tuple[str, str, str]] = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if frozenset({a, b}) in EXEMPT_PAIRS:
                continue
            for donor in DONORS:
                if predictions[a].get(donor) is not None and predictions[a][donor] == predictions[b].get(donor):
                    found.append((a, b, donor))
    return found


def signature_failures(predictions: Predictions) -> list[str]:
    """Names of the signature rules the triad breaks."""
    p = {r: tuple(predictions[r][d] for d in DONORS) for r in ("value", "instruction", "binding", "none")}
    failed = []
    v, i, b, n = p["value"], p["instruction"], p["binding"], p["none"]
    if not (v[0] == v[1] and v[0] != v[2]):
        failed.append("value")
    if not (i[0] == i[2] and i[0] != i[1]):
        failed.append("instruction")
    if not (b[0] == b[1] == b[2] and b != n):
        failed.append("binding")
    return failed


def check_operator(predictions: Predictions) -> str | None:
    """First rejection reason for this operator, or None if the combination passes."""
    found = collisions(predictions)
    if found:
        a, b, _ = found[0]
        return f"collision:{a}={b}"
    failed = signature_failures(predictions)
    if failed:
        return f"signature:{failed[0]}"
    return None


def usable_operators(rivals: Mapping[str, Predictions]) -> tuple[list[str], dict[str, str]]:
    """Split operators into usable ones and a reason for each rejected one."""
    ok: list[str] = []
    why: dict[str, str] = {}
    for op, predictions in rivals.items():
        reason = check_operator(predictions)
        if reason is None:
            ok.append(op)
        else:
            why[op] = reason
    return ok, why
