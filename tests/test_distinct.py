"""Distinctness and signature rules (runbook S2.3), including the 10,000-triad property test."""
from __future__ import annotations

import random

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from rc.gen.distinct import (
    EXEMPT_PAIRS,
    check_operator,
    collisions,
    inert_rivals,
    signature_failures,
    usable_operators,
)
from rc.gen.factors import load_config
from rc.gen.oracle import Oracle
from rc.gen.rivals import CONDITIONAL_RIVALS, DONORS
from rc.gen.splits import sample_families
from rc.gen.templates import REGISTRY
from rc.gen.triads import TriadBuilder

WORKED = {  # docs/design_v1.1.md, operator v*3
    "value": (225, 225, 207), "instruction": (195, 186, 195), "binding": (165, 165, 165), "none": (120, 120, 120),
}


def table(**rivals: tuple[int, int, int]) -> dict[str, dict[str, int]]:
    return {name: dict(zip(DONORS, values, strict=True)) for name, values in {**WORKED, **rivals}.items()}


def test_worked_example_passes():
    assert check_operator(table()) is None
    assert collisions(table()) == [] and signature_failures(table()) == []


def test_collision_between_two_rivals_for_one_donor_is_rejected():
    # Lossy operators merge rivals: a stale rival landing on binding for D1 only.
    t = table(stale_note=(165, 90, 90))
    assert collisions(t) == [("binding", "stale_note", "D1")]
    assert check_operator(t) == "collision:binding=stale_note"


def test_collision_reason_names_the_first_pair_in_rival_order():
    t = table(prior=(120, 300, 300), wrong_key=(120, 301, 301))
    assert collisions(t)[:2] == [("none", "wrong_key", "D1"), ("none", "prior", "D1")]
    assert check_operator(t) == "collision:none=wrong_key"


@pytest.mark.parametrize(
    "change,rule",
    [
        ({"value": (225, 226, 207)}, "value"),  # D1 != D2
        ({"value": (225, 225, 225)}, "value"),  # D3 equals D1
        ({"instruction": (195, 186, 186)}, "instruction"),  # D1 != D3
        ({"instruction": (195, 195, 195)}, "instruction"),  # D2 equals D1
        ({"binding": (165, 165, 166)}, "binding"),  # not all equal
    ],
)
def test_signature_rules(change, rule):
    t = table(**change)
    assert signature_failures(t)[0] == rule
    reason = check_operator(t)
    assert reason is not None and (reason.startswith("signature:") or reason.startswith("collision:"))


def test_signature_value_failure_is_reported_when_nothing_collides():
    t = table(value=(225, 226, 207))
    assert check_operator(t) == "signature:value"


def test_binding_must_differ_from_none():
    t = table(binding=(120, 120, 120))
    assert "binding" in signature_failures(t)


def test_alias_as_copy_and_call_skipped_are_exempt_from_each_other():
    assert frozenset({"alias_as_copy", "call_skipped"}) in EXEMPT_PAIRS
    same = (150, 159, 132)
    assert check_operator(table(alias_as_copy=same, call_skipped=same)) is None
    assert check_operator(table(alias_as_copy=same, call_skipped=same, prior=(150, 1, 1))) == "collision:alias_as_copy=prior"


@pytest.mark.parametrize("rival", CONDITIONAL_RIVALS)
def test_a_conditional_rival_equal_to_value_is_inert_not_a_collision(rival):
    t = table(**{rival: WORKED["value"]})
    assert inert_rivals(t) == [rival]
    assert check_operator(t) is None


def test_a_conditional_rival_that_differs_for_one_donor_is_not_inert():
    t = table(condition_ignored=(225, 225, 100))
    assert inert_rivals(t) == []
    assert check_operator(t) == "collision:value=condition_ignored"


def test_usable_operators_reports_a_reason_per_rejected_operator():
    per_op = {"v*3": table(), "v//5": table(stale_note=(165, 1, 2))}
    ok, why = usable_operators(per_op)
    assert ok == ["v*3"] and why == {"v//5": "collision:binding=stale_note"}


# ---- property test: no accepted triad has a collision ----------------------------------------------------------

_ORACLE: Oracle | None = None


def shared_oracle() -> Oracle:
    global _ORACLE
    if _ORACLE is None:
        _ORACLE = Oracle()
    return _ORACLE


def brute_force_collisions(preds: dict[str, dict[str, int]]) -> list[tuple[str, str, str]]:
    """Independent re-implementation of the collision rule (own loop, own exemption and inertness handling)."""
    live = {
        r: p for r, p in preds.items()
        if not (r in CONDITIONAL_RIVALS and all(p[d] == preds["value"][d] for d in DONORS))
    }
    found = []
    for donor in DONORS:
        seen: dict[int, str] = {}
        for rival in sorted(live):
            other = seen.get(live[rival][donor])
            if other is not None and {other, rival} != {"alias_as_copy", "call_skipped"}:
                found.append((other, rival, donor))
            seen[live[rival][donor]] = rival
    return found


CHUNKS = 8
PER_CHUNK = 1250  # 8 x 1250 = 10,000 random dev triads, spread over pytest-xdist workers


@pytest.mark.parametrize("chunk", range(CHUNKS))
def test_ten_thousand_dev_triads_have_zero_accepted_collisions(chunk):
    cfg = load_config()
    builder = TriadBuilder(shared_oracle(), None, cfg, "test", tokenizer_revision="none")
    accepted = 0
    templates = sorted(REGISTRY)

    @settings(
        max_examples=PER_CHUNK, deadline=None, derandomize=True, database=None,
        suppress_health_check=list(HealthCheck),
    )
    @given(seed=st.integers(0, 2**31 - 1))
    def run(seed: int) -> None:
        nonlocal accepted
        rng = random.Random(seed + chunk * 7_919)
        spec = sample_families("dev", 1, rng, cfg, templates[seed % len(templates)].split(".")[0])[0]
        draw, built = builder.draw(spec, "dev", rng)
        if built is None:
            return
        accepted += 1
        triad = built.triad
        assert triad.operator in triad.valid_operators
        for op in triad.valid_operators:
            assert brute_force_collisions(triad.rivals[op]) == [], (op, triad.rivals[op])
            assert collisions(triad.rivals[op]) == []
            assert signature_failures(triad.rivals[op]) == []

    run()
    assert accepted > PER_CHUNK * 0.5


def test_random_dev_triads_with_tokenizer_none_skip_alignment():
    """The property test above runs without a tokenizer: its triads are marked unaligned, never silently aligned."""
    cfg = load_config()
    builder = TriadBuilder(shared_oracle(), None, cfg, "test", tokenizer_revision="none")
    rng = random.Random(3)
    spec = sample_families("dev", 1, rng, cfg, "R1")[0]
    for _ in range(20):
        _, built = builder.draw(spec, "dev", rng)
        if built:
            assert built.triad.token_aligned is False
            return
    pytest.fail("no accepted triad in 20 draws")
