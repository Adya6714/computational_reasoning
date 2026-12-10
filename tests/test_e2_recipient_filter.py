"""E2 recipient filter: keep only triads whose unpatched recipient matches the oracle."""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock

from rc.exp import e2_interchange as e2


@dataclass
class _FakeResult:
    value: int | None
    text: str = ""
    logp: dict | None = None
    pick: str = "none"

    def __post_init__(self):
        if self.logp is None:
            self.logp = {"none": 0.0}


def _triad(triad_id: str, family: str, answer: int, none: int, none_others: int | None = None):
    other = none if none_others is None else none_others
    rivals = {"v*3": {"none": {"D1": none, "D2": none, "D3": other}}}
    return SimpleNamespace(
        triad_id=triad_id,
        family_id=family,
        operator="v*3",
        rivals=rivals,
        recipient=SimpleNamespace(program=SimpleNamespace(answer=answer)),
    )


def test_filter_competent_recipients_keeps_oracle_matches_and_reports_rates():
    oracle_ok = 42
    oracle_bad = 7

    def make_prep(triad_id: str, family: str, answer: int):
        return SimpleNamespace(triad=_triad(triad_id, family, answer, answer), ids={"recipient": [1, 2, 3]})

    preps = [
        make_prep("t0", "famA", oracle_ok),
        make_prep("t1", "famA", oracle_ok),
        make_prep("t2", "famB", oracle_bad),
        make_prep("t3", "famB", oracle_ok),
    ]
    engine = MagicMock()
    # recipient_matches_oracle calls engine.run(...); return value == answer for keep, else other.
    values = [oracle_ok, oracle_ok, 99, oracle_ok]

    def fake_run(ids, p, reqs, make_cm, gen=True, groups=1):
        v = values.pop(0)
        return [[_FakeResult(v)]]

    engine.run.side_effect = fake_run
    logs: list[str] = []
    kept, report = e2.filter_competent_recipients(engine, preps, log=logs.append)
    assert len(kept) == 3
    assert report["n_excluded"] == 1
    assert report["exclude_rate"] == 0.25
    assert report["excluded_by_family"] == {"famB": 1}
    assert report["exclude_rate_by_family"]["famB"] == 0.5
    assert report["exclude_rate_by_family"]["famA"] == 0.0
    assert any("recipient filter" in line for line in logs)


def test_recipient_matches_oracle_compares_parsed_value():
    prep = SimpleNamespace(
        triad=_triad("x", "fam", 12, 12),
        ids={"recipient": [9]},
    )
    engine = MagicMock()
    engine.run.return_value = [[_FakeResult(12)]]
    ok, value = e2.recipient_matches_oracle(engine, prep)
    assert ok and value == 12
    engine.run.return_value = [[_FakeResult(0)]]
    ok, value = e2.recipient_matches_oracle(engine, prep)
    assert not ok and value == 0


def test_recipient_filter_requires_none_prediction_and_program_answer():
    """An answer that equals program.answer still fails when it misses the unit's none prediction."""
    engine = MagicMock()
    engine.run.return_value = [[_FakeResult(12)]]
    mismatched = SimpleNamespace(triad=_triad("view", "fam", 12, 45), ids={"recipient": [9]})
    ok, value = e2.recipient_matches_oracle(engine, mismatched)
    assert value == 12 and not ok

    unequal_none = SimpleNamespace(triad=_triad("split", "fam", 12, 12, none_others=13), ids={"recipient": [9]})
    ok, _ = e2.recipient_matches_oracle(engine, unequal_none)
    assert not ok

    engine.run.return_value = [[_FakeResult(45)]]
    misses_answer = SimpleNamespace(triad=_triad("ans", "fam", 12, 45), ids={"recipient": [9]})
    ok, value = e2.recipient_matches_oracle(engine, misses_answer)
    assert value == 45 and not ok
