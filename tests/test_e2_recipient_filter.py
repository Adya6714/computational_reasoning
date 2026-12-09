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


def test_filter_competent_recipients_keeps_oracle_matches_and_reports_rates():
    oracle_ok = 42
    oracle_bad = 7

    def make_prep(triad_id: str, family: str, answer: int):
        triad = SimpleNamespace(
            triad_id=triad_id,
            family_id=family,
            operator="v*3",
            recipient=SimpleNamespace(program=SimpleNamespace(answer=answer)),
        )
        return SimpleNamespace(triad=triad, ids={"recipient": [1, 2, 3]})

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
        triad=SimpleNamespace(
            triad_id="x",
            recipient=SimpleNamespace(program=SimpleNamespace(answer=12)),
        ),
        ids={"recipient": [9]},
    )
    engine = MagicMock()
    engine.run.return_value = [[_FakeResult(12)]]
    ok, value = e2.recipient_matches_oracle(engine, prep)
    assert ok and value == 12
    engine.run.return_value = [[_FakeResult(0)]]
    ok, value = e2.recipient_matches_oracle(engine, prep)
    assert not ok and value == 0
