"""E2 recipient filter: keep only triads whose unpatched recipient matches the oracle."""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock

import e2_fixture as fx

from rc.exp import e2_interchange as e2


@dataclass
class _FakeResult:
    value: int | None
    text: str = ""
    logp: dict | None = None
    pick: str = "none"

    def __post_init__(self):
        if self.logp is None:
            self.logp = {k: 0.0 for k in e2.RIVALS}


def _with_answer(triad, answer: int | None):
    prog = triad.recipient.program.model_copy(update={"answer": answer})
    rec = triad.recipient.model_copy(update={"program": prog})
    return triad.model_copy(update={"recipient": rec})


def _prep(triad):
    return SimpleNamespace(triad=triad, ids={"recipient": [1, 2, 3]}, filter_clean_rows=None)


def _engine(answers_for):
    """answers_for(call_index, requests) -> three generated values, or one value."""
    engine = MagicMock()
    calls = {"n": 0, "request_counts": []}

    def fake_run(ids, p, reqs, make_cm, gen=True, groups=1):
        calls["request_counts"].append(len(reqs))
        values = answers_for(calls["n"], reqs)
        calls["n"] += 1
        if not isinstance(values, (list, tuple)):
            values = [values] * len(reqs)
        row = []
        for req, value in zip(reqs, values, strict=True):
            row.append(_FakeResult(value, logp={k: 0.0 for k in req.table}, pick=next(iter(req.table.values()))))
        return [row]

    engine.run.side_effect = fake_run
    engine.calls = calls
    return engine


def test_filter_competent_recipients_keeps_oracle_matches_and_reports_rates():
    base = fx.triad(0, "v*3", "dev")
    none = e2._predictions(base)["none"][0]
    wrong = none + 99

    units = [
        ("t0", "famA", none, none),
        ("t1", "famA", none, none),
        ("t2", "famB", none, wrong),
        ("t3", "famB", none, none),
    ]
    preps = []
    for triad_id, family, answer, _generated in units:
        triad = _with_answer(base, answer).model_copy(update={"triad_id": triad_id, "family_id": family})
        preps.append(_prep(triad))

    generated = [item[3] for item in units]

    def answers_for(i, reqs):
        assert len(reqs) == 3
        return [generated[i]] * 3

    engine = _engine(answers_for)
    logs: list[str] = []
    kept, report = e2.filter_competent_recipients(engine, preps, log=logs.append)
    assert len(kept) == 3
    assert report["n_excluded"] == 1
    assert report["exclude_rate"] == 0.25
    assert report["excluded_by_family"] == {"famB": 1}
    assert report["exclude_rate_by_family"]["famB"] == 0.5
    assert report["exclude_rate_by_family"]["famA"] == 0.0
    assert report["excluded_unit_ids"] == [e2.make_unit_id("t2", "v*3")]
    assert report["excluded"][0]["reason"] == "clean_answer_differs_from_program_answer"
    assert any("recipient filter" in line for line in logs)
    assert any("excluded" in line and "t2" in line for line in logs)
    assert all(prep.filter_clean_rows is not None and len(prep.filter_clean_rows) == 3 for prep in kept)
    assert engine.calls["request_counts"] == [3, 3, 3, 3]


def test_recipient_matches_oracle_compares_parsed_value():
    base = _with_answer(fx.triad(1, "v*3", "dev"), None)
    none = e2._predictions(base)["none"][0]
    triad = _with_answer(base, none)
    prep = _prep(triad)
    engine = _engine(lambda i, reqs: [none] * 3)
    ok, value = e2.recipient_matches_oracle(engine, prep)
    assert ok and value == none
    assert engine.calls["request_counts"] == [3]

    engine = _engine(lambda i, reqs: [0] * 3)
    ok, value = e2.recipient_matches_oracle(engine, prep)
    assert not ok and value == 0


def test_recipient_filter_requires_none_prediction_and_program_answer():
    """An answer that equals program.answer still fails when it misses the unit's none prediction."""
    base = fx.triad(2, "v*3", "dev")
    none = e2._predictions(base)["none"][0]

    mismatched = _prep(_with_answer(base, none + 5))
    engine = _engine(lambda i, reqs: [none + 5] * 3)
    ok, value = e2.recipient_matches_oracle(engine, mismatched)
    assert value == none + 5 and not ok
    assert e2.recipient_clean_reason(mismatched, mismatched.filter_clean_rows) == "clean_answer_differs_from_none"

    misses_answer = _prep(_with_answer(base, none))
    engine = _engine(lambda i, reqs: [none + 5] * 3)
    ok, value = e2.recipient_matches_oracle(engine, misses_answer)
    assert value == none + 5 and not ok


def test_filter_uses_clean_rows_batch_and_requires_all_three_answers():
    base = fx.triad(3, "v*3", "dev")
    none = e2._predictions(base)["none"][0]
    prep = _prep(_with_answer(base, none))

    def answers_for(i, reqs):
        # A batch-1 oracle request would have returned the matching answer.
        if len(reqs) == 1:
            return [none]
        return [none, none, none + 1]

    engine = _engine(answers_for)
    kept, report = e2.filter_competent_recipients(engine, [prep], log=lambda _s: None)
    assert kept == []
    assert report["excluded"][0]["reason"] == "clean_answer_differs_from_program_answer"
    assert engine.calls["request_counts"] == [3]


def test_filter_stores_clean_rows_and_reuse_does_not_generate_again():
    base = fx.triad(4, "v*3", "dev")
    none = e2._predictions(base)["none"][0]
    prep = _prep(_with_answer(base, none))
    engine = _engine(lambda i, reqs: [none] * 3)
    kept, report = e2.filter_competent_recipients(engine, [prep], log=lambda _s: None)
    assert len(kept) == 1 and report["n_excluded"] == 0
    stored = [dict(row) for row in kept[0].filter_clean_rows]
    reused = e2.clean_rows_for_run(engine, kept[0])
    assert reused == stored
    assert engine.calls["n"] == 1
    e2.check_kept_clean_labels(kept)


def test_filter_excludes_clean_label_that_is_not_none_before_later_stages():
    base = fx.triad(5, "v*3", "dev")
    none = e2._predictions(base)["none"][0]
    value = e2._predictions(base)["value"]
    prep = _prep(_with_answer(base, none))
    # Answers match the value rival, so the clean label is not none. The answer check excludes first
    # unless the value answers also equal none, which distinctness forbids. Use a wrong shared answer
    # and confirm the unit is excluded with a reason rather than aborting.
    engine = _engine(lambda i, reqs: list(value))
    kept, report = e2.filter_competent_recipients(engine, [prep], log=lambda _s: None)
    assert kept == []
    assert report["excluded"][0]["unit_id"] == e2.make_unit_id(base.triad_id, base.operator)
    assert report["excluded"][0]["reason"] == "clean_answer_differs_from_program_answer"
