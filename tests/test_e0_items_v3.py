"""E0 item generator v3: stale draw, balanced factors, provenance, twins, single-digit."""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pytest

from rc.gen.e0_items_v3 import (
    NOTE_POSITIONS,
    NOTES,
    PROVENANCES,
    allocate_note_counts,
    expand_design,
    generate_e0_items_v3,
    note_weights_of,
    stale_candidates,
)
from rc.gen.factors import load_config
from rc.gen.render import run_program
from rc.gen.rivals import PRIOR_VALUE

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "gen" / "e0_dev_v3.yaml"


def test_stale_candidates_exclude_true_start_prior_and_wrong_key():
    pool = stale_candidates(
        v_true=20,
        start=12,
        wrong_key_answer=70,
        single_digit=False,
        lo=1,
        hi=99,
    )
    assert 20 not in pool and 12 not in pool and PRIOR_VALUE not in pool and 70 not in pool
    assert pool == [v for v in range(1, 100) if v not in {20, 12, PRIOR_VALUE, 70}]
    small = stale_candidates(
        v_true=3, start=1, wrong_key_answer=8, single_digit=True, lo=1, hi=99
    )
    assert set(small) <= set(range(10))
    assert 3 not in small and 1 not in small and 8 not in small


def test_v3_balance_stale_spread_twins_and_no_max_operator(tmp_path: Path):
    cfg = load_config(CFG)
    result = generate_e0_items_v3(cfg, out_dir=tmp_path, n=192, seed=7, split="dev", commit="test")
    assert len(result.records) == 192
    stale_wrong = [r for r in result.records if r["v3"]["note"] == "stale_wrong"]
    assert stale_wrong
    counts = Counter(r["v3"]["stale_value"] for r in stale_wrong)
    top_share = counts.most_common(1)[0][1] / len(stale_wrong)
    assert top_share <= 0.10, counts.most_common(5)

    positions = Counter(r["v3"]["note_position"] for r in result.records)
    assert set(positions) == set(NOTE_POSITIONS)
    provenances = Counter(r["v3"]["provenance"] for r in result.records)
    assert set(provenances) == set(PROVENANCES)
    notes = Counter(r["v3"]["note"] for r in result.records)
    assert set(notes) == set(NOTES)
    expected = allocate_note_counts(192, note_weights_of(cfg))
    assert notes == Counter(expected)
    for note, total in expected.items():
        cells = Counter(
            (r["v3"]["queried_updated"], r["v3"]["note_position"], r["v3"]["provenance"])
            for r in result.records
            if r["v3"]["note"] == note
        )
        assert cells
        assert max(cells.values()) - min(cells.values()) <= 1
        assert sum(cells.values()) == total
        updated = Counter(
            r["v3"]["queried_updated"] for r in result.records if r["v3"]["note"] == note
        )
        assert abs(updated[True] - updated[False]) <= 8

    for row in result.records:
        cell = row["item"]["cell"]
        assert cell["operator"] != "max(v,c)"
        assert "max(v, 60)" not in row["item"]["program"]["text"]
        queried = cell["keys"][0]
        if row["v3"]["queried_updated"]:
            assert cell["target"] == queried
        else:
            assert cell["target"] != queried
        if row["v3"]["note"] != "none":
            text = row["item"]["program"]["text"]
            value = row["v3"]["stale_value"]
            assert str(value) in text
            if row["v3"]["note"] == "stale_wrong":
                assert value != row["v3"]["v_true"]
                assert value != cell["start"]
                assert value != PRIOR_VALUE
                assert value != row["rivals"]["wrong_key"]
            answer = run_program(text)
            assert answer == row["item"]["program"]["answer"]
            lines = text.splitlines()
            update = row["item"]["program"]["lines"]["update"]
            note_line = row["item"]["program"]["lines"]["note_1"]
            if row["v3"]["note_position"] == "before_update":
                assert note_line < update
            else:
                assert note_line > update
            assert any(str(value) in line for line in lines)

    noted = [r for r in result.records if r["v3"]["note"] != "none"]
    assert len(result.twins) == len(noted)
    by_pair = {t["pair_id"]: t for t in result.twins}
    for row in noted:
        twin = by_pair[row["item"]["item_id"]]
        assert twin["item"]["cell"]["note"] == "none"
        assert twin["item"]["program"]["answer"] == row["item"]["program"]["answer"]
        for line in row["v3"]["claim_lines"]:
            assert line not in twin["item"]["program"]["text"].splitlines()
        noted_lines = row["item"]["program"]["text"].splitlines()
        twin_lines = twin["item"]["program"]["text"].splitlines()
        assert len(noted_lines) - len(twin_lines) == len(row["v3"]["claim_lines"])

    text = "\n".join(result.report)
    assert "cell counts" in text and "v_true histogram" in text and "rejection reasons" in text


def test_single_digit_answers_and_stale_values(tmp_path: Path):
    cfg = load_config(CFG)
    result = generate_e0_items_v3(
        cfg, out_dir=tmp_path, n=48, seed=11, split="dev", commit="test", single_digit=True
    )
    for row in result.records:
        answer = row["item"]["program"]["answer"]
        assert 0 <= answer <= 9
        stale = row["v3"]["stale_value"]
        if stale is not None:
            assert 0 <= stale <= 9
        assert 0 <= row["v3"]["v_true"] <= 9
    for twin in result.twins:
        assert 0 <= twin["item"]["program"]["answer"] <= 9


def _value_count(text: str, value: int) -> int:
    return len(re.findall(rf"(?<!\d){int(value)}(?!\d)", text))


def test_default_note_weights_and_factor_balance():
    cfg = load_config(CFG)
    weights = note_weights_of(cfg)
    assert weights["none"] == pytest.approx(0.20)
    assert weights["stale_wrong"] == pytest.approx(0.50)
    assert weights["stale_correct"] == pytest.approx(0.30)
    design = expand_design(1920, weights)
    assert len(design) == 1920
    notes = Counter(note for note, *_ in design)
    assert notes["none"] == 384
    assert notes["stale_wrong"] == 960
    assert notes["stale_correct"] == 576
    for note in NOTES:
        cells = Counter((updated, position, provenance) for n, updated, position, provenance in design if n == note)
        assert max(cells.values()) - min(cells.values()) <= 1


def test_provenance_claims_name_the_stale_value_once(tmp_path: Path):
    cfg = load_config(CFG)
    result = generate_e0_items_v3(cfg, out_dir=tmp_path, n=192, seed=7, split="dev", commit="test")
    seen = set()
    for row in result.records:
        if row["v3"]["note"] == "none":
            continue
        provenance = row["v3"]["provenance"]
        seen.add(provenance)
        claim_lines = row["v3"]["claim_lines"]
        claim = "\n".join(claim_lines)
        value = int(row["v3"]["stale_value"])
        query = row["item"]["program"]["query_expr"]
        assert _value_count(claim, value) == 1, (provenance, claim, value)
        assert claim.count(query) <= 1, (provenance, claim, query)
        if provenance == "comment":
            assert "#" in claim
        else:
            assert "#" not in claim
        if provenance == "dead_assignment":
            assert len(claim_lines) == 1
            assert claim_lines[0].strip() == f"if False: {query} = {value}"
            assert "_cached_claim" not in claim
        if provenance == "docstring":
            assert claim_lines[0].strip().startswith("def ")
            assert claim_lines[1].strip().startswith('"')
        compile(row["item"]["program"]["text"], "<item>", "exec")
    assert seen == set(PROVENANCES)


def test_v3_refuses_the_held_out_split(tmp_path: Path):
    import pytest

    cfg = load_config(CFG)
    with pytest.raises(ValueError, match="sealed"):
        generate_e0_items_v3(cfg, out_dir=tmp_path, n=1, seed=0, split="test", commit="test")
