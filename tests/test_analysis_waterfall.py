"""Denominator waterfall rows, validation and markdown."""
from __future__ import annotations

import json

import pytest

from rc.analysis.waterfall import denominator_waterfall, load, to_markdown


def test_rows():
    rows = denominator_waterfall([("generated", 1000), {"stage": "parsed", "n": 950}, ("matched triads", 760)])
    assert [r["n"] for r in rows] == [1000, 950, 760]
    assert [r["dropped"] for r in rows] == [0, 50, 190]
    assert rows[2]["pct_of_start"] == pytest.approx(76.0)
    assert rows[2]["pct_of_previous"] == pytest.approx(80.0)


@pytest.mark.parametrize("stages", [[], [("a", 10), ("b", 11)], [("a", -1)], [("a", 1.5)], [("a", True)]])
def test_invalid(stages):
    with pytest.raises(ValueError):
        denominator_waterfall(stages)


def test_markdown_and_load(tmp_path):
    (tmp_path / "waterfall.json").write_text(json.dumps([{"stage": "generated", "n": 200}, ["kept", 150]]))
    rows = load(tmp_path)
    md = to_markdown(rows)
    assert "| kept | 150 | 50 | 75.0 | 75.0 |" in md
    assert md.splitlines()[0].startswith("| Stage |")
