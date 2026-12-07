"""Answer parsing and labelling (no model)."""
from __future__ import annotations

import pytest

from rc.run.generate import FORMAT_FAILURE, OTHER_INTEGER, label, parse_int

RIVALS = {"current": 8, "stale": 4, "distractor": -6}


@pytest.mark.parametrize("text,want", [
    ("8", 8), (" 8\n", 8), ("The answer is 12.", 12), ("-6", -6), ("x=3, y=4", 3),
    ("007", 7), ("", None), ("eight", None), ("\nA:\n\nYou can use", None),
])
def test_parse_first_integer(text, want):
    assert parse_int(text) == want


def test_label_rival_other_and_failure():
    assert label(8, RIVALS) == "current"
    assert label(-6, RIVALS) == "distractor"
    assert label(5, RIVALS) == OTHER_INTEGER
    assert label(None, RIVALS) == FORMAT_FAILURE


def test_label_rejects_duplicate_rival_values():
    with pytest.raises(ValueError):
        label(3, {"current": 3, "stale": 3})
