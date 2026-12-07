"""Answer parsing and labelling (no model)."""
from __future__ import annotations

import pytest

from rc.run.generate import FORMAT_FAILURE, OTHER_INTEGER, is_strict_int, label, parse_int

RIVALS = {"current": 8, "stale": 4, "distractor": -6}


@pytest.mark.parametrize("text,want,strict", [
    ("8", 8, True),
    (" 8\n", 8, True),
    ("8\nBecause x was updated.", 8, True),
    ("The answer is 12.", 12, False),
    ("-6", -6, True),
    ("x=3, y=4", 3, False),
    ("6,7,", 6, False),
    ("007", 7, True),
    ("\n8", 8, False),
    ("", None, False),
    ("eight", None, False),
    ("\nA:\n\nYou can use", None, False),
])
def test_parse_first_integer_and_strict_flag(text, want, strict):
    assert parse_int(text) == want
    assert is_strict_int(text) is strict


def test_label_rival_other_and_failure():
    assert label(8, RIVALS) == "current"
    assert label(-6, RIVALS) == "distractor"
    assert label(5, RIVALS) == OTHER_INTEGER
    assert label(None, RIVALS) == FORMAT_FAILURE


def test_label_rejects_duplicate_rival_values():
    with pytest.raises(ValueError):
        label(3, {"current": 3, "stale": 3})
