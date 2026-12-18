"""Built-in alias programs: shape, executed answers, and the stale rewrite."""
from __future__ import annotations

from rc.toy.data import PROGRAMS, builtin_items, run_program, stale_version


def test_every_program_is_ten_lines_ending_in_print():
    assert len(PROGRAMS) >= 10
    for src in PROGRAMS:
        lines = src.splitlines()
        assert len(lines) == 10
        assert lines[-1].startswith("print(")


def test_answers_are_integers_and_aliasing_matters():
    for item in builtin_items():
        assert item.answer.lstrip("-").isdigit() and item.stale_answer.lstrip("-").isdigit()
        assert item.answer != item.stale_answer, item.program


def test_stale_rewrite_only_touches_plain_name_assignments():
    src = "a = [1]\nb = a\nc = a[0]\nb.append(2)\nprint(len(a))"
    assert stale_version(src).splitlines()[1] == "b = copy.deepcopy(a)"
    assert stale_version(src).splitlines()[2] == "c = a[0]"
    assert run_program(src) == "2"
    assert run_program(stale_version(src)) == "1"


def test_prompt_and_target_format():
    item = builtin_items()[0]
    assert item.prompt.endswith("\n# output:")
    assert item.target() == " " + item.answer
    assert item.target(stale=True) == " " + item.stale_answer
