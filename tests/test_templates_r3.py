"""R3 templates: random cells, line maps, determinism, donors, and the mid-loop NOTE."""
from __future__ import annotations

import pytest
from gen_common import (
    check_program_structure,
    run_checks_for_template,
    run_determinism,
    run_donor_checks,
    run_inprocess,
    sample_cells,
)

from rc.gen.render import render_program
from rc.gen.templates.base import NOTE_NONE, replace_cell

R3 = ["R3.cond_accumulator", "R3.nested_loop"]


@pytest.mark.parametrize("template_id", R3)
def test_random_cells_run_and_line_maps(template_id):
    run_checks_for_template(template_id)


@pytest.mark.parametrize("template_id", R3)
def test_determinism(template_id):
    run_determinism(template_id)


@pytest.mark.parametrize("template_id", R3)
def test_donors(template_id):
    run_donor_checks(template_id)


@pytest.mark.parametrize("template_id", R3)
def test_skeleton_depends_only_on_structure(template_id):
    for cell in sample_cells(template_id, 60, seed=9):
        other = replace_cell(
            cell,
            start=10 + (cell.start + 7) % 80,
            inc=10 + (cell.inc + 5) % 30,
            target=cell.keys[1] if cell.target == cell.keys[0] else cell.keys[0],
            operator="max(v,c)",
        )
        a, b = render_program(cell), render_program(other)
        assert len(a.text.splitlines()) == len(b.text.splitlines()) and a.lines == b.lines


@pytest.mark.parametrize("template_id", R3)
def test_inc_only_changes_the_active_element(template_id):
    cell = sample_cells(template_id, 1, seed=1)[0]
    a = render_program(replace_cell(cell, inc=12, value_form="computed")).text.splitlines()
    b = render_program(replace_cell(cell, inc=31, value_form="computed")).text.splitlines()
    differing = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
    assert len(differing) == 1, "only the sequence line changes with inc (conditions and fillers are fixed)"


@pytest.mark.parametrize("template_id", R3)
def test_note_sits_inside_the_loop(template_id):
    cell = replace_cell(sample_cells(template_id, 1, seed=1)[0], dose=3, note="stale_wrong", note_value=41)
    program = render_program(cell)
    lines = program.text.splitlines()
    mid = lines[program.lines["note_2"] - 1]
    assert mid.startswith("    ") and mid.strip().startswith("# NOTE (cached earlier)")
    assert lines[program.lines["note_2"] - 2].lstrip().startswith(("for ", "e = "))
    quiet = render_program(replace_cell(cell, dose=1, note="stale_wrong", note_value=41))
    assert quiet.text.splitlines()[program.lines["note_2"] - 1].strip() == NOTE_NONE
    check_program_structure(cell)


@pytest.mark.parametrize("template_id", R3)
def test_update_runs_exactly_once(template_id):
    base = sample_cells(template_id, 1, seed=6)[0]
    for inc in range(10, 40, 3):
        cell = replace_cell(base, target=base.queried, inc=inc, operator="v+100", value_form="computed")
        assert run_inprocess(render_program(cell).text)[0] == cell.start + inc + 100
