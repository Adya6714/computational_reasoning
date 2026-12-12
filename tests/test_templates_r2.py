"""R2 templates: random cells, line maps, determinism, donors and the shifted-index semantics."""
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
from rc.gen.templates.base import replace_cell

R2 = ["R2.list_shift", "R2.slice_vs_view"]


@pytest.mark.parametrize("template_id", R2)
def test_random_cells_run_and_line_maps(template_id):
    run_checks_for_template(template_id)


@pytest.mark.parametrize("template_id", R2)
def test_determinism(template_id):
    run_determinism(template_id)


@pytest.mark.parametrize("template_id", R2)
def test_donors(template_id):
    run_donor_checks(template_id)


@pytest.mark.parametrize("template_id", R2)
def test_skeleton_depends_only_on_structure(template_id):
    for cell in sample_cells(template_id, 60, seed=9):
        other = replace_cell(
            cell,
            start=10 + (cell.start + 7) % 80,
            inc=10 + (cell.inc + 5) % 30,
            target=cell.keys[2] if cell.target != cell.keys[2] else cell.keys[0],
            operator="v*3",
        )
        a, b = render_program(cell), render_program(other)
        assert len(a.text.splitlines()) == len(b.text.splitlines()) and a.lines == b.lines


def test_list_shift_reads_the_shifted_index():
    base = sample_cells("R2.list_shift", 1, seed=0)[0]
    for dist, expect in ((5, " + 1"), (4, " - 1")):
        cell = replace_cell(base, distractors=dist, consumer="FRESH", target=base.queried, operator="v+100")
        program = render_program(cell)
        assert program.query_expr == f"xs[{cell.queried}{expect}]"
        assert run_inprocess(program.text)[0] == cell.start + cell.inc + 100
        check_program_structure(cell)


def test_slice_vs_view_variants_agree():
    base = sample_cells("R2.slice_vs_view", 1, seed=4)[0]
    for alias in ("alias", "copy"):
        for dist in (3, 4):
            cell = replace_cell(base, alias=alias, distractors=dist, target=base.queried, operator="v*3")
            assert run_inprocess(render_program(cell).text)[0] == (cell.start + cell.inc) * 3
