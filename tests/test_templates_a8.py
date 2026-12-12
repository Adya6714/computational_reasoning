"""Tier 2 template A8 (register machine) tests; the shared harness lives in tests/test_templates_a1.py.

Run `python tests/test_templates_a8.py [template_id] [seed]` to print a demo triad (outputs and line maps).
"""
from __future__ import annotations

import random
import sys

import pytest
from test_templates_a1 import (
    check_config,
    check_deterministic,
    check_digit_counts,
    check_donor_rule,
    check_knob_lines,
    check_knob_steps,
    check_note_gap,
    check_program_shape,
    check_random_cells,
    check_reference,
    demo_triad,
    run_batch,
)

from rc.gen.templates.a8_vm import TEMPLATES

A8_EXPECTED = {
    "A8.loop_regs": {"recipient": 22, "D1": 27, "D2": 27, "D3": 28},
    "A8.jump_regs": {"recipient": 18, "D1": 22, "D2": 22, "D3": 23},
}
A8_IDS = sorted(TEMPLATES)


@pytest.mark.parametrize("tid", A8_IDS)
def test_reference_case(tid):
    check_reference(TEMPLATES[tid], A8_EXPECTED[tid])


@pytest.mark.parametrize("tid", A8_IDS)
def test_random_cells_run_and_triads_align(tid):
    check_random_cells(TEMPLATES[tid])


@pytest.mark.parametrize("tid", A8_IDS)
def test_note_gap_over_250_triads(tid):
    check_note_gap(TEMPLATES[tid])


@pytest.mark.parametrize("tid", A8_IDS)
def test_digit_counts_over_250_triads(tid):
    check_digit_counts(TEMPLATES[tid])


@pytest.mark.parametrize("tid", A8_IDS)
def test_program_shape(tid):
    check_program_shape(TEMPLATES[tid])


@pytest.mark.parametrize("tid", A8_IDS)
def test_donor_rule(tid):
    check_donor_rule(TEMPLATES[tid])


@pytest.mark.parametrize("tid", A8_IDS)
def test_render_is_deterministic(tid):
    check_deterministic(TEMPLATES[tid])


def test_loop_knob_grows_executed_steps():
    check_knob_steps(TEMPLATES["A8.loop_regs"])


def test_jump_knob_grows_program():
    check_knob_lines(TEMPLATES["A8.jump_regs"])


@pytest.mark.parametrize("tid,knob", [("A8.loop_regs", lambda d: d + 1), ("A8.jump_regs", lambda d: d)])
def test_config_matches_template(tid, knob):
    check_config(TEMPLATES[tid], knob)


def test_other_register_reaches_answer_only_through_jumps():
    """Recipients (ADD on the other register) never move the queried register in loop_regs, often in jump_regs."""
    moved = {}
    for tid in A8_IDS:
        template = TEMPLATES[tid]
        rng = random.Random(8)
        cells = [
            template.sample_cell(rng).model_copy(update={"note": "none", "dose": 0, "consumer": "FRESH"})
            for _ in range(100)
        ]
        results = run_batch([template.render(c) for c in cells])
        moved[tid] = sum(res["stale"] != res["fresh"] for res in results)
    assert moved["A8.loop_regs"] == 0
    assert moved["A8.jump_regs"] == 100


if __name__ == "__main__":
    args = sys.argv[1:]
    tids = [args[0]] if args else A8_IDS
    for tid in tids:
        print(demo_triad(TEMPLATES[tid], int(args[1]) if len(args) > 1 else 0))
        print()
