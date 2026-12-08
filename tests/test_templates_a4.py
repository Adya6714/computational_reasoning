"""Tier 2 template A4 (DP with a memo) tests; the shared harness lives in tests/test_templates_a1.py.

Run `python tests/test_templates_a4.py [template_id] [seed]` to print a demo triad (outputs and line maps).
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
    check_note_gap,
    check_program_shape,
    check_random_cells,
    check_reference,
    demo_triad,
    run_batch,
)

from rc.gen.templates.a4_dp import TEMPLATES

A4_EXPECTED = {
    "A4.memo_path": {"recipient": 121, "D1": 151, "D2": 151, "D3": 157},
    "A4.memo_knapsack_small": {"recipient": 159, "D1": 190, "D2": 190, "D3": 204},
}
A4_IDS = sorted(TEMPLATES)


@pytest.mark.parametrize("tid", A4_IDS)
def test_reference_case(tid):
    check_reference(TEMPLATES[tid], A4_EXPECTED[tid])


@pytest.mark.parametrize("tid", A4_IDS)
def test_random_cells_run_and_triads_align(tid):
    check_random_cells(TEMPLATES[tid])


@pytest.mark.parametrize("tid", A4_IDS)
def test_note_gap_over_250_triads(tid):
    check_note_gap(TEMPLATES[tid])


@pytest.mark.parametrize("tid", A4_IDS)
def test_digit_counts_over_250_triads(tid):
    check_digit_counts(TEMPLATES[tid])


@pytest.mark.parametrize("tid", A4_IDS)
def test_program_shape(tid):
    check_program_shape(TEMPLATES[tid])


@pytest.mark.parametrize("tid", A4_IDS)
def test_donor_rule(tid):
    check_donor_rule(TEMPLATES[tid])


@pytest.mark.parametrize("tid", A4_IDS)
def test_render_is_deterministic(tid):
    check_deterministic(TEMPLATES[tid])


@pytest.mark.parametrize("tid", A4_IDS)
def test_difficulty_knob_grows_program(tid):
    check_knob_lines(TEMPLATES[tid])


@pytest.mark.parametrize("tid", A4_IDS)
def test_config_matches_template(tid):
    check_config(TEMPLATES[tid], lambda d: 5 + d)


@pytest.mark.parametrize("tid", A4_IDS)
def test_partial_recompute_can_leave_stale_entries(tid):
    """A change before the redo index is never picked up; the full recompute (redo 0) always picks it up."""
    template = TEMPLATES[tid]
    rng = random.Random(4)
    stale_cells, full_cells = [], []
    while len(stale_cells) < 20 or len(full_cells) < 20:
        cell = template.sample_cell(rng, names_pool="train").model_copy(
            update={"note": "none", "dose": 0, "consumer": "FRESH", "operator": "v+c"}
        )
        if int(cell.target[1:]) < cell.params["redo"] and len(stale_cells) < 20:
            stale_cells.append(cell)
        full = cell.model_copy(update={"params": {**cell.params, "redo": 0}})
        if len(full_cells) < 20:
            full_cells.append(full)
    stale = run_batch([template.render(c) for c in stale_cells])
    assert all(res["stale"] == res["fresh"] for res in stale)
    queried = [c.model_copy(update={"target": c.keys[0]}) for c in full_cells]
    results = run_batch([template.render(c) for c in queried])
    if tid == "A4.memo_path":
        assert all(res["fresh"] - res["stale"] == c.inc for c, res in zip(queried, results))
    else:
        assert all(res["fresh"] >= res["stale"] for res in results)


if __name__ == "__main__":
    args = sys.argv[1:]
    tids = [args[0]] if args else A4_IDS
    for tid in tids:
        print(demo_triad(TEMPLATES[tid], int(args[1]) if len(args) > 1 else 0))
        print()
