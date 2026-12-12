"""R1 templates: reference case, random cells, line maps, determinism and donors."""
from __future__ import annotations

import pytest
from gen_common import (
    check_program_structure,
    run_checks_for_template,
    run_determinism,
    run_donor_checks,
    run_inprocess,
)

from rc.gen.render import render_program, run_program
from rc.gen.schema import FactorCell

R1 = ["R1.alias_chain_fn", "R1.object_attr", "R1.nested_record"]

REFERENCE = {
    "family": "R1",
    "template_id": "R1.alias_chain_fn",
    "start": 40,
    "target": "B",
    "inc": 15,
    "alias": "alias",
    "consumer": "FRESH",
    "note": "stale_wrong",
    "note_value": 32,
    "dose": 2,
    "value_form": "computed",
    "distractors": 5,
    "alias_hops": 2,
    "via_call": True,
    "operator": "v*3",
    "names_pool": "dev",
    "keys": ("A", "B", "C"),
}
CASES = {
    "recipient": ({"start": 40, "target": "B", "inc": 15}, 120),
    "D1": ({"start": 50, "target": "A", "inc": 25}, 225),
    "D2": ({"start": 53, "target": "A", "inc": 22}, 225),
    "D3": ({"start": 44, "target": "A", "inc": 25}, 207),
}


def test_reference_case_outputs_and_line_maps():
    programs = {}
    for name, (change, expected) in CASES.items():
        program = render_program(FactorCell(**{**REFERENCE, **change}))
        assert run_program(program.text) == expected, name
        programs[name] = program
    maps = {tuple(sorted(p.lines.items())) for p in programs.values()}
    counts = {len(p.text.splitlines()) for p in programs.values()}
    assert len(maps) == 1 and len(counts) == 1


def test_reference_case_shape():
    program = render_program(FactorCell(**REFERENCE))
    lines = program.text.splitlines()
    assert len(lines) == 35
    assert lines[:13] == [
        'db = {"acct": {"A": 40, "B": 70, "C": 55}, "log": []}',
        'view = db["acct"]',
        "ref = view",
        "snap = dict(view)",
        "snap_ref = snap",
        "def audit(store, k1, k2):",
        "    total = store[k1] + store[k2]",
        "    return total",
        "def _step(store, key, amt):",
        "    store[key] += amt",
        "def credit(store, key, amt):",
        "    _step(store, key, amt)",
        '    db["log"].append(key)',
    ]
    assert lines[14:21] == [
        'for k in ["B", "C"]:',
        "    if view[k] % 2 == 0:",
        "        credit(view, k, 1)",
        'if ref["C"] > 0:',
        '    credit(ref, "C", 14)',
        '    credit(snap_ref, "A", 12)',
        'credit(ref, "B", 15)',
    ]
    assert lines[22:31] == [
        'if snap["B"] >= 0:',
        '    credit(snap, "A", 30)',
        '    credit(view, "B", 9)',
        'credit(view, "C", 6)',
        'credit(ref, "B", 4)',
        'credit(snap_ref, "C", 7)',
        'chk = audit(view, "B", "C")',
        "if chk > 0:",
        '    credit(snap_ref, "A", 5)',
    ]
    assert lines[32:] == ['v = db["acct"]["A"]', "x = v * 3", "print(x)"]
    assert (
        program.lines["note_1"] == 14
        and program.lines["update"] == 21
        and program.lines["note_2"] == 32
        and program.lines["read"] == 33
        and program.lines["print"] == 35
    )
    assert program.lines["read"] - program.lines["note_1"] == 19 >= 15


def test_reference_case_in_process_matches_subprocess():
    for change, expected in (c for c in CASES.values()):
        assert run_inprocess(render_program(FactorCell(**{**REFERENCE, **change})).text)[0] == expected


def test_written_form_uses_assignment():
    cell = FactorCell(**{**REFERENCE, "value_form": "written", "target": "A", "start": 50, "inc": 25})
    program = render_program(cell)
    assert program.text.splitlines()[program.lines["update"] - 1] == 'ref["A"] = 75'
    assert run_program(program.text) == 225


def test_structural_variants_keep_reference_outputs():
    base = {**REFERENCE, "target": "A", "start": 50, "inc": 25}
    for alias in ("alias", "copy"):
        for consumer in ("FRESH", "SNAPSHOT"):
            for hops in (1, 2, 3):
                for via_call in (True, False):
                    for dist in range(3, 9):
                        cell = FactorCell(**{**base, "alias": alias, "consumer": consumer, "alias_hops": hops,
                                             "via_call": via_call, "distractors": dist})
                        check_program_structure(cell)
                        assert run_inprocess(render_program(cell).text)[0] == 225


@pytest.mark.parametrize("template_id", R1)
def test_random_cells_run_and_line_maps(template_id):
    run_checks_for_template(template_id, max_seconds=10.0)


@pytest.mark.parametrize("template_id", R1)
def test_determinism(template_id):
    run_determinism(template_id)


@pytest.mark.parametrize("template_id", R1)
def test_donors(template_id):
    run_donor_checks(template_id)


@pytest.mark.parametrize("template_id", R1)
def test_skeleton_depends_only_on_structure(template_id):
    from gen_common import sample_cells

    from rc.gen.templates.base import replace_cell

    for cell in sample_cells(template_id, 60, seed=9):
        other = replace_cell(
            cell,
            start=10 + (cell.start + 7) % 80,
            inc=10 + (cell.inc + 5) % 30,
            target=cell.keys[1] if cell.target == cell.keys[0] else cell.keys[0],
            operator="v+100" if cell.operator != "v+100" else "v//5",
            note_value=None if cell.note_value is None else cell.note_value + 1,
        )
        a, b = render_program(cell), render_program(other)
        assert len(a.text.splitlines()) == len(b.text.splitlines())
        assert a.lines == b.lines
