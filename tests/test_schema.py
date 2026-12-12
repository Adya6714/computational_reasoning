"""Schema models: frozen, validated, and JSON round-trip."""
from __future__ import annotations

import json

import pytest
from gen_common import sample_cells
from pydantic import ValidationError

from rc.gen.render import render_item, render_program
from rc.gen.schema import FactorCell, Item, Program, family_id_of, item_id_of
from rc.gen.templates.base import replace_cell

CELL = {
    "family": "R1", "template_id": "R1.alias_chain_fn", "start": 40, "target": "B", "inc": 15, "alias": "alias",
    "consumer": "FRESH", "note": "stale_wrong", "note_value": 32, "dose": 2, "value_form": "computed",
    "distractors": 5, "alias_hops": 2, "via_call": True, "operator": "v*3", "names_pool": "dev",
    "keys": ("A", "B", "C"),
}


def test_cell_json_round_trip():
    cell = FactorCell(**CELL)
    again = FactorCell.model_validate_json(cell.model_dump_json())
    assert again == cell and isinstance(again.keys, tuple)
    assert FactorCell.model_validate(json.loads(cell.model_dump_json())) == cell


def test_program_and_item_json_round_trip():
    for cell in sample_cells("R1.alias_chain_fn", 5) + sample_cells("R2.list_shift", 5) + sample_cells("R3.nested_loop", 5):
        program = render_program(cell)
        assert Program.model_validate_json(program.model_dump_json()) == program
        item = render_item(cell, "dev", "abc123")
        assert Item.model_validate_json(item.model_dump_json()) == item
        assert item.program.answer is None
        assert len(item.item_id) == 16 and int(item.item_id, 16) >= 0
        assert item.item_id == item_id_of(program.text, cell)
        assert item.family_id == family_id_of(cell)


def test_models_are_frozen():
    cell = FactorCell(**CELL)
    with pytest.raises(ValidationError):
        cell.start = 41  # type: ignore[misc]
    with pytest.raises(ValidationError):
        render_program(cell).text = "x"  # type: ignore[misc]


@pytest.mark.parametrize(
    "change",
    [
        {"start": 9}, {"start": 90}, {"inc": 9}, {"inc": 40}, {"dose": 4}, {"distractors": -1}, {"distractors": 9},
        {"alias_hops": 0}, {"alias_hops": 4}, {"operator": "v/2"}, {"alias": "view"}, {"names_pool": "all"},
        {"target": "Z"}, {"keys": ("A", "B")}, {"keys": ("A", "A", "C")}, {"keys": ("A", "BB", "C")},
        {"template_id": "R2.list_shift"}, {"note": "none"}, {"note_value": None},
    ],
    ids=[
        "start_lo", "start_hi", "inc_lo", "inc_hi", "dose", "distractors_lo", "distractors_hi",
        "hops_lo", "hops_hi", "operator", "alias", "names_pool",
        "target", "keys_short", "keys_dup", "keys_len",
        "template_family", "note_none", "note_value",
    ],
)
def test_validation_rejects(change):
    with pytest.raises(ValidationError):
        FactorCell(**{**CELL, **change})


def test_no_note_cell_is_valid():
    cell = FactorCell(**{**CELL, "note": "none", "note_value": None, "dose": 0})
    assert cell.queried == "A"


def test_item_id_changes_with_cell_and_program():
    a = FactorCell(**CELL)
    b = replace_cell(a, start=41)
    assert item_id_of("p", a) != item_id_of("p", b)
    assert item_id_of("p", a) != item_id_of("q", a)
    assert family_id_of(a) == family_id_of(replace_cell(a, start=41, inc=20, target="A"))
    assert family_id_of(a) != family_id_of(replace_cell(a, distractors=6))


def test_params_default_empty_and_round_trip():
    cell = FactorCell(**CELL)
    assert cell.params == {}
    with_params = FactorCell(**{**CELL, "params": {"nodes": 6, "w_ab": 3}})
    again = FactorCell.model_validate_json(with_params.model_dump_json())
    assert again == with_params and again.params == {"nodes": 6, "w_ab": 3}
    assert with_params.canonical_json() != cell.canonical_json()
    assert item_id_of("p", with_params) != item_id_of("p", cell)
    assert FactorCell(**CELL).params is not FactorCell(**CELL).params


def test_params_must_be_integers_and_cells_stay_frozen():
    with pytest.raises(ValidationError):
        FactorCell(**{**CELL, "params": {"nodes": "six"}})
    with pytest.raises(ValidationError):
        FactorCell(**{**CELL, "params": {"nodes": 2.5}})
    with pytest.raises(ValidationError):
        FactorCell(**CELL).params = {"nodes": 1}  # type: ignore[misc]


def test_donors_copy_params():
    import random

    from rc.gen.templates.base import make_donors

    recipient = FactorCell(**{**CELL, "params": {"nodes": 6}})
    donors = make_donors(recipient, random.Random(0))
    assert all(d.params == {"nodes": 6} for d in donors.values())


TIER2_CELL = {
    **CELL, "family": "A1", "template_id": "A1.dijkstra_cache", "start": 3, "inc": 2, "note_value": None,
    "dose": 1, "distractors": 0, "alias_hops": 0, "keys": ("e1", "e2"), "target": "e2",
    "params": {"difficulty": 1, "n_nodes": 5},
}


def test_tier2_cell_uses_tier2_ranges_and_keeps_params():
    cell = FactorCell(**TIER2_CELL)
    assert cell.params["n_nodes"] == 5 and cell.note_value is None
    assert FactorCell.model_validate_json(cell.model_dump_json()) == cell


@pytest.mark.parametrize("change", [{"start": 0}, {"inc": 0}, {"dose": 4}, {"keys": ("e1",)}, {"note": "none"}])
def test_tier2_cell_still_validated(change):
    with pytest.raises(ValidationError):
        FactorCell(**{**TIER2_CELL, **change})


@pytest.mark.parametrize(
    "change",
    [{"start": 3}, {"inc": 2}, {"distractors": -1}, {"distractors": 9}, {"alias_hops": 0}, {"note_value": None}],
    ids=["start", "inc", "distractors_lo", "distractors_hi", "alias_hops", "note_value"],
)
def test_tier1_hardness_ranges_unchanged_by_tier2_support(change):
    with pytest.raises(ValidationError):
        FactorCell(**{**CELL, **change})
