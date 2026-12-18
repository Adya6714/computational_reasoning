"""Rivals as program edits (runbook S2.2): the reference table, intended-line diffs, applicability."""
from __future__ import annotations

import random

import pytest
from gen_common import POOLS, cfg
from test_templates_r1 import CASES, REFERENCE

from rc.gen.factors import sample_cell
from rc.gen.oracle import Oracle
from rc.gen.render import render_program
from rc.gen.rivals import (
    ALL_RIVALS,
    CONDITIONAL_RIVALS,
    CORE_RIVALS,
    DONORS,
    PRIOR_VALUE,
    compute_rivals,
    rival_programs,
)
from rc.gen.schema import OPERATORS, FactorCell
from rc.gen.templates import REGISTRY, get_template
from rc.gen.templates.base import replace_cell


@pytest.fixture(scope="module")
def oracle():
    with Oracle() as o:
        yield o


def reference_cells():
    recipient = FactorCell(**REFERENCE)
    donors = {d: FactorCell(**{**REFERENCE, **CASES[d][0]}) for d in DONORS}
    return recipient, donors


def triple(table, rival):
    return tuple(table[rival][d] for d in DONORS)


def test_reference_triad_reproduces_the_design_doc_table(oracle):
    """Worked example in docs/design_v1.1.md: value, instruction, binding and none on the held-out operator v*3."""
    recipient, donors = reference_cells()
    runs = compute_rivals(oracle, recipient, donors)
    table = runs.rivals["v*3"]
    assert triple(table, "value") == (225, 225, 207)
    assert triple(table, "instruction") == (195, 186, 195)
    assert triple(table, "binding") == (165, 165, 165)
    assert triple(table, "none") == (120, 120, 120)
    assert runs.answers["v*3"] == {"R": 120, "D1": 225, "D2": 225, "D3": 207}


def test_reference_triad_stale_and_prior_rivals(oracle):
    """The rivals defined by their read-line edit have closed forms; the oracle must agree with them."""
    recipient, donors = reference_cells()
    table = compute_rivals(oracle, recipient, donors).rivals["v*3"]
    assert triple(table, "stale_note") == (96, 96, 96)  # 32 * 3
    assert triple(table, "stale_plus_donor_update") == (171, 162, 171)  # (32 + donor inc) * 3: 25, 22, 25
    assert triple(table, "stale_plus_recipient_update") == (141, 141, 141)  # (32 + 15) * 3
    assert triple(table, "prior") == (PRIOR_VALUE * 3,) * 3
    assert table["alias_as_copy"] == {"D1": 150, "D2": 159, "D3": 132}  # the donors' starts, update lost
    # donor_copy: the donor's own answer under the training operator v - c, whatever operator is asked.
    assert triple(table, "donor_copy") == (75 - 7, 75 - 7, 69 - 7)


@pytest.mark.parametrize("op", OPERATORS)
def test_value_rival_is_the_donors_own_answer(op, oracle):
    recipient, donors = reference_cells()
    runs = compute_rivals(oracle, recipient, donors)
    assert {d: runs.rivals[op]["value"][d] for d in DONORS} == {d: runs.answers[op][d] for d in DONORS}


def test_none_rival_is_the_recipients_ordinary_answer(oracle):
    recipient, donors = reference_cells()
    runs = compute_rivals(oracle, recipient, donors)
    for op in OPERATORS:
        assert set(runs.rivals[op]["none"].values()) == {runs.answers[op]["R"]}


def test_every_core_rival_is_present_for_a_stale_note_recipient(oracle):
    recipient, donors = reference_cells()
    table = compute_rivals(oracle, recipient, donors).rivals["v*3"]
    assert set(CORE_RIVALS) <= set(table)
    for rival in table:
        assert set(table[rival]) == set(DONORS)


def triad_cells(template_id: str, seed: int, **kw):
    rng = random.Random(seed)
    tpl = get_template(template_id)
    recipient = sample_cell(template_id.split(".")[0], rng, cfg(), POOLS[seed % 3], index=seed, template_id=template_id,
                            recipient=True, **kw)
    return recipient, tpl.donor_cells(recipient, rng)


@pytest.mark.parametrize("template_id", sorted(REGISTRY))
def test_each_rival_edit_changes_only_the_intended_line(template_id):
    """Diff test: the lines that differ from the base program are a subset of the lines the rival may touch."""
    seen: set[str] = set()
    for seed in range(40):
        recipient, donors = triad_cells(template_id, seed)
        for rp in rival_programs(recipient, donors, {d: 111 for d in DONORS}):
            seen.add(rp.name)
            assert set(rp.changed) <= set(rp.allowed), (rp.name, rp.donor, rp.changed, rp.allowed)
            if rp.name not in ("none", "donor_copy"):
                assert rp.changed, f"{rp.name} changed nothing"
    assert set(CORE_RIVALS) - {"stale_note", "stale_plus_donor_update", "stale_plus_recipient_update"} <= seen
    assert seen <= set(ALL_RIVALS)


def test_value_edit_replaces_the_read_line_with_the_donors_true_v():
    recipient, donors = reference_cells()
    base = render_program(recipient)
    value = [rp for rp in rival_programs(recipient, donors, {"D1": 75, "D2": 75, "D3": 69}) if rp.name == "value"]
    assert [rp.text.splitlines()[base.lines["read"] - 1] for rp in value] == ["v = 75", "v = 75", "v = 69"]
    assert all(rp.changed == (base.lines["read"],) for rp in value)


def test_instruction_and_binding_edits_move_only_the_update():
    recipient, donors = reference_cells()
    base = render_program(recipient)
    by_name = {(rp.name, rp.donor): rp for rp in rival_programs(recipient, donors, {d: 0 for d in DONORS})}
    update = base.lines["update"] - 1
    inst = by_name["instruction", "D2"].text.splitlines()[update]
    bind = by_name["binding", "D2"].text.splitlines()[update]
    assert '"A"' in inst and "22" in inst  # donor target, donor increment
    assert '"A"' in bind and "15" in bind  # donor target, recipient increment


def test_applicability_of_conditional_and_stale_rivals():
    for template_id in sorted(REGISTRY):
        for seed in range(30):
            recipient, donors = triad_cells(template_id, seed)
            names = {rp.name for rp in rival_programs(recipient, donors, {d: 1 for d in DONORS})}
            assert ("call_skipped" in names) == recipient.via_call
            assert ("condition_ignored" in names) == template_id.startswith("R3")
            assert ("stale_note" in names) == (recipient.note != "none")
            assert "decoy_applied" in names and "alias_as_copy" in names
            assert names - set(CONDITIONAL_RIVALS) <= set(CORE_RIVALS)


def test_alias_as_copy_edits_the_alias_line_or_drops_the_writeback():
    for template_id in sorted(REGISTRY):
        for seed in range(30):
            recipient, donors = triad_cells(template_id, seed)
            base = render_program(donors["D1"])
            rp = next(r for r in rival_programs(recipient, donors, {d: 1 for d in DONORS}) if r.name == "alias_as_copy")
            tag = "alias_0" if donors["D1"].alias == "alias" else "writeback"
            assert rp.changed == (base.lines[tag],)


def test_donor_copy_uses_the_training_operator_whatever_the_operator(oracle):
    recipient, donors = reference_cells()
    runs = compute_rivals(oracle, recipient, donors, operators=["v*3", "v+100", "v-c"])
    for op in ("v*3", "v+100", "v-c"):
        assert triple(runs.rivals[op], "donor_copy") == (68, 68, 62)


def test_rivals_need_no_hand_computed_numbers(oracle):
    """A rival changes when the program changes: the same triad under a different distractor count gives new numbers
    only where the program says so (value is untouched by decoys, decoy_applied is not)."""
    recipient, donors = reference_cells()
    deeper = {"distractors": 7}
    runs_a = compute_rivals(oracle, recipient, donors, ["v*3"]).rivals["v*3"]
    runs_b = compute_rivals(
        oracle, replace_cell(recipient, **deeper), {d: replace_cell(c, **deeper) for d, c in donors.items()}, ["v*3"]
    ).rivals["v*3"]
    assert runs_a["value"] == runs_b["value"]
    assert runs_a["decoy_applied"] != runs_b["decoy_applied"]
