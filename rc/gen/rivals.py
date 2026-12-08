"""Rival explanations as program edits, executed by the oracle (runbook S2.2).

A rival is a small edit to the recipient program (or to a donor program) that makes the interpreter print what
that explanation would predict. Nothing is computed by hand, so the predictions stay right for aliases, helper
calls and loops. ``rival_programs`` builds the edited programs for every donor; ``compute_rivals`` runs them
under every operator and returns ``{operator: {rival: {donor: prediction}}}``.

Rival              Base       Edit (line tag)
value              recipient  read line becomes ``v = <donor's true v>``
instruction        recipient  update re-rendered with the donor's target and increment (update, data)
binding            recipient  update re-rendered with the donor's target and the recipient's increment (update, data)
none               recipient  no edit
donor_copy         donor      operator line replaced by the training operator ``v - c`` (the donor's own training answer)
stale_note         recipient  ``v = <note_value>``                     (stale notes only)
stale_plus_donor_update      ``v = <note_value> + <donor inc>``        (stale notes only)
stale_plus_recipient_update  ``v = <note_value> + <recipient inc>``    (stale notes only)
wrong_key          recipient  read line reads the recipient's updated record instead of the queried one
wrong_key_donor    donor      read line reads the recipient's updated record's key in the donor
alias_as_copy      donor      the alias assignment becomes a copy (``alias_0``); for copy cells the write-back is dropped
prior              recipient  ``v = 100``
decoy_applied      donor      every update to the decoy copy (``decoy_k``) goes to the real handle instead
call_skipped       donor      the update call is deleted (via_call cells only)
condition_ignored  donor      ``if <cond>:`` becomes ``if True:`` (R3 only)

``alias_as_copy`` and ``call_skipped`` both mean "the donor's update is lost", so they are structural twins and
``rc.gen.distinct`` does not treat their equality as a collision. The three conditional rivals are recorded for
every triad they apply to but are not part of the four-way triad rule.

Every edit except ``donor_copy`` leaves the operator line alone, so the oracle runs each edited program once and
applies all six operators to the same interpreter state (``Oracle.run_ops``).
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from rc.gen.oracle import Oracle
from rc.gen.render import render_program
from rc.gen.schema import OPERATORS, FactorCell, Program
from rc.gen.templates import get_template
from rc.gen.templates.base import OPERATOR_LINES, replace_cell
from rc.gen.templates.engine import RecordTemplate

DONORS = ("D1", "D2", "D3")
CORE_RIVALS = (
    "value", "instruction", "binding", "none", "donor_copy",
    "stale_note", "stale_plus_donor_update", "stale_plus_recipient_update",
    "wrong_key", "wrong_key_donor", "alias_as_copy", "prior",
)
CONDITIONAL_RIVALS = ("decoy_applied", "call_skipped", "condition_ignored")
ALL_RIVALS = (*CORE_RIVALS, *CONDITIONAL_RIVALS)
TRIAD_RIVALS = ("value", "instruction", "binding", "none")
TRAIN_OPERATOR = "v-c"
PRIOR_VALUE = 100


@dataclass(frozen=True)
class RivalProgram:
    """One edited program. ``changed`` are the 1-based lines that differ from ``base``; ``allowed`` those the edit may touch."""

    name: str
    donor: str
    base: str  # "recipient" or a donor name
    text: str
    changed: tuple[int, ...]
    allowed: tuple[int, ...]
    fixed_operator: str | None = None  # donor_copy always uses the training operator


def _template(cell: FactorCell) -> RecordTemplate:
    tpl = get_template(cell.template_id)
    if not isinstance(tpl, RecordTemplate):
        raise TypeError(f"{cell.template_id} is not a RecordTemplate")
    return tpl


def _is_tier2(cell: FactorCell) -> bool:
    from rc.gen.templates import is_tier2

    return is_tier2(cell.template_id)


def _lines(text: str) -> list[str]:
    return text.splitlines()


def _join(lines: Sequence[str]) -> str:
    return "\n".join(lines) + "\n"


def _set(program: Program, edits: dict[int, str]) -> str:
    lines = _lines(program.text)
    for number, new in edits.items():
        lines[number - 1] = new
    return _join(lines)


def _indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _changed(base: str, other: str) -> tuple[int, ...]:
    a, b = _lines(base), _lines(other)
    if len(a) != len(b):
        raise ValueError("a rival edit must keep the line count")
    return tuple(i for i, (x, y) in enumerate(zip(a, b, strict=True), start=1) if x != y)


def _swap_key(expr: str, old: str, new: str) -> str:
    out = re.sub(rf"\b{re.escape(old)}\b", new, expr)
    if out == expr:
        raise ValueError(f"key {old!r} not found in {expr!r}")
    return out


def _data_lines(program: Program) -> list[int]:
    return sorted(n for tag, n in program.lines.items() if tag == "data" or tag.startswith("data_"))


def prefix_and_suffix(text: str, program: Program) -> tuple[str, str]:
    """Split program text at the operator line: everything before it, and the operator line plus print."""
    lines = _lines(text)
    cut = program.lines["operator"] - 1
    return _join(lines[:cut]), _join(lines[cut:])


# Tier 2 keeps ``c`` in scope (``c = <params['c']>``), so the operator line uses that name.
TIER2_OPERATOR_LINES: dict[str, str] = {
    "v-c": "x = v - c",
    "v+c": "x = v + c",
    "v*3": "x = v * 3",
    "v+100": "x = v + 100",
    "v//5": "x = v // 5",
    "max(v,c)": "x = max(v, c)",
}


def operator_suffix(operator: str, *, tier2: bool = False) -> str:
    line = TIER2_OPERATOR_LINES[operator] if tier2 else OPERATOR_LINES[operator]
    return f"{line}\nprint(x)\n"


def _tier2_rival_programs(
    recipient: FactorCell,
    donors: dict[str, FactorCell],
    donor_v: dict[str, int],
    operator: str | None = None,
) -> list[RivalProgram]:
    """Tier 2 rivals: value/instruction/binding/none, donor_copy, stale*, wrong_key via cache, prior, alias_as_copy."""
    op = operator or recipient.operator
    rec = replace_cell(recipient, operator=op)
    r_prog = render_program(rec)
    r_lines = r_prog.lines
    out: list[RivalProgram] = []

    def add(name: str, donor: str, base_name: str, base_text: str, text: str, allowed: Sequence[int],
            fixed: str | None = None) -> None:
        out.append(RivalProgram(name, donor, base_name, text, _changed(base_text, text), tuple(sorted(allowed)), fixed))

    note = rec.note_value if rec.note != "none" else None
    read = r_lines["read"]

    for dn in DONORS:
        d_cell = replace_cell(donors[dn], operator=op)
        d_prog = render_program(d_cell)
        d_lines = d_prog.lines
        v_d = donor_v[dn]

        add("value", dn, "recipient", r_prog.text, _set(r_prog, {read: f"v = {v_d}"}), [read])
        for name, cell in (
            ("instruction", replace_cell(rec, target=d_cell.target, inc=d_cell.inc)),
            ("binding", replace_cell(rec, target=d_cell.target)),
        ):
            allowed = [r_lines["update"], r_lines["init"]]
            add(name, dn, "recipient", r_prog.text, render_program(cell).text, allowed)
        add("none", dn, "recipient", r_prog.text, r_prog.text, [])
        train_line = TIER2_OPERATOR_LINES[TRAIN_OPERATOR]
        add("donor_copy", dn, dn, d_prog.text, _set(d_prog, {d_lines["operator"]: train_line}),
            [d_lines["operator"]], fixed=TRAIN_OPERATOR)
        if note is not None:
            add("stale_note", dn, "recipient", r_prog.text, _set(r_prog, {read: f"v = {note}"}), [read])
            add("stale_plus_donor_update", dn, "recipient", r_prog.text,
                _set(r_prog, {read: f"v = {note} + {d_cell.inc}"}), [read])
            add("stale_plus_recipient_update", dn, "recipient", r_prog.text,
                _set(r_prog, {read: f"v = {note} + {rec.inc}"}), [read])
        # Sentinels chosen to stay clear of prior (100) and of typical 1–3 digit Tier 2 states.
        add("wrong_key", dn, "recipient", r_prog.text, _set(r_prog, {read: "v = 77"}), [read])
        add("wrong_key_donor", dn, dn, d_prog.text, _set(d_prog, {d_lines["read"]: "v = 88"}), [d_lines["read"]])
        add("prior", dn, "recipient", r_prog.text, _set(r_prog, {read: f"v = {PRIOR_VALUE}"}), [read])
        # alias_as_copy / call_skipped / decoy are Tier 1 record-store edits; Tier 2 handles sit after
        # recompute, so those edits do not separate from value and are omitted here.
    return out


def rival_programs(
    recipient: FactorCell,
    donors: dict[str, FactorCell],
    donor_v: dict[str, int],
    operator: str | None = None,
) -> list[RivalProgram]:
    """Every rival edit for one triad, as programs. ``donor_v`` is each donor's true ``v`` (from the oracle).

    ``operator`` selects which operator's text the edits start from (it only matters for the diff test and for
    ``donor_copy``; the prefix before the operator line is identical for every operator).
    """
    if _is_tier2(recipient):
        return _tier2_rival_programs(recipient, donors, donor_v, operator)
    op = operator or recipient.operator
    rec = replace_cell(recipient, operator=op)
    r_prog = render_program(rec)
    r_lines = r_prog.lines
    tpl = _template(rec)
    names = tpl.names(tpl.variant_of(rec))
    handles = list(names.handles[: rec.alias_hops])
    out: list[RivalProgram] = []

    def add(name: str, donor: str, base_name: str, base_text: str, text: str, allowed: Sequence[int],
            fixed: str | None = None) -> None:
        out.append(RivalProgram(name, donor, base_name, text, _changed(base_text, text), tuple(sorted(allowed)), fixed))

    note = rec.note_value if rec.note != "none" else None
    wrong_expr = _swap_key(r_prog.query_expr, rec.queried, rec.target)
    read = r_lines["read"]

    for dn in DONORS:
        d_cell = replace_cell(donors[dn], operator=op)
        d_prog = render_program(d_cell)
        d_lines = d_prog.lines
        v_d = donor_v[dn]

        add("value", dn, "recipient", r_prog.text, _set(r_prog, {read: f"v = {v_d}"}), [read])

        for name, cell in (
            ("instruction", replace_cell(rec, target=d_cell.target, inc=d_cell.inc)),
            ("binding", replace_cell(rec, target=d_cell.target)),
        ):
            allowed = [r_lines["update"], *_data_lines(r_prog)]
            add(name, dn, "recipient", r_prog.text, render_program(cell).text, allowed)

        add("none", dn, "recipient", r_prog.text, r_prog.text, [])

        train_line = OPERATOR_LINES[TRAIN_OPERATOR]
        add("donor_copy", dn, dn, d_prog.text, _set(d_prog, {d_lines["operator"]: train_line}),
            [d_lines["operator"]], fixed=TRAIN_OPERATOR)

        if note is not None:
            add("stale_note", dn, "recipient", r_prog.text, _set(r_prog, {read: f"v = {note}"}), [read])
            add("stale_plus_donor_update", dn, "recipient", r_prog.text,
                _set(r_prog, {read: f"v = {note} + {d_cell.inc}"}), [read])
            add("stale_plus_recipient_update", dn, "recipient", r_prog.text,
                _set(r_prog, {read: f"v = {note} + {rec.inc}"}), [read])

        add("wrong_key", dn, "recipient", r_prog.text, _set(r_prog, {read: f"v = {wrong_expr}"}), [read])
        add("wrong_key_donor", dn, dn, d_prog.text,
            _set(d_prog, {d_lines["read"]: f"v = {_swap_key(d_prog.query_expr, d_cell.queried, rec.target)}"}),
            [d_lines["read"]])
        add("prior", dn, "recipient", r_prog.text, _set(r_prog, {read: f"v = {PRIOR_VALUE}"}), [read])

        # alias_as_copy: the alias assignment becomes a copy, or, for copy cells, the write-back is dropped.
        if d_cell.alias == "alias":
            store = tpl.store(tpl.variant_of(d_cell))
            copy_line = f"{handles[0]} = {tpl.copy_expr(tpl.variant_of(d_cell), store)}"
            add("alias_as_copy", dn, dn, d_prog.text, _set(d_prog, {d_lines["alias_0"]: copy_line}), [d_lines["alias_0"]])
        else:
            wb = d_lines["writeback"]
            add("alias_as_copy", dn, dn, d_prog.text, _set(d_prog, {wb: _indent(_lines(d_prog.text)[wb - 1]) + "pass"}), [wb])

        # decoy_applied: updates to the decoy copy go to the real handle.
        decoy_tags = sorted((t for t in d_lines if t.startswith("decoy_")), key=lambda t: d_lines[t])
        edits: dict[int, str] = {}
        pattern = re.compile(rf"\b({re.escape(names.snap)}|{re.escape(names.snap_alias)})\b")
        for tag in decoy_tags:
            n = d_lines[tag]
            edits[n] = pattern.sub(handles[-1], _lines(d_prog.text)[n - 1])
        if edits:
            add("decoy_applied", dn, dn, d_prog.text, _set(d_prog, edits), list(edits))

        if d_cell.via_call:
            n = d_lines["update"]
            add("call_skipped", dn, dn, d_prog.text,
                _set(d_prog, {n: _indent(_lines(d_prog.text)[n - 1]) + "pass"}), [n])

        if "cond" in d_lines:
            n = d_lines["cond"]
            add("condition_ignored", dn, dn, d_prog.text,
                _set(d_prog, {n: _indent(_lines(d_prog.text)[n - 1]) + "if True:"}), [n])
    return out


Rivals = dict[str, dict[str, dict[str, int]]]  # operator -> rival -> donor -> prediction


@dataclass(frozen=True)
class TriadRuns:
    """Everything the oracle said about one triad."""

    answers: dict[str, dict[str, int]]  # operator -> {"R": .., "D1": .., ...} (the programs' own printed answers)
    donor_v: dict[str, int]
    recipient_v: int
    rivals: Rivals


def compute_rivals(
    oracle: Oracle,
    recipient: FactorCell,
    donors: dict[str, FactorCell],
    operators: Sequence[str] = OPERATORS,
) -> TriadRuns:
    """Run the recipient, the donors and every rival edit under every operator."""
    ops = list(operators)
    tier2 = _is_tier2(recipient)
    suffixes = [operator_suffix(o, tier2=tier2) for o in ops]
    r_prog = render_program(recipient)
    r_pre, _ = prefix_and_suffix(r_prog.text, r_prog)
    base_runs = oracle.run_ops(r_pre, suffixes)
    recipient_v = _need_v(base_runs.v)
    answers: dict[str, dict[str, int]] = {o: {"R": a} for o, a in zip(ops, base_runs.answers, strict=True)}

    donor_v: dict[str, int] = {}
    donor_runs = {}
    for dn in DONORS:
        d_prog = render_program(donors[dn])
        pre, _ = prefix_and_suffix(d_prog.text, d_prog)
        donor_runs[dn] = oracle.run_ops(pre, suffixes)
        donor_v[dn] = _need_v(donor_runs[dn].v)
        for o, a in zip(ops, donor_runs[dn].answers, strict=True):
            answers[o][dn] = a

    rivals: Rivals = {o: {} for o in ops}
    for rp in rival_programs(recipient, donors, donor_v):
        base_prog = render_program(replace_cell(recipient, operator=ops[0]))
        pre, _ = prefix_and_suffix(rp.text, base_prog)
        if rp.fixed_operator is not None:
            # The operator line is part of the edit: run exactly that one.
            result = oracle.run_ops(pre, [operator_suffix(rp.fixed_operator, tier2=tier2)]).answers[0]
            for o in ops:
                rivals[o].setdefault(rp.name, {})[rp.donor] = result
            continue
        run = oracle.run_ops(pre, suffixes)
        for o, a in zip(ops, run.answers, strict=True):
            rivals[o].setdefault(rp.name, {})[rp.donor] = a
    return TriadRuns(answers, donor_v, recipient_v, rivals)


def _need_v(v: int | None) -> int:
    if v is None:
        raise ValueError("program did not set an integer v")
    return v


def donor_probe(oracle: Oracle, recipient: FactorCell, donors: dict[str, FactorCell]) -> tuple[int, int]:
    """Two family constants for the sampling screen, from two oracle runs on D1.

    Returns ``(other_value, decoy_delta)``: ``v`` when D1 reads the recipient's updated record (``wrong_key_donor``), and
    how much applying the decoy updates to the real handle adds to D1's value (``decoy_applied`` minus ``value``;
    0 when that edit is inert).
    """
    d1 = donors["D1"]
    programs = {rp.name: rp for rp in rival_programs(recipient, donors, {d: 0 for d in DONORS}) if rp.donor == "D1"}
    base = render_program(replace_cell(d1, operator=recipient.operator))

    def v_of(text: str) -> int:
        pre, _ = prefix_and_suffix(text, base)
        return _need_v(oracle.run_ops(pre, [operator_suffix(TRAIN_OPERATOR)]).v)

    other = v_of(programs["wrong_key_donor"].text)
    delta = v_of(programs["decoy_applied"].text) - v_of(base.text) if "decoy_applied" in programs else 0
    return other, delta


def screen_values(
    recipient: FactorCell, donors: dict[str, FactorCell], other_value: int, decoy_delta: int = 0
) -> dict[str, dict[str, int]]:
    """Cheap pre-operator estimate of the rival values that are linear in the drawn numbers.

    This is a *sampling screen only*: it lets the builder redraw numbers whose rivals would obviously coincide,
    instead of spending an oracle pass and a logged rejection on each. It never replaces the oracle: the stored
    predictions and the distinctness check always come from executed programs. ``other_value`` is what a donor reads
    for the recipient's updated record and ``decoy_delta`` what the decoy updates add (constants of the family and target).
    """
    out: dict[str, dict[str, int]] = {}
    note = recipient.note_value if recipient.note != "none" else None
    for dn, d in donors.items():
        v = {
            "value": d.start + d.inc,
            "instruction": recipient.start + d.inc,
            "binding": recipient.start + recipient.inc,
            "none": recipient.start,
            "alias_as_copy": d.start,
            "prior": PRIOR_VALUE,
            "wrong_key_donor": other_value,
            "wrong_key": other_value + recipient.inc,
        }
        if decoy_delta:
            v["decoy_applied"] = d.start + d.inc + decoy_delta
        if note is not None:
            v.update(stale_note=note, stale_plus_donor_update=note + d.inc, stale_plus_recipient_update=note + recipient.inc)
        out[dn] = v
    return out


def screen_collides(estimate: dict[str, dict[str, int]]) -> bool:
    """True if two screened rivals share a value for the same donor."""
    return any(len(set(v.values())) < len(v) for v in estimate.values())

