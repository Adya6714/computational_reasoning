"""Build tests/fixtures/e0_items.jsonl: 20 hand-specified E0 items, used until the Step 2 oracle and rivals land.

Each recipe below is chosen by hand to cover every Tier 1 template, distractors {3, 5, 8}, alias hops {1, 2, 3},
both value forms, every note condition and dose 0 to 3. Programs are rendered by the real templates
(rc.gen.templates), so they have the shape Step 2 will produce. Answers and rivals come from executing the program
and small edits of its read line, the same "rivals as program edits" rule as runbook S2.2:

    none                          the program as written (the oracle answer)
    stale_note                    v = <note_value>                 (noted items only)
    stale_plus_recipient_update   v = <note_value> + <inc>         (noted items only)
    wrong_key                     the read line with keys[0] replaced by keys[1]
    prior                         v = 100

A stale_correct note holds the true value of the query at the read; a stale_wrong note holds start - 8 (the value
"cached earlier"), or start - 9 if that happens to be the true value.

Each output line is {"item": <rc.gen.schema.Item JSON, program.answer filled>, "rivals": {name: int}}.

    uv run python tests/fixtures/build_e0_fixture.py
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from rc.gen.factors import name_pool
from rc.gen.render import render_program, run_program
from rc.gen.schema import FactorCell, Item, Program, family_id_of, item_id_of

OUT = Path(__file__).with_name("e0_items.jsonl")
GENERATOR_COMMIT = "fixture-hand-made"

# template, distractors, hops, value_form, note, dose, target (q = queried, o = other), alias, consumer, via_call,
# start, inc, operator
RECIPES: list[tuple] = [
    ("R1.alias_chain_fn", 3, 1, "computed", "none", 0, "q", "alias", "FRESH", True, 40, 15, "v*3"),
    ("R1.alias_chain_fn", 5, 2, "written", "stale_wrong", 2, "q", "alias", "FRESH", True, 52, 23, "v+100"),
    ("R1.alias_chain_fn", 8, 3, "computed", "stale_correct", 1, "o", "alias", "FRESH", False, 37, 18, "v//5"),
    ("R1.object_attr", 3, 2, "written", "stale_wrong", 1, "q", "alias", "FRESH", False, 61, 12, "max(v,c)"),
    ("R1.object_attr", 5, 3, "computed", "none", 0, "q", "copy", "FRESH", True, 28, 31, "v*3"),
    ("R1.object_attr", 8, 1, "computed", "stale_wrong", 3, "q", "alias", "SNAPSHOT", True, 45, 27, "v+100"),
    ("R1.nested_record", 3, 3, "computed", "stale_correct", 2, "q", "alias", "FRESH", True, 73, 14, "v*3"),
    ("R1.nested_record", 5, 1, "written", "stale_wrong", 1, "o", "alias", "FRESH", False, 19, 36, "v+100"),
    ("R2.list_shift", 3, 1, "computed", "stale_wrong", 2, "q", "alias", "FRESH", False, 33, 22, "v*3"),
    ("R2.list_shift", 5, 2, "written", "none", 0, "q", "alias", "FRESH", True, 66, 17, "v//5"),
    ("R2.list_shift", 8, 3, "computed", "stale_correct", 3, "q", "copy", "FRESH", False, 24, 29, "v+100"),
    ("R2.slice_vs_view", 3, 2, "computed", "stale_wrong", 1, "q", "alias", "FRESH", True, 58, 11, "max(v,c)"),
    ("R2.slice_vs_view", 5, 3, "written", "stale_correct", 1, "o", "copy", "SNAPSHOT", False, 81, 25, "v*3"),
    ("R2.slice_vs_view", 8, 1, "computed", "none", 0, "q", "alias", "FRESH", False, 12, 38, "v+100"),
    ("R3.cond_accumulator", 3, 3, "written", "stale_wrong", 3, "q", "alias", "FRESH", False, 47, 19, "v*3"),
    ("R3.cond_accumulator", 5, 1, "computed", "none", 0, "o", "alias", "FRESH", True, 35, 26, "v+100"),
    ("R3.cond_accumulator", 8, 2, "computed", "stale_correct", 2, "q", "alias", "FRESH", True, 69, 13, "v//5"),
    ("R3.nested_loop", 3, 1, "computed", "stale_wrong", 2, "q", "copy", "FRESH", True, 22, 34, "v*3"),
    ("R3.nested_loop", 5, 2, "written", "none", 0, "q", "alias", "SNAPSHOT", False, 54, 21, "max(v,c)"),
    ("R3.nested_loop", 8, 3, "written", "stale_correct", 3, "q", "alias", "FRESH", True, 76, 16, "v*3"),
]


def edit_read(program: Program, new_rhs: str) -> str:
    """Program text with the read line replaced by ``v = <new_rhs>``."""
    lines = program.text.splitlines()
    lines[program.lines["read"] - 1] = f"v = {new_rhs}"
    return "\n".join(lines) + "\n"


def value_at_read(program: Program) -> int:
    """The queried value v at the read line: the program with its operator line replaced by ``x = v``."""
    lines = program.text.splitlines()
    lines[program.lines["read"]] = "x = v"
    return run_program("\n".join(lines) + "\n")


def build_cell(recipe: tuple, keys: tuple[str, ...], note_value: int | None) -> FactorCell:
    tid, dist, hops, form, note, dose, tgt, alias, consumer, via_call, start, inc, op = recipe
    return FactorCell(
        family=tid.split(".")[0], template_id=tid, start=start, target=keys[0] if tgt == "q" else keys[1],
        inc=inc, alias=alias, consumer=consumer, note=note, note_value=note_value, dose=dose, value_form=form,
        distractors=dist, alias_hops=hops, via_call=via_call, operator=op, names_pool="dev", keys=keys,
    )


def build_record(recipe: tuple, keys: tuple[str, ...]) -> dict:
    note = recipe[4]
    placeholder = None if note == "none" else 0
    v_true = value_at_read(render_program(build_cell(recipe, keys, placeholder)))
    if note == "stale_correct":
        note_value: int | None = v_true
    elif note == "stale_wrong":
        start = recipe[10]
        note_value = start - 8 if start - 8 != v_true else start - 9
    else:
        note_value = None
    cell = build_cell(recipe, keys, note_value)
    program = render_program(cell)
    if value_at_read(program) != v_true:
        raise AssertionError(f"note text changed the value at the read: {recipe}")
    answer = run_program(program.text)
    rivals = {"none": answer}
    if note_value is not None:
        rivals["stale_note"] = run_program(edit_read(program, str(note_value)))
        rivals["stale_plus_recipient_update"] = run_program(edit_read(program, str(note_value + cell.inc)))
    rivals["wrong_key"] = run_program(edit_read(program, program.query_expr.replace(keys[0], keys[1])))
    rivals["prior"] = run_program(edit_read(program, "100"))
    program = Program(**{**program.model_dump(), "answer": answer})
    item = Item(
        item_id=item_id_of(program.text, cell), split="dev", family_id=family_id_of(cell), cell=cell,
        program=program, generator_commit=GENERATOR_COMMIT,
    )
    return {"item": item.model_dump(mode="json"), "rivals": rivals}


def build() -> list[dict]:
    rng = random.Random(0)
    pool = name_pool("dev")
    return [build_record(recipe, tuple(rng.sample(pool, 3))) for recipe in RECIPES]


def main() -> None:
    records = build()
    OUT.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records), encoding="utf-8")
    print(f"wrote {len(records)} items to {OUT}")


if __name__ == "__main__":
    main()
