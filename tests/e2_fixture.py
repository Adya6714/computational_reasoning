"""Fixture donor triads for E2: the design doc's worked example (inv A/B, D1 to D3), shifted per family.

Recipient R updates B and reads A; donors update A instead. Predictions follow the rival edits of runbook S2.2:
value reads the donor's A, instruction applies the donor's update to R, binding moves R's update to A with R's
increment, none is R's own answer. ``tests/test_e2_interchange.py`` re-derives every prediction by executing the
edited programs. Regenerate the committed files with ``uv run python tests/e2_fixture.py``.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from rc.exp.e2_interchange import rejection_reason
from rc.gen.schema import FactorCell, Item, Program, Triad
from rc.gen.templates.base import OPERATOR_LINES

FIXTURES = Path(__file__).resolve().parent / "fixtures"
DEV_PATH = FIXTURES / "e2_triads_dev.jsonl"
TRAIN_PATH = FIXTURES / "e2_triads_train.jsonl"
OPS = {
    "v-c": lambda v: v - 7, "v+c": lambda v: v + 7, "v*3": lambda v: v * 3,
    "v+100": lambda v: v + 100, "v//5": lambda v: v // 5, "max(v,c)": lambda v: max(v, 60),
}
LINES = {"init": 1, "snap": 3, "note_1": 4, "update": 5, "read": 6, "print": 8}
# Cell shared across all fixture items (a minimal valid FactorCell).
# Keys are single-character to match the program's inv["A"], inv["B"]; "C" is a placeholder.
_CELL_BASE = dict(
    family="R1", template_id="R1.worked_example", start=40, target="A", inc=15,
    alias="alias", consumer="FRESH", note="stale_wrong", note_value=32, dose=1,
    value_form="computed", distractors=3, alias_hops=1, via_call=False, operator="v*3",
    names_pool="dev", keys=("A", "B", "C"), params={},
)


def program(a: int, b: int, key: str, inc: int, op: str, read: str = 'inv["A"]') -> Program:
    text = "\n".join([
        f'inv = {{"A": {a}, "B": {b}}}',
        "box = inv",
        'snap = inv["A"]',
        '# NOTE (cached earlier): inv["A"] is 32',
        f'box["{key}"] += {inc}',
        f"v = {read}",
        OPERATOR_LINES[op],
        "print(x)",
    ]) + "\n"
    return Program(text=text, lines=dict(LINES), query_expr=read)


def _make_cell(op: str, start: int, inc: int, target: str = "A") -> FactorCell:
    return FactorCell(**{**_CELL_BASE, "operator": op, "start": start, "inc": inc, "target": target})


def _make_item(prog: Program, cell: FactorCell, split: str, family_id: str) -> Item:
    item_id = hashlib.sha256((prog.text + "\n" + cell.canonical_json()).encode()).hexdigest()[:16]
    return Item(item_id=item_id, split=split, family_id=family_id, cell=cell, program=prog,
                generator_commit="fixture")


def params(f: int) -> dict[str, int]:
    """Worked example (40, 70, 15; D1 50+25, D2 53+22, D3 44+25) shifted by family index f.

    Shifts keep start in [10, 89] and inc in [10, 39] so that FactorCells validate.
    """
    return dict(a=40 + f, b=70 - f, k=15 + (f % 25), s1=50 + f, k1=25, s2=53 + f, k2=22, s3=44 + f)


def triad(f: int, op: str, split: str) -> Triad:
    p = params(f)
    a, b, k = p["a"], p["b"], p["k"]
    donors_params = [(p["s1"], p["k1"]), (p["s2"], p["k2"]), (p["s3"], p["k1"])]
    triad_id = f"wex{f:02d}"
    family_id = f"fam{f:02d}"

    rec_prog = program(a, b, "B", k, op)
    rec_cell = _make_cell(op, a, k, target="B")
    recipient = _make_item(rec_prog, rec_cell, split, family_id)

    donor_items: dict[str, Item] = {}
    for name, (s, inc) in zip(("D1", "D2", "D3"), donors_params):
        d_prog = program(s, b, "A", inc, op)
        d_cell = _make_cell(op, s, inc, target="A")
        donor_items[name] = _make_item(d_prog, d_cell, split, family_id)

    # Build rivals for every operator (the full Triad schema stores all operators).
    all_rivals: dict[str, dict[str, dict[str, int]]] = {}
    valid_ops: list[str] = []
    for o, fn_o in OPS.items():
        value = {d: fn_o(s + inc) for d, (s, inc) in zip(("D1", "D2", "D3"), donors_params)}
        instruction = {d: fn_o(a + inc) for d, (_, inc) in zip(("D1", "D2", "D3"), donors_params)}
        binding = {d: fn_o(a + k) for d in ("D1", "D2", "D3")}
        none_ = {d: fn_o(a) for d in ("D1", "D2", "D3")}
        stale_note = {d: fn_o(32) for d in ("D1", "D2", "D3")}
        all_rivals[o] = dict(value=value, instruction=instruction, binding=binding, none=none_, stale_note=stale_note)
        # Check distinctness for this operator
        preds = {r: [all_rivals[o][r][d] for d in ("D1", "D2", "D3")] for r in ("value", "instruction", "binding", "none")}
        if rejection_reason(preds) is None:
            valid_ops.append(o)

    return Triad(
        triad_id=triad_id, split=split, family_id=family_id, operator=op,
        recipient=recipient, donors=donor_items, rivals=all_rivals,
        valid_operators=valid_ops, token_aligned=False, tokenizer_revision="fixture",
        positions={}, generator_commit="fixture",
    )


def control_programs(f: int, op: str) -> dict[str, Program]:
    """E2-specific control programs for the fixture triad (not part of the Triad schema)."""
    p = params(f)
    a, b, k = p["a"], p["b"], p["k"]
    return {
        "unrelated": program(a, b, "B", k, op, read='inv["B"]'),
        "snapshot": program(a, b, "B", k, op, read="snap"),
    }


def control_predictions(f: int, op: str) -> dict[str, dict[str, list[int]]]:
    """E2-specific control predictions for the fixture triad."""
    p = params(f)
    a, b, k = p["a"], p["b"], p["k"]
    fn = OPS[op]
    value = [fn(s + inc) for s, inc in [(p["s1"], p["k1"]), (p["s2"], p["k2"]), (p["s3"], p["k1"])]]
    return dict(
        unrelated=dict(value=[fn(b + k)] * 3, instruction=[fn(b)] * 3, binding=[fn(b)] * 3, none=[fn(b + k)] * 3),
        snapshot=dict(none=[fn(a)] * 3, value=value),
        reverse=dict(value=[fn(a)], instruction=[fn(p["s1"])], binding=[fn(p["s1"])],
                     none=[fn(p["s1"] + p["k1"])]),
    )


def _families(start: int, n: int, operators: tuple[str, ...], split: str) -> list[Triad]:
    """The first n shifts from ``start`` whose triads pass distinctness under every operator."""
    out: list[Triad] = []
    f = start
    while len(out) < n * len(operators):
        triads = [triad(f, op, split) for op in operators]
        preds_ok = all(
            rejection_reason({r: [t.rivals[t.operator][r][d] for d in ("D1", "D2", "D3")]
                              for r in ("value", "instruction", "binding", "none")}) is None
            for t in triads
        )
        if preds_ok:
            out.extend(triads)
        f += 1
    return out


def dev_triads(n_families: int = 6, operators: tuple[str, ...] = ("v*3", "v+100")) -> list[Triad]:
    return _families(0, n_families, operators, "dev")


def train_triads(n_families: int = 6, operators: tuple[str, ...] = ("v-c", "v+c")) -> list[Triad]:
    return _families(20, n_families, operators, "train")


def write(path: Path, triads: list[Triad]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(t.model_dump_json() + "\n" for t in triads), encoding="utf-8")


if __name__ == "__main__":
    write(DEV_PATH, dev_triads())
    write(TRAIN_PATH, train_triads())
    print(f"wrote {DEV_PATH} and {TRAIN_PATH}")
