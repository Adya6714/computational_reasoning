"""Fixture donor triads for E2: the design doc's worked example (inv A/B, D1 to D3), shifted per family.

Recipient R updates B and reads A; donors update A instead. Predictions follow the rival edits of runbook S2.2:
value reads the donor's A, instruction applies the donor's update to R, binding moves R's update to A with R's
increment, none is R's own answer. ``tests/test_e2_interchange.py`` re-derives every prediction by executing the
edited programs. Regenerate the committed files with ``uv run python tests/e2_fixture.py``.
"""
from __future__ import annotations

from pathlib import Path

from rc.exp.e2_interchange import Unit, make_unit_id, rejection_reason
from rc.gen.templates.base import OPERATOR_LINES

FIXTURES = Path(__file__).resolve().parent / "fixtures"
DEV_PATH = FIXTURES / "e2_units_dev.jsonl"
TRAIN_PATH = FIXTURES / "e2_units_train.jsonl"
OPS = {
    "v-c": lambda v: v - 7, "v+c": lambda v: v + 7, "v*3": lambda v: v * 3,
    "v+100": lambda v: v + 100, "v//5": lambda v: v // 5, "max(v,c)": lambda v: max(v, 60),
}
LINES = {"init": 1, "snap": 3, "note_1": 4, "update": 5, "read": 6, "print": 8}


def program(a: int, b: int, key: str, inc: int, op: str, read: str = 'inv["A"]') -> dict:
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
    return dict(text=text, lines=dict(LINES), query_expr=read)


def params(f: int) -> dict[str, int]:
    """Worked example (40, 70, 15; D1 50+25, D2 53+22, D3 44+25) shifted by family index f."""
    return dict(a=40 + 2 * f, b=70 - 3 * f, k=15 + f, s1=50 + f, k1=25, s2=53 + f, k2=22, s3=44 + f)


def unit(f: int, op: str, split: str) -> Unit:
    p = params(f)
    a, b, k = p["a"], p["b"], p["k"]
    donors = [(p["s1"], p["k1"]), (p["s2"], p["k2"]), (p["s3"], p["k1"])]
    fn = OPS[op]
    triad_id = f"wex{f:02d}"
    programs = {"recipient": program(a, b, "B", k, op)}
    for name, (s, inc) in zip(("D1", "D2", "D3"), donors):
        programs[name] = program(s, b, "A", inc, op)
    programs["unrelated"] = program(a, b, "B", k, op, read='inv["B"]')
    programs["snapshot"] = program(a, b, "B", k, op, read="snap")
    value = [fn(s + inc) for s, inc in donors]
    return Unit(
        unit_id=make_unit_id(triad_id, op), triad_id=triad_id, family_id=f"fam{f:02d}", split=split, operator=op,
        template_id="WEX.worked_example", value_form="computed", programs=programs,
        predictions=dict(value=value, instruction=[fn(a + inc) for _, inc in donors],
                         binding=[fn(a + k)] * 3, none=[fn(a)] * 3),
        extra_rivals=dict(stale_note=[fn(32)] * 3),
        control_predictions=dict(
            unrelated=dict(value=[fn(b + k)] * 3, instruction=[fn(b)] * 3, binding=[fn(b)] * 3, none=[fn(b + k)] * 3),
            snapshot=dict(none=[fn(a)] * 3, value=value),
            reverse=dict(value=[fn(a)], instruction=[fn(p["s1"])], binding=[fn(p["s1"])],
                         none=[fn(p["s1"] + p["k1"])]),
        ),
    )


def _families(start: int, n: int, operators: tuple[str, ...], split: str) -> list[Unit]:
    """The first n shifts from ``start`` whose units pass distinctness under every operator."""
    out: list[Unit] = []
    f = start
    while len(out) < n * len(operators):
        units = [unit(f, op, split) for op in operators]
        if all(rejection_reason(u.predictions) is None for u in units):
            out.extend(units)
        f += 1
    return out


def dev_units(n_families: int = 6, operators: tuple[str, ...] = ("v*3", "v+100")) -> list[Unit]:
    return _families(0, n_families, operators, "dev")


def train_units(n_families: int = 6, operators: tuple[str, ...] = ("v-c", "v+c")) -> list[Unit]:
    return _families(20, n_families, operators, "train")


def write(path: Path, units: list[Unit]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(u.model_dump_json() + "\n" for u in units), encoding="utf-8")


if __name__ == "__main__":
    write(DEV_PATH, dev_units())
    write(TRAIN_PATH, train_units())
    print(f"wrote {DEV_PATH} and {TRAIN_PATH}")
