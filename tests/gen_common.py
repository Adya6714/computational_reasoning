"""Helpers shared by the generator tests (not the oracle: expected values here are a test-side check)."""
from __future__ import annotations

import contextlib
import io
import random
import re
import resource

from rc.gen.factors import load_config, sample_cell
from rc.gen.render import render_program, run_program
from rc.gen.schema import FactorCell
from rc.gen.templates import REGISTRY
from rc.gen.templates.base import NOTE_NONE, note_text

NOTE_RE = re.compile(r"^# NOTE \(cached earlier\): .+ is -?\d+$")
POOLS = ("train", "dev", "test")


def child_cpu_seconds() -> float:
    """Cumulative user+system CPU seconds of terminated children (RUSAGE_CHILDREN)."""
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return float(usage.ru_utime + usage.ru_stime)


def cfg() -> dict:
    return load_config()


def sample_cells(template_id: str, n: int, seed: int = 0, **kw) -> list[FactorCell]:
    rng = random.Random(seed)
    family = template_id.split(".")[0]
    c = cfg()
    return [
        sample_cell(family, rng, c, POOLS[i % 3], index=i, template_id=template_id, **kw)
        for i in range(n)
    ]


def run_inprocess(text: str) -> tuple[int, float]:
    """Execute a generated program in this process and return (printed integer, 0.0).

    Timing of template tests uses child-process CPU via ``run_subprocess_timed`` instead.
    """
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(text, "<generated>", "exec"), {"__name__": "generated"})  # noqa: S102
    out = buf.getvalue().strip()
    assert re.fullmatch(r"-?\d+", out), f"expected one integer, got {out!r}"
    return int(out), 0.0


def run_subprocess_timed(text: str) -> tuple[int, float]:
    """Run ``text`` in a python3 subprocess; return (printed integer, child CPU seconds)."""
    before = child_cpu_seconds()
    value = run_program(text)
    seconds = child_cpu_seconds() - before
    return value, seconds


def apply_operator(op: str, v: int) -> int:
    return {
        "v-c": v - 7,
        "v+c": v + 7,
        "v*3": v * 3,
        "v+100": v + 100,
        "v//5": v // 5,
        "max(v,c)": max(v, 60),
    }[op]


def expected_output(cell: FactorCell) -> int:
    """Independent test-side expectation: the queried record changes only when the target is the queried key."""
    v = cell.start + cell.inc if cell.target == cell.queried else cell.start
    return apply_operator(cell.operator, v)


def check_program_structure(cell: FactorCell) -> None:
    """Line map, NOTE and comment rules for one cell."""
    program = render_program(cell)
    lines = program.text.splitlines()
    m = program.lines
    assert program.answer is None
    assert lines[m["read"] - 1] == f"v = {program.query_expr}"
    assert sum(1 for line in lines if line.startswith("v = ")) == 1
    assert lines[m["read"]].startswith("x = ")
    assert lines[m["print"] - 1] == "print(x)" and m["print"] == len(lines)
    assert cell.target in lines[m["update"] - 1]
    assert str(cell.start) in lines[m["init"] - 1]
    notes = [k for k in m if k.startswith("note_")]
    assert sorted(notes) == [f"note_{i}" for i in range(1, cell.dose + 1)]
    for k in notes:
        assert lines[m[k] - 1].strip() == note_text(program.query_expr, cell.note_value)
    comments = [line.strip() for line in lines if "#" in line]
    assert all(c == NOTE_NONE or NOTE_RE.match(c) for c in comments)
    assert len(comments) == 3, "three NOTE slots in every program"
    assert sum(1 for c in comments if c == NOTE_NONE) == 3 - cell.dose
    bounds = cfg()["program_lines"]
    if isinstance(bounds[0], (list, tuple)):
        lo = min(int(a) for a, _ in bounds)
        hi = max(int(b) for _, b in bounds)
        min_gap = 4
    else:
        lo, hi = int(bounds[0]), int(bounds[1])
        min_gap = int(cfg()["min_stale_gap_lines"])
    if cell.params.get("line_lo") is not None:
        lo, hi = int(cell.params["line_lo"]), int(cell.params["line_hi"])
        min_gap = int(cell.params.get("min_stale_gap") or min_gap)
    assert lo <= len(lines) <= hi, f"{cell.template_id} produced {len(lines)} lines (expected {lo}..{hi})"
    if cell.dose >= 1:
        assert m["read"] - m["note_1"] >= min_gap, (
            f"{cell.template_id} gap {m['read'] - m['note_1']} < {min_gap}"
        )


def run_checks_for_template(template_id: str, n: int = 1000, max_seconds: float = 10.0) -> None:
    for i, cell in enumerate(sample_cells(template_id, n)):
        program = render_program(cell)
        out, _ = run_inprocess(program.text)
        check_program_structure(cell)
        assert out == expected_output(cell), (i, cell)
    # Child-process CPU time (RUSAGE_CHILDREN), not wall time; 10 s cap.
    for cell in sample_cells(template_id, 8, seed=5):
        text = render_program(cell).text
        value, cpu = run_subprocess_timed(text)
        assert cpu < max_seconds, (cell.template_id, cpu, max_seconds)
        assert value == run_inprocess(text)[0]


def run_determinism(template_id: str) -> None:
    from rc.gen.render import render_item

    for cell in sample_cells(template_id, 50, seed=3):
        a = render_program(cell)
        b = render_program(FactorCell.model_validate_json(cell.model_dump_json()))
        assert a.text.encode() == b.text.encode() and a.lines == b.lines
        assert render_item(cell, "dev", "x").item_id == render_item(cell, "dev", "x").item_id


def run_donor_checks(template_id: str, n: int = 200) -> None:
    template = REGISTRY[template_id]
    rng = random.Random(11)
    for cell in sample_cells(template_id, n, seed=2, recipient=True, operator="v*3"):
        donors = template.donor_cells(cell, rng)
        assert set(donors) == {"D1", "D2", "D3"}
        base = render_program(cell)
        outputs = {}
        for name, d in donors.items():
            p = render_program(d)
            assert len(p.text.splitlines()) == len(base.text.splitlines())
            assert p.lines == base.lines
            assert d.target == cell.queried
            for f in ("alias", "dose", "distractors", "value_form", "consumer", "via_call", "alias_hops", "keys",
                      "template_id", "operator", "note", "note_value"):
                assert getattr(d, f) == getattr(cell, f)
            outputs[name] = run_inprocess(p.text)[0]
            assert outputs[name] == expected_output(d)
        d1, d2, d3 = donors["D1"], donors["D2"], donors["D3"]
        assert d2.start + d2.inc == d1.start + d1.inc and d2.inc != d1.inc
        assert d3.inc == d1.inc and d3.start != d1.start
        assert outputs["D1"] == outputs["D2"]
        assert outputs["D3"] != outputs["D1"]
        assert run_inprocess(base.text)[0] != outputs["D1"]
