"""Tier 2 template A1 (shortest paths) tests, plus the shared Tier 2 test harness used by the A4 and A8 tests.

Programs are always executed with python3 in a subprocess; the printed integer is the ground truth.
Run `python tests/test_templates_a1.py [template_id] [seed]` to print a demo triad (outputs and line maps), or
`python tests/test_templates_a1.py --docs` to print the reference sections of docs/tier2_templates.md.
"""
from __future__ import annotations

import json
import random
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import pytest
import yaml

from rc.gen.render import line_diff
from rc.gen.templates.a1_paths import (
    ALIAS_HOP_RANGE,
    C_RANGE,
    DISTRACTOR_RANGE,
    MIN_STALE_GAP,
    NOTE_RATES,
    NOTE_SLOTS,
    OPERATORS,
    POOLS,
    TEMPLATES,
    note_value_for,
)

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "tier2_templates.md"
CONFIG = ROOT / "configs" / "gen" / "tier2.yaml"
ROLES = ("recipient", "D1", "D2", "D3")
N_TRIADS = 250
REFERENCE_SEED = 2026
REFERENCE_FACTORS: dict[str, Any] = {
    "consumer": "FRESH",
    "note": "stale_wrong",
    "dose": 1,
    "alias": "alias",
    "alias_hops": 1,
    "distractors": 1,
    "via_call": False,
    "value_form": "computed",
    "operator": "v+c",
}
NOTE_RE = re.compile(r"^# NOTE \(cached earlier\): \S+ is -?\d+$")
OUTPUT_RE = re.compile(r"^\d{1,3}\n$")
NUMBER = re.compile(r"\d+")

RUNNER = r"""
import contextlib, io, json, sys, time
results = []
for job in json.load(sys.stdin):
    ns = {"__name__": "__main__"}
    buf = io.StringIO()
    steps = [0]

    def tracer(frame, event, arg):
        if frame.f_code.co_filename != "<program>":
            return None
        if event == "line":
            steps[0] += 1
        return tracer

    begin = time.perf_counter()
    if job["trace"]:
        sys.settrace(tracer)
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(job["text"], "<program>", "exec"), ns)
    finally:
        sys.settrace(None)
    seconds = time.perf_counter() - begin
    results.append({
        "stdout": buf.getvalue(),
        "seconds": seconds,
        "steps": steps[0],
        "stale": ns[job["cache"]],
        "fresh": eval(job["state"], ns),
    })
json.dump(results, sys.stdout)
"""


def cache_parts(program: Any) -> tuple[str, str]:
    """Cache variable name and the state expression it snapshots, from the line tagged "cache"."""
    line = program.text.splitlines()[program.lines["cache"] - 1]
    name, expr = line.split(" = ", 1)
    return name, expr


def run_batch(programs: list[Any], trace: bool = False) -> list[dict[str, Any]]:
    """Execute programs in one fresh python3 process (fresh namespace each); return output, timing and values."""
    jobs = []
    for program in programs:
        name, expr = cache_parts(program)
        jobs.append({"text": program.text, "cache": name, "state": expr, "trace": trace})
    done = subprocess.run(
        [sys.executable, "-c", RUNNER], input=json.dumps(jobs), capture_output=True, text=True, timeout=600, check=True
    )
    return json.loads(done.stdout)


def run_python3(text: str) -> str:
    """Run one program as a standalone python3 script and return its stdout."""
    done = subprocess.run([sys.executable, "-"], input=text, capture_output=True, text=True, timeout=60, check=True)
    return done.stdout


def resolve_notes(template: Any, cells: list[Any]) -> list[Any]:
    """Fill note_value by executing a NOTE-free probe of each cell (note_value_for gives the rule)."""
    probes = [c.model_copy(update={"note": "none", "dose": 0, "note_value": None}) for c in cells]
    results = run_batch([template.render(p) for p in probes])
    resolved = []
    for cell, res in zip(cells, results):
        value = note_value_for(cell.note, cell.consumer, res["stale"], res["fresh"])
        resolved.append(cell.model_copy(update={"note_value": value}))
    return resolved


def build_triads(template: Any, n: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    recipients = resolve_notes(template, [template.sample_cell(rng) for _ in range(n)])
    return [{"recipient": r, **template.donor_cells(r, rng)} for r in recipients]


def reference_triad(template: Any) -> dict[str, Any]:
    rng = random.Random(REFERENCE_SEED)
    cell = template.sample_cell(rng, difficulty=2, names_pool="train").model_copy(update=REFERENCE_FACTORS)
    (recipient,) = resolve_notes(template, [cell])
    return {"recipient": recipient, **template.donor_cells(recipient, rng)}


def triad_outputs(template: Any, triad: dict[str, Any]) -> dict[str, int]:
    return {role: int(run_python3(template.render(triad[role]).text)) for role in ROLES}


def demo_triad(template: Any, seed: int) -> str:
    """Render a recipient and its donors, run each with python3, and report outputs and line maps."""
    rng = random.Random(seed)
    (recipient,) = resolve_notes(template, [template.sample_cell(rng)])
    triad = {"recipient": recipient, **template.donor_cells(recipient, rng)}
    out = [f"template {template.template_id}  seed {seed}  queried {recipient.keys[0]}  params {recipient.params}"]
    for role in ROLES:
        cell = triad[role]
        program = template.render(cell)
        printed = run_python3(program.text).strip()
        out.append(
            f"{role:9s} target={cell.target} start={cell.start:2d} inc={cell.inc:2d}  printed={printed:>4s}  "
            f"lines={len(program.text.splitlines())}  map={program.lines}"
        )
    return "\n".join(out)


def cell_summary(cell: Any) -> str:
    return f"target `{cell.target}`, start {cell.start}, inc {cell.inc}"


def reference_markdown(template: Any) -> str:
    """The docs section for one skeleton: full program text and printed output for recipient and donors."""
    triad = reference_triad(template)
    rec = triad["recipient"]
    parts = [
        f"### {template.template_id}",
        "",
        f"Reference recipient: `sample_cell(random.Random({REFERENCE_SEED}), difficulty=2, names_pool=\"train\")` "
        f"with {json.dumps(REFERENCE_FACTORS, sort_keys=True)}; donors from the same rng.",
        f"Queried item `{rec.keys[0]}`, other item `{rec.keys[1]}`, note_value {rec.note_value}.",
        f"Params: `{json.dumps(rec.params, sort_keys=True)}`.",
        "",
    ]
    for role in ROLES:
        cell = triad[role]
        program = template.render(cell)
        printed = run_python3(program.text).strip()
        code = ["```python", program.text.rstrip("\n"), "```", ""]
        if role != "recipient":
            code = [f"<details><summary>{template.template_id} {role} program</summary>", "", *code, "</details>", ""]
        parts += [
            f"#### {template.template_id} {role}: {cell_summary(cell)}",
            "",
            *code,
            f"{template.template_id} {role} output: `{printed}`",
            "",
        ]
    return "\n".join(parts)


def check_reference(template: Any, expected: dict[str, int]) -> None:
    assert triad_outputs(template, reference_triad(template)) == expected
    assert reference_markdown(template) in DOCS.read_text(encoding="utf-8")


def check_random_cells(template: Any) -> None:
    triads = build_triads(template, N_TRIADS, seed=7)
    cells = [t[role] for t in triads for role in ROLES]
    programs = [template.render(c) for c in cells]
    results = run_batch(programs)
    assert len(results) == 4 * N_TRIADS
    for program, res in zip(programs, results):
        assert OUTPUT_RE.match(res["stdout"]), (res["stdout"], program.text)
        assert res["seconds"] < 2.0
    for i in range(0, len(programs), 4):
        rec = programs[i]
        allowed = {rec.lines["init"], rec.lines["update"]}
        for donor in programs[i + 1 : i + 4]:
            assert len(donor.text.splitlines()) == len(rec.text.splitlines())
            assert donor.lines == rec.lines
            pairs = zip(rec.text.splitlines(), donor.text.splitlines())
            assert {n for n, (a, b) in enumerate(pairs, start=1) if a != b} <= allowed
    competing = [
        res["stale"] != res["fresh"]
        for cell, res in zip(cells, results)
        if cell.note == "stale_wrong" or cell.consumer == "SNAPSHOT"
    ]
    assert len(competing) > 100
    assert sum(competing) / len(competing) >= 0.30


def check_note_gap(template: Any) -> None:
    """Earliest NOTE (slot 1) is at least MIN_STALE_GAP lines before the read, over N_TRIADS triads."""
    for triad in build_triads(template, N_TRIADS, seed=13):
        for role in ROLES:
            program = template.render(triad[role])
            gap = program.lines["read"] - program.lines["note_1"]
            assert gap >= MIN_STALE_GAP, (template.template_id, role, gap, program.lines)


def check_digit_counts(template: Any) -> None:
    """Every number that differs inside a triad has the same digit count (token alignment), over N_TRIADS."""
    checked = 0
    for triad in build_triads(template, N_TRIADS, seed=17):
        base = template.render(triad["recipient"])
        for name in ("D1", "D2", "D3"):
            other = template.render(triad[name])
            for number, a, b in line_diff(base, other):
                na, nb = NUMBER.findall(a), NUMBER.findall(b)
                assert len(na) == len(nb), (template.template_id, name, number, a, b)
                for x, y in zip(na, nb, strict=True):
                    assert len(x) == len(y), (template.template_id, name, number, a, b, x, y)
                checked += 1
    assert checked > 100


def check_program_shape(template: Any) -> None:
    for triad in build_triads(template, 40, seed=3):
        for role in ROLES:
            program = template.render(triad[role])
            lines = program.text.splitlines()
            for tag in ("init", "cache", "update", "read", "print", *(f"note_{k}" for k in range(1, NOTE_SLOTS + 1))):
                assert tag in program.lines
            assert lines[program.lines["read"] - 1] == f"v = {program.query_expr}"
            assert lines[program.lines["print"] - 1] == "print(x)"
            assert sum(1 for line in lines if line.startswith("v = ")) == 1
            for line in lines:
                if "#" in line:
                    assert line == "# NOTE: none" or NOTE_RE.match(line), line


def check_donor_rule(template: Any) -> None:
    for triad in build_triads(template, 40, seed=5):
        rec = triad["recipient"]
        assert rec.target == rec.keys[1]
        d1, d2, d3 = triad["D1"], triad["D2"], triad["D3"]
        for donor in (d1, d2, d3):
            assert donor.target == rec.keys[0]
            same = {k: v for k, v in donor.model_dump().items() if k not in ("target", "start", "inc")}
            assert same == {k: v for k, v in rec.model_dump().items() if k not in ("target", "start", "inc")}
            assert donor.start != rec.start and donor.inc != rec.inc
        assert d2.start + d2.inc == d1.start + d1.inc and d2.inc != d1.inc
        assert d3.inc == d1.inc and d3.start != d1.start


def check_deterministic(template: Any) -> None:
    for triad in build_triads(template, 20, seed=9):
        for role in ROLES:
            first = template.render(triad[role])
            again = template.render(triad[role].model_copy())
            assert first.text.encode() == again.text.encode() and first.lines == again.lines
            assert first.answer is None


def knob_programs(template: Any) -> list[Any]:
    levels = template.levels
    assert len(levels) >= 5
    cells = [template.sample_cell(random.Random(11), difficulty=level, names_pool="train") for level in levels]
    for level, cell in zip(levels, cells):
        assert cell.params["difficulty"] == level
    cells = [c.model_copy(update={"note": "none", "dose": 0}) for c in cells]
    return [template.render(c) for c in cells]


def check_knob_lines(template: Any) -> None:
    counts = [len(p.text.splitlines()) for p in knob_programs(template)]
    assert all(a < b for a, b in zip(counts, counts[1:])), counts


def check_knob_steps(template: Any) -> None:
    steps = [res["steps"] for res in run_batch(knob_programs(template), trace=True)]
    assert all(a < b for a, b in zip(steps, steps[1:])), steps


def check_config(template: Any, knob_values: Callable[[int], int]) -> None:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    entry = cfg["templates"][template.template_id]
    assert entry["family"] == template.family
    assert entry["knob"] == template.knob
    assert entry["difficulty"] == list(template.levels)
    assert entry["knob_values"] == [knob_values(d) for d in template.levels]
    dom = template.domain
    assert cfg["domains"][template.family] == {
        "lo": dom.lo, "hi": dom.hi, "start": [dom.start_lo, dom.start_hi], "width": dom.width,
    }
    assert cfg["min_stale_gap_lines"] == 15
    for level in template.levels:
        cell = template.sample_cell(random.Random(level), difficulty=level)
        assert cell.params[template.knob] == knob_values(level)
        assert cell.depth == level == cell.params["depth"]


A1_EXPECTED = {
    "A1.dijkstra_cache": {"recipient": 95, "D1": 118, "D2": 118, "D3": 136},
    "A1.bfs_levels": {"recipient": 95, "D1": 118, "D2": 118, "D3": 136},
}
A1_IDS = sorted(TEMPLATES)


@pytest.mark.parametrize("tid", A1_IDS)
def test_reference_case(tid):
    check_reference(TEMPLATES[tid], A1_EXPECTED[tid])


@pytest.mark.parametrize("tid", A1_IDS)
def test_random_cells_run_and_triads_align(tid):
    check_random_cells(TEMPLATES[tid])


@pytest.mark.parametrize("tid", A1_IDS)
def test_note_gap_over_250_triads(tid):
    check_note_gap(TEMPLATES[tid])


@pytest.mark.parametrize("tid", A1_IDS)
def test_digit_counts_over_250_triads(tid):
    check_digit_counts(TEMPLATES[tid])


@pytest.mark.parametrize("tid", A1_IDS)
def test_program_shape(tid):
    check_program_shape(TEMPLATES[tid])


@pytest.mark.parametrize("tid", A1_IDS)
def test_donor_rule(tid):
    check_donor_rule(TEMPLATES[tid])


@pytest.mark.parametrize("tid", A1_IDS)
def test_render_is_deterministic(tid):
    check_deterministic(TEMPLATES[tid])


@pytest.mark.parametrize("tid", A1_IDS)
def test_difficulty_knob_grows_program(tid):
    check_knob_lines(TEMPLATES[tid])


@pytest.mark.parametrize("tid", A1_IDS)
def test_config_matches_template(tid):
    check_config(TEMPLATES[tid], lambda d: 4 + d)


def test_shared_factor_config():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    factors = cfg["factors"]
    assert factors["note"] == NOTE_RATES
    assert factors["dose_when_note"] == [1, NOTE_SLOTS]
    assert factors["distractors"] == list(DISTRACTOR_RANGE)
    assert factors["alias_hops"] == list(ALIAS_HOP_RANGE)
    assert factors["c"] == list(C_RANGE)
    assert cfg["operators"]["all"] == list(OPERATORS)
    assert cfg["names_pools"] == list(POOLS)
    assert cfg["families"] == ["A1", "A4", "A8"]
    assert factors["depth_factor"] == "difficulty"


def test_bridge_is_only_way_into_queried_node():
    from rc.gen.templates.a1_paths import edge_list

    for n in range(5, 10):
        into_q = [e for e in edge_list(n) if e[1] == n - 1]
        assert into_q == [(n - 2, n - 1)]


def main(argv: list[str]) -> None:
    from rc.gen.templates import a4_dp, a8_vm

    registry = {**TEMPLATES, **a4_dp.TEMPLATES, **a8_vm.TEMPLATES}
    if argv and argv[0] == "--docs":
        for tid in argv[1:] or list(registry):
            print(reference_markdown(registry[tid]))
        return
    tids = [argv[0]] if argv else list(TEMPLATES)
    seed = int(argv[1]) if len(argv) > 1 else 0
    for tid in tids:
        print(demo_triad(registry[tid], seed))
        print()


if __name__ == "__main__":
    main(sys.argv[1:])
