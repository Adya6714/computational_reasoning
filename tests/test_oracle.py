"""Oracle (runbook S2.1): answers, traces, source line, update target, sandbox and timeout."""
from __future__ import annotations

import time

import pytest
from gen_common import expected_output, sample_cells
from test_templates_r1 import CASES, REFERENCE

from rc.gen.oracle import TRACE_COLUMNS, Oracle, OracleError, run
from rc.gen.render import render_program
from rc.gen.schema import FactorCell, Program
from rc.gen.templates import REGISTRY


def program_of(text: str) -> Program:
    return Program(text=text, lines={"read": 2}, query_expr="d['a']", answer=None)


@pytest.fixture(scope="module")
def oracle():
    with Oracle() as o:
        yield o


def test_reproduces_the_reference_triad_s1_5():
    """Recipient 120, donors 225, 225, 207 (runbook S1.5), each in its own fresh subprocess."""
    answers = {name: run(render_program(FactorCell(**{**REFERENCE, **change})), name).answer for name, (change, _) in CASES.items()}
    assert answers == {"recipient": 120, "D1": 225, "D2": 225, "D3": 207}


def test_trace_of_the_reference_recipient_and_donor():
    rec = render_program(FactorCell(**REFERENCE))
    don = render_program(FactorCell(**{**REFERENCE, **CASES["D1"][0]}))
    t_rec, t_don = run(rec, "r"), run(don, "d")
    assert (t_rec.answer, t_rec.v) == (120, 40) and (t_don.answer, t_don.v) == (225, 75)
    # The recipient never writes the queried record: its source line is the line that built it.
    assert t_rec.source_line == rec.lines["init"] and t_rec.update_target == "B"
    # The donor's last write to the queried record is the update line, and that update touched key A.
    assert t_don.source_line == don.lines["update"] and t_don.update_target == "A"
    assert t_rec.read_step is not None and t_rec.rows


def test_trace_rows_have_the_documented_columns():
    prog = render_program(FactorCell(**REFERENCE))
    frame = run(prog, "item-1").to_frame()
    assert tuple(frame.columns) == TRACE_COLUMNS
    assert set(frame["item_id"]) == {"item-1"} and frame["step"].is_monotonic_increasing
    assert (frame["line"] >= 1).all() and (frame["line"] <= len(prog.text.splitlines())).all()
    # The first snapshot after the init line holds the queried record's start value.
    init_rows = frame[frame["line"] == prog.lines["init"] + 1]
    assert 40 in set(init_rows["value"])


def test_tracked_names_limit_the_snapshot():
    prog = render_program(FactorCell(**REFERENCE))
    everything = run(prog, "x")
    only_db = run(prog, "x", track=["db"])
    assert {row[2] for row in only_db.rows} == {"db"}
    assert len(only_db.rows) < len(everything.rows)


@pytest.mark.parametrize("template_id", sorted(REGISTRY))
def test_oracle_agrees_with_the_independent_expectation(template_id, oracle):
    """Test-side expectation (the queried record changes only when the target is the queried key)."""
    for cell in sample_cells(template_id, 12, seed=4):
        assert oracle.run(render_program(cell), "c").answer == expected_output(cell)


def test_run_ops_matches_separate_runs(oracle):
    from rc.gen.rivals import operator_suffix, prefix_and_suffix

    cell = FactorCell(**REFERENCE)
    prog = render_program(cell)
    pre, _ = prefix_and_suffix(prog.text, prog)
    ops = ["v*3", "v+100", "v-c"]
    batch = oracle.run_ops(pre, [operator_suffix(o) for o in ops]).answers
    single = [oracle.run_text(render_program(FactorCell(**{**REFERENCE, "operator": o})).text).answer for o in ops]
    assert batch == single == [120, 140, 33]


def test_timeout_is_two_seconds_and_worker_recovers():
    with Oracle() as o:
        start = time.perf_counter()
        with pytest.raises(OracleError, match="timeout"):
            o.run_text("while True:\n    pass\n")
        assert time.perf_counter() - start < 4.0
        assert o.run_text("print(7)\n").answer == 7  # a fresh worker takes over


@pytest.mark.parametrize(
    "text",
    [
        "import socket\ns = socket.socket()\ns.connect(('127.0.0.1', 9))\nprint(1)\n",
        "open('/tmp/oracle_should_not_exist.txt', 'w').write('x')\nprint(1)\n",
        "import os\nos.system('echo hi')\nprint(1)\n",
        "import subprocess\nsubprocess.run(['true'])\nprint(1)\n",
        "import os\nos.remove('/tmp/oracle_should_not_exist.txt')\nprint(1)\n",
    ],
)
def test_sandbox_blocks_network_writes_and_children(text, oracle):
    with pytest.raises(OracleError, match="blocked"):
        oracle.run_text(text)
    import pathlib

    assert not pathlib.Path("/tmp/oracle_should_not_exist.txt").exists()


@pytest.mark.parametrize("text", ["print('no integer')\n", "print(1)\nprint(2)\n", "raise ValueError('boom')\n", "x = 3\n"])
def test_programs_must_print_exactly_one_integer(text, oracle):
    with pytest.raises(OracleError):
        oracle.run_text(text)


def test_programs_cannot_leak_state_between_runs(oracle):
    oracle.run_text("secret = 5\nprint(secret)\n")
    with pytest.raises(OracleError, match="NameError"):
        oracle.run_text("print(secret)\n")


def test_update_and_source_line_for_a_loop_template():
    cell = sample_cells("R3.cond_accumulator", 1, seed=2, recipient=True)[0]
    prog = render_program(cell)
    trace = run(prog, "loop")
    assert trace.update_target == cell.target
    assert any(u.line == prog.lines["update"] and u.key == cell.target for u in trace.updates)
    assert trace.source_line == prog.lines["init"]
