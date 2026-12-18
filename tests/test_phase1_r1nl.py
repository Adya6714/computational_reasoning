"""R1 NL arm generation + smoke tests."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from rc.cli import app
from rc.exp.phase1 import r1_nl
from rc.gen import r1_competition as r1_gen
from rc.gen import r1_nl as gen


def test_nl_writes_matched_length():
    pi = gen.nl_competing_writes(arm="proactive_interference", k=2, query="a", other="b", values=[11, 22])
    nl = gen.nl_competing_writes(arm="nl_non_taking_effect", k=2, query="a", other="b", values=[11, 22])
    assert len(pi) == len(nl) == 4


def test_generate_r1_nl_unique_ids(tmp_path: Path):
    result = gen.generate_r1_nl(
        out=tmp_path / "items",
        n_per_cell=1,
        seed=3,
        tiers=("T0",),
        arms=("proactive_interference", "nl_non_taking_effect"),
        k_values=(0, 1),
    )
    ids = [r["item"]["item_id"] for r in result.records]
    assert len(ids) == len(set(ids))
    check = r1_gen.oracle_check_all(result.records)
    assert check["failures"] == []
    assert check["n_ok"] == len(result.records)


def test_r1nl_smoke_and_cli(tmp_path: Path):
    smoke = r1_nl.run_cpu_smoke(tmp_path / "r1nl", n_per_cell=1)
    assert smoke["n_records"] >= 2
    runner = CliRunner()
    res = runner.invoke(app, ["phase1", "r1nl", "--dry-run", "--out", str(tmp_path / "out")])
    assert res.exit_code == 0, res.output
    plan = r1_nl.dry_run(models=("qwen3-4b",), n_per_cell=1)
    assert "proactive_interference" in plan["arms"]
