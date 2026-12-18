"""G1b unit + tiny e2e (CPU)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from typer.testing import CliRunner

from rc.cli import app
from rc.exp import exec_status as mech
from rc.exp.phase1 import common as c
from rc.exp.phase1 import g1b
from rc.exp.phase1.tiny import qwen3_tiny, write_pair_store


def test_freeze_scopes_and_plan():
    assert set(g1b.FREEZE_SCOPES) == {"answer_only", "read_line_only", "all_after_assign"}
    plan = g1b.dry_run(n_pairs=2)
    assert plan["n_random_sets"] == 20
    assert any(cell["key"] == "seven_head" for cell in plan["cells"])
    assert plan["estimate"]["forwards"] > 0


def test_freeze_positions_scopes():
    assert c.freeze_positions_for_scope(scope="answer_only", n_tokens=10, answer=[9], read=[7], assign=[3]) == [9]
    assert c.freeze_positions_for_scope(scope="read_line_only", n_tokens=10, answer=[9], read=[7, 8], assign=[3]) == [7, 8]
    assert c.freeze_positions_for_scope(scope="all_after_assign", n_tokens=10, answer=[9], read=[7], assign=[3]) == list(
        range(3, 10)
    )


def test_g1b_tiny_e2e(tmp_path: Path):
    store = tmp_path / "pairs"
    write_pair_store(store, n_pairs=1, tiers=("T0",))
    pairs = mech.group_pairs(mech.load_exec_records(store))
    loaded = qwen3_tiny(n_layers=4, d_model=32, n_heads=4, n_kv=2, seed=3)
    result = g1b.run_g1b(
        {"n_pairs": 1, "n_random_sets": 10, "seed": 0},
        tmp_path / "g1b",
        loaded=loaded,
        pairs=pairs[:1],
    )
    assert "result" in result
    rows = pd.read_parquet(tmp_path / "g1b" / "rows.parquet")
    assert len(rows) > 0
    assert "frozen_share" in rows.columns
    assert "attn_literal_live" in rows.columns
    arms = set(str(a) for a in rows["arm"].tolist())
    assert any(a.startswith("ablate_six") for a in arms)
    assert any(a.startswith("ablate_seven") for a in arms)
    assert (tmp_path / "g1b" / "SHA256SUMS").is_file()


def test_g1b_cli_dry_run(tmp_path: Path):
    runner = CliRunner()
    res = runner.invoke(app, ["phase1", "g1b", "--dry-run", "--out", str(tmp_path / "out")])
    assert res.exit_code == 0, res.output
