"""R1 generator + tiny-model scoring e2e tests (CPU only)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from typer.testing import CliRunner

from rc.cli import app
from rc.exp.phase1 import r1
from rc.exp.phase1.tiny import qwen3_tiny
from rc.gen import r1_competition as gen


def test_competing_writes_arms():
    other = gen.competing_writes(arm="other_key", k=2, query="aaa", other="bbb", values=[11, 22])
    assert other == ["bbb = 11", "bbb = 22"]
    alias = gen.competing_writes(arm="alias_of_query", k=2, query="aaa", other="bbb", values=[11, 22])
    assert alias[0] == "bbb = aaa"
    assert alias[1:] == ["bbb = 11", "bbb = 22"]
    assert gen.competing_writes(arm="other_key", k=0, query="aaa", other="bbb", values=[]) == []


def test_generate_oracle_verified(tmp_path: Path):
    result = gen.generate_r1(
        out=tmp_path / "r1",
        n_per_cell=2,
        seed=11,
        tiers=("T0", "T1"),
        arms=("other_key", "alias_of_query"),
        k_values=(0, 1, 2),
    )
    assert len(result.records) == 2 * 2 * 3 * 2 * 2  # tiers*arms*k*pairs*live/dead
    check = gen.oracle_check_all(result.records)
    assert check["failures"] == []
    assert check["n_ok"] == check["n_total"]


def test_slope_primary_contrast():
    rows = [
        {"arm": "other_key", "k": 0, "pair_role": "dead", "dead_follow": 0.1},
        {"arm": "other_key", "k": 2, "pair_role": "dead", "dead_follow": 0.3},
        {"arm": "other_key", "k": 4, "pair_role": "dead", "dead_follow": 0.5},
    ]
    slope = gen.slope_dead_follow_by_k(rows)
    assert slope["by_arm"]["other_key"]["slope"] == 0.1


def test_dry_run_cell_count():
    plan = gen.dry_run(n_per_cell=60)
    assert plan["n_cells"] == 40
    assert plan["n_pairs_total"] == 40 * 60


def test_runner_smoke_and_cli(tmp_path: Path):
    smoke = r1.run_cpu_smoke(tmp_path / "r1", n_per_cell=1)
    assert smoke["oracle"]["failures"] == []
    runner = CliRunner()
    dry = runner.invoke(app, ["phase1", "r1-gen", "--dry-run", "--n-per-cell", "2", "--out", str(tmp_path / "g")])
    assert dry.exit_code == 0, dry.output
    gen_cli = runner.invoke(
        app,
        ["phase1", "r1-gen", "--n-per-cell", "1", "--seed", "3", "--out", str(tmp_path / "items")],
    )
    assert gen_cli.exit_code == 0, gen_cli.output


def test_r1_full_size_unique_ids_loadable(tmp_path: Path):
    """n_per_cell=60 × all cells: unique item_ids and load_exec_records accepts the file."""
    from rc.exp import exec_status as mech

    out = tmp_path / "r1_full"
    result = gen.generate_r1(out=out, n_per_cell=60, seed=701)
    ids = [r["item"]["item_id"] for r in result.records]
    assert len(ids) == 40 * 60 * 2
    assert len(ids) == len(set(ids)), "duplicate item_id in full R1 store"
    loaded = mech.load_exec_records(out)
    assert len(loaded) == len(ids)
    loaded_ids = [r.item_id for r in loaded]
    assert len(loaded_ids) == len(set(loaded_ids))


def test_r1_tiny_qwen3_e2e_nonstub(tmp_path: Path):
    """Real R1 scoring path on tiny Qwen3 → non-empty rows with expected columns."""
    gen_result = gen.generate_r1(
        out=tmp_path / "items",
        n_per_cell=1,
        seed=5,
        tiers=("T0",),
        arms=("other_key",),
        k_values=(0, 1),
    )
    loaded = qwen3_tiny(n_layers=3, d_model=32, n_heads=4, n_kv=2, seed=4)
    result = r1.run_r1(
        {"n_per_cell": 1, "device": "cpu", "seed": 5},
        tmp_path / "r1_e2e",
        device="cpu",
        models=["tiny-qwen3"],
        loaded_by_model={"tiny-qwen3": loaded},
        records=gen_result.records,
    )
    assert "result" in result
    rows = pd.read_parquet(tmp_path / "r1_e2e" / "rows.parquet")
    assert len(rows) > 0
    for col in r1.EXPECTED_COLS:
        assert col in rows.columns
    assert (tmp_path / "r1_e2e" / "SHA256SUMS").is_file()
