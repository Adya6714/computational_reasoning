"""G2 N1 comparison directions unit + tiny e2e."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from rc.cli import app
from rc.exp import exec_status as mech
from rc.exp.phase1 import g2_n1
from rc.exp.phase1.tiny import qwen3_tiny, write_pair_store


def test_rule_labelled_sets_and_plan():
    cvp = g2_n1.rule_labelled_context_prior(4)
    assert any(r["label"] == "context" for r in cvp)
    assert any(r["label"] == "prior" for r in cvp)
    cs = g2_n1.rule_labelled_copy_suppress(4)
    assert any(r["label"] == "copy" for r in cs)
    plan = g2_n1.dry_run()
    assert "Minder" in str(plan["cells"]) or any("context" in c["key"] for c in plan["cells"])
    assert plan["estimate"]["forwards"] > 0


def test_g2n1_tiny_e2e(tmp_path: Path):
    store = tmp_path / "pairs"
    write_pair_store(store, n_pairs=4, tiers=("T2", "T3"))
    units = __import__("rc.exp.exec_status_repr", fromlist=["units_from_records"]).units_from_records(
        mech.load_exec_records(store), set_name="v3"
    )
    loaded = qwen3_tiny(n_layers=4, d_model=32, n_heads=4, n_kv=2, seed=2)
    g2_n1.run_g2n1(
        {"n_fit": 4, "max_eval": 2, "seed": 0},
        tmp_path / "g2n1",
        loaded=loaded,
        units=units,
    )
    rows = pd.read_parquet(tmp_path / "g2n1" / "rows.parquet")
    assert len(rows) > 0
    assert set(rows["arm"].unique()) >= {"status", "context_vs_prior", "copy_suppress", "random"}
    assert (tmp_path / "g2n1" / "cosines.json").is_file()
    assert (tmp_path / "g2n1" / "SHA256SUMS").is_file()
    # alpha=0 sham bit-identical within tol
    a0 = rows[rows["alpha"] == 0.0]
    assert len(a0) > 0
    assert (a0["clean"] - a0["steered"]).abs().max() <= 0.02


def test_g2n1_cli(tmp_path: Path):
    runner = CliRunner()
    res = runner.invoke(app, ["phase1", "g2n1", "--dry-run", "--out", str(tmp_path)])
    assert res.exit_code == 0, res.output


def test_g2n1_proposed_matched_all_arms_policy():
    policy = g2_n1.site_policy_from_cfg({})
    assert policy["match_g2_site_arms"] == ["random", "status"]
    assert policy["also_run_assign_site_arms"] == []
    proposed = g2_n1.site_policy_from_cfg(
        {
            "match_g2_site_arms": list(g2_n1.PROPOSED_MATCH_G2_SITE_ARMS),
            "also_run_assign_site_arms": list(g2_n1.PROPOSED_ALSO_ASSIGN_SITE_ARMS),
        }
    )
    assert set(proposed["match_g2_site_arms"]) == set(g2_n1.ALL_TRANSFER_ARMS)
    assert set(proposed["also_run_assign_site_arms"]) == {"context_vs_prior", "copy_suppress"}
    assert proposed["proposed_extra_transfer_factor"] == pytest.approx(1.5)
