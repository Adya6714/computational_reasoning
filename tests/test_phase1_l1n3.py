"""L1 N3 gate vs payload unit + tiny e2e."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from rc.cli import app
from rc.exp import exec_status as mech
from rc.exp.phase1 import l1_n3
from rc.exp.phase1 import l1_pipeline as pipe
from rc.exp.phase1.tiny import olmo3_tiny, write_pair_store


def test_dpo_restore_share():
    assert l1_n3.dpo_restore_share(clean_final=0.0, clean_dpo=1.0, patched=0.5) == pytest.approx(0.5)
    assert math.isnan(l1_n3.dpo_restore_share(clean_final=1.0, clean_dpo=1.0, patched=1.0))
    detail = pipe.dpo_restore_share_detailed(clean_final=0.0, clean_dpo=1.0, patched=0.25)
    assert detail["defined"] is True


def test_plan_proposed_cohort():
    plan = l1_n3.dry_run()
    assert any(c["key"] == "assign_resid_every2" for c in plan["cells"])
    assert plan["proposed_cohort"]["n_rebroken"] == 53
    assert plan["proposed_cohort"]["n_matched_stable_000"] == 53
    assert plan["proposed_cohort"]["n_primary"] == 106
    assert plan["expected_f5_transition_counts"]["101"] == 53
    assert plan["expected_f5_transition_counts"]["000"] == 70
    n = plan["proposed_cohort"]["n_with_sensitivity"]
    assert n == 123
    assert plan["estimate"]["forwards"] == 168 + n + n * 2 + n * (4 * 2 + 16 + 1 + 16 + 1)


def test_l1n3_tiny_e2e(tmp_path: Path):
    store = tmp_path / "pairs"
    write_pair_store(store, n_pairs=3, tiers=("T2", "T3"))
    units = __import__("rc.exp.exec_status_repr", fromlist=["units_from_records"]).units_from_records(
        mech.load_exec_records(store), set_name="v3"
    )
    dpo = olmo3_tiny(n_layers=4, d_model=32, n_heads=4, seed=1)
    final = olmo3_tiny(n_layers=4, d_model=32, n_heads=4, seed=2)
    follow = {}
    for i, u in enumerate(units):
        follow[str(u.item_id)] = (
            {"sft": 1.0, "dpo": 0.0, "final": 1.0}
            if i % 2 == 0
            else {"sft": 0.0, "dpo": 0.0, "final": 0.0}
        )
    result = l1_n3.run_l1n3(
        {
            "top_k": 2,
            "patch_layers": "every_2",
            "seed": 0,
            "inject_fetch_heads": [
                {"layer": 0, "head": 0, "delta": 0.5, "mean_followed": 0.5, "mean_ignored": 0.0},
                {"layer": 0, "head": 1, "delta": 0.3, "mean_followed": 0.3, "mean_ignored": 0.0},
            ],
        },
        tmp_path / "l1n3",
        device="cpu",
        loaded_by_stage={
            "olmo3-7b-think-dpo": dpo,
            "olmo3-7b-think": final,
        },
        units=units,
        follow_override=follow,
    )
    rows = pd.read_parquet(tmp_path / "l1n3" / "rows.parquet")
    assert len(rows) > 0
    assert "dpo_restore_share" in rows.columns
    assert "tag" in rows.columns
    assert (tmp_path / "l1n3" / "SHA256SUMS").is_file()
    assert (tmp_path / "l1n3" / "label_audit.json").is_file()
    assert "result" in result


def test_l1n3_cli(tmp_path: Path):
    runner = CliRunner()
    res = runner.invoke(app, ["phase1", "l1n3", "--dry-run", "--out", str(tmp_path)])
    assert res.exit_code == 0, res.output
