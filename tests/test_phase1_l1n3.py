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
    assert detail["clean_final"] == 0.0
    assert detail["clean_dpo"] == 1.0
    assert detail["patched"] == 0.25


def test_plan():
    plan = l1_n3.dry_run()
    assert any(c["key"] == "assign_resid_every2" for c in plan["cells"])
    assert any(c["key"] == "random_resid_layers" for c in plan["cells"])
    assert any(c["key"] == "random_attn_heads" for c in plan["cells"])
    assert plan["estimate"]["forwards"] > 0
    assert "transition_table" in plan
    assert plan["checkpoint_stages"] == list(pipe.L1N3_CHECKPOINT_STAGES)


def test_l1n3_tiny_e2e(tmp_path: Path):
    store = tmp_path / "pairs"
    write_pair_store(store, n_pairs=3, tiers=("T2", "T3"))
    units = __import__("rc.exp.exec_status_repr", fromlist=["units_from_records"]).units_from_records(
        mech.load_exec_records(store), set_name="v3"
    )
    dpo = olmo3_tiny(n_layers=4, d_model=32, n_heads=4, seed=1)
    final = olmo3_tiny(n_layers=4, d_model=32, n_heads=4, seed=2)
    sft = olmo3_tiny(n_layers=4, d_model=32, n_heads=4, seed=3)
    prefs = {}
    for i, u in enumerate(units):
        prefs[str(u.item_id)] = (
            {"sft": 0.0, "dpo": 1.0, "final": 0.0}
            if i % 2 == 0
            else {"sft": 1.0, "dpo": 1.0, "final": 1.0}
        )
    result = l1_n3.run_l1n3(
        {"n_items": 6, "top_k": 2, "patch_layers": "every_2", "seed": 0},
        tmp_path / "l1n3",
        device="cpu",
        loaded_by_stage={
            "olmo3-7b-think-sft": sft,
            "olmo3-7b-think-dpo": dpo,
            "olmo3-7b-think": final,
        },
        units=units,
        prefer_v_override=prefs,
    )
    rows = pd.read_parquet(tmp_path / "l1n3" / "rows.parquet")
    assert len(rows) > 0
    assert "dpo_restore_share" in rows.columns
    assert "tag" in rows.columns
    assert (tmp_path / "l1n3" / "SHA256SUMS").is_file()
    assert (tmp_path / "l1n3" / "label_audit.json").is_file()
    assert (tmp_path / "l1n3" / "random_controls.json").is_file()
    assert "result" in result


def test_l1n3_cli(tmp_path: Path):
    runner = CliRunner()
    res = runner.invoke(app, ["phase1", "l1n3", "--dry-run", "--out", str(tmp_path)])
    assert res.exit_code == 0, res.output
