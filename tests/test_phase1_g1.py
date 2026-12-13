"""G1 unit + tiny-model non-stub e2e tests (CPU only)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from rc.cli import app
from rc.exp import exec_status as mech
from rc.exp.phase1 import common as c
from rc.exp.phase1 import g1
from rc.exp.phase1.tiny import qwen3_tiny, write_pair_store


def test_plan_includes_freeze_and_random():
    plan = g1.dry_run(n_pairs=12)
    keys = {cell["key"] for cell in plan["cells"]}
    assert "live_into_dead" in keys
    assert "live_into_dead_frozen" in keys
    assert any(k.startswith("rand_set_") for k in keys)
    assert "frozen" in plan["primary_contrast"]
    assert plan["frozen_share_note"].startswith("high share")
    assert len(plan["random_sets"]) == 5
    assert plan["n_pairs"] == 12
    assert plan["estimate"]["forwards"] > 0


def test_default_heads_and_summary():
    heads = g1.default_heads(include_extra=True)
    assert (24, 31) in heads
    assert c.G1_FETCH_HEADS[0] in heads
    rows = [
        {"arm": "i_ii", "layer": 16, "pair_id": "p0", "effect_full": 1.0, "effect_frozen": 0.5, "frozen_share": 0.5},
        {"arm": "i_ii", "layer": 16, "pair_id": "p1", "effect_full": 0.8, "effect_frozen": 0.4, "frozen_share": 0.5},
        {"arm": "i_ii", "layer": 17, "pair_id": "p0", "effect_full": 2.0, "effect_frozen": 0.5, "frozen_share": 0.25},
        {"arm": "iii_six_head", "pair_id": "p0", "role": "live", "effect": 0.3},
        {"arm": "iii_six_head", "pair_id": "p1", "role": "live", "effect": 0.4},
        {"arm": "iii_rand_0", "pair_id": "p0", "role": "live", "effect": 0.1},
        {"arm": "iii_rand_0", "pair_id": "p1", "role": "live", "effect": 0.2},
    ]
    summary = g1.summarise_mediation(rows, seed=0)
    assert "mean_frozen_share" not in summary  # mean-of-ratios is misleading; dropped
    assert summary["per_layer"]["16"]["median_frozen_share"] == 0.5
    assert summary["per_layer"]["16"]["ratio_of_means"] == pytest.approx(0.5)
    assert "lo" in summary["per_layer"]["16"]["frozen_share_ci95"]
    assert "iii_rand_0" in summary["iii_paired_ci95"]["live"]
    assert "does not go through" in summary["interpretation"]


def test_frozen_share_doc_high_means_not_via_heads():
    # high share when freezing barely changes the effect
    assert c.frozen_attention_share(1.0, 0.9) == 0.9


def test_smoke_and_cli(tmp_path: Path):
    smoke = g1.run_cpu_smoke(tmp_path / "g1")
    assert smoke["n_rows"] == 4
    runner = CliRunner()
    res = runner.invoke(app, ["phase1", "g1", "--dry-run", "--out", str(tmp_path / "out")])
    assert res.exit_code == 0, res.output


def test_g1_tiny_qwen3_e2e_nonstub(tmp_path: Path):
    """Real G1 mediation path on tiny Qwen3 → non-empty rows with expected columns."""
    store = tmp_path / "pairs"
    write_pair_store(store, n_pairs=2, tiers=("T0", "T2"))
    records = mech.load_exec_records(store)
    pairs = mech.group_pairs(records)
    assert len(pairs) >= 1
    loaded = qwen3_tiny(n_layers=4, d_model=32, n_heads=4, n_kv=2, seed=1)
    result = g1.run_g1(
        {"n_pairs": 2, "include_extra_head": True, "device": "cpu", "seed": 0},
        tmp_path / "g1_e2e",
        device="cpu",
        loaded=loaded,
        pairs=pairs[:2],
    )
    assert "result" in result
    rows = pd.read_parquet(tmp_path / "g1_e2e" / "rows.parquet")
    assert len(rows) > 0
    for col in ("pair_id", "arm", "clean", "effect_full", "effect_frozen", "frozen_share"):
        assert col in rows.columns
    assert (tmp_path / "g1_e2e" / "SHA256SUMS").is_file()
    # arm iii once per pair (not per layer): at least one iii_six_head row
    assert any(str(a).startswith("iii") for a in rows["arm"].tolist())
