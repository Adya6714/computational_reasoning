"""G1 unit tests (CPU only)."""
from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from rc.cli import app
from rc.exp.phase1 import common as c
from rc.exp.phase1 import g1


def test_plan_includes_freeze_and_random():
    plan = g1.dry_run(n_pairs=12)
    keys = {cell["key"] for cell in plan["cells"]}
    assert "live_into_dead" in keys
    assert "live_into_dead_frozen" in keys
    assert any(k.startswith("rand_set_") for k in keys)
    assert "frozen_attention_share" in plan["primary_contrast"] or "frozen" in plan["primary_contrast"]
    assert len(plan["random_sets"]) == 5


def test_default_heads_and_summary():
    heads = g1.default_heads(include_extra=True)
    assert (24, 31) in heads
    assert c.G1_FETCH_HEADS[0] in heads
    rows = [
        {"effect_full": 1.0, "effect_frozen": 0.5, "frozen_share": 0.5},
        {"effect_full": 0.8, "effect_frozen": 0.4, "frozen_share": 0.5},
    ]
    summary = g1.summarise_mediation(rows)
    assert summary["mean_frozen_share"] == 0.5


def test_smoke_and_cli(tmp_path: Path):
    smoke = g1.run_cpu_smoke(tmp_path / "g1")
    assert smoke["n_rows"] == 4
    runner = CliRunner()
    res = runner.invoke(app, ["phase1", "g1", "--dry-run", "--out", str(tmp_path / "out")])
    assert res.exit_code == 0, res.output
