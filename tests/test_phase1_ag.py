"""AG unit tests (CPU only)."""
from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from rc.cli import app
from rc.exp.phase1 import ag


def test_feasibility_and_plan():
    feas = ag.feasibility_report()
    assert feas["download_gb"] == 57.0
    assert feas["min_gpu_gb_practical"] == 80
    assert feas["min_gpu_gb_with_lazy"] == 40
    plan = ag.dry_run(n_per_bucket=10)
    assert plan["n_cells"] == 7  # 6 buckets + intervene
    assert "primary_contrast" in plan


def test_feature_ranking_and_smoke(tmp_path: Path):
    tops = ag.top_features_at_loci({
        "nodes": [
            {"feature_id": "a", "locus": "assign", "activation": 3.0, "layer": 18},
            {"feature_id": "b", "locus": "assign", "activation": 1.0, "layer": 18},
        ]
    })
    assert tops["assign"][0]["feature_id"] == "a"
    cands = ag.candidate_features_separating(
        [{"feature_id": "gate", "activation": 2.0}],
        [{"feature_id": "gate", "activation": 0.1}],
    )
    assert cands[0] == "gate"
    smoke = ag.run_cpu_smoke(tmp_path / "ag")
    assert smoke["sanity"]["ok"]
    assert (tmp_path / "ag" / "smoke.json").is_file()


def test_cli_dry_run_and_smoke(tmp_path: Path):
    runner = CliRunner()
    plan = runner.invoke(app, ["phase1", "ag", "--dry-run", "--out", str(tmp_path / "ag")])
    assert plan.exit_code == 0, plan.output
    smoke = runner.invoke(app, ["phase1", "smoke", "AG", "--out", str(tmp_path / "smoke")])
    assert smoke.exit_code == 0, smoke.output
