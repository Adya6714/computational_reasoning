"""Readiness audits and pilot runner CPU fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rc.exp.phase1.p1_pilot import (
    PilotConfig,
    PilotGuardError,
    assert_pilot_only,
    mock_backend,
    run_pilot_pipeline,
    run_stage_sft_dpo,
)

OUT = Path(__file__).resolve().parents[1] / "research" / "p1" / "outputs"


def test_assert_pilot_only_refuses_production_flag():
    panel = OUT / "datasets" / "panel_a"
    if not (panel / "pilot" / "items.jsonl.zst").exists():
        pytest.skip("panel A missing")
    cfg = PilotConfig(panel_dir=panel, out_dir=Path("/tmp/p1_x"), allow_production=True)
    with pytest.raises(PilotGuardError, match="allow_production"):
        assert_pilot_only(cfg)


def test_pilot_pipeline_mock(tmp_path):
    panel = OUT / "datasets" / "panel_a"
    if not (panel / "pilot" / "items.jsonl.zst").exists():
        pytest.skip("panel A missing")
    cfg = PilotConfig(panel_dir=panel, out_dir=tmp_path / "run")
    run_stage_sft_dpo(cfg, mock_backend)
    import csv

    rows = [
        json.loads(line)
        for line in (tmp_path / "run" / "stage_sft_dpo" / "DPO.jsonl").read_text().splitlines()
    ]
    with (tmp_path / "run" / "dpo_margins.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pair_id", "margin"])
        w.writeheader()
        for r in rows:
            if r["pair_role"] == "dead":
                w.writerow({"pair_id": r["pair_id"], "margin": -1.0})
    result = run_pilot_pipeline(cfg, backend=mock_backend)
    assert "sft_dpo" in result["stages"]
    assert "lock_predictions" in result["stages"]
    assert "final_score" in result["stages"]
    assert (tmp_path / "run" / "SHA256SUMS").exists()
    # resume should not fail
    again = run_pilot_pipeline(cfg, backend=mock_backend)
    assert again["stages"]["final_score"]["timing"].get("resumed") or again["stages"]["final_score"]["n_dead"] == 40


def test_final_before_lock_fails(tmp_path):
    panel = OUT / "datasets" / "panel_a"
    if not (panel / "pilot" / "items.jsonl.zst").exists():
        pytest.skip("panel A missing")
    cfg = PilotConfig(panel_dir=panel, out_dir=tmp_path / "run2")
    with pytest.raises(PilotGuardError, match="prediction lock"):
        run_pilot_pipeline(cfg, backend=mock_backend, stages=("final_score",))


def test_readiness_summary_if_present():
    path = OUT / "readiness" / "readiness_summary.json"
    if not path.exists():
        pytest.skip("readiness not run yet")
    summary = json.loads(path.read_text())
    assert "independence_pass" in summary
    assert "predictors_verified" in summary
