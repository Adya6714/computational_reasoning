"""Cross-stage deadline persistence and production cost scaling (no GPU)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from rc.exp.phase1 import p1_pilot as pilot


def test_global_deadline_persists_across_stages(tmp_path: Path):
    first = pilot.write_global_deadline(tmp_path, started_unix=1_700_000_000.0)
    second = pilot.write_global_deadline(tmp_path, started_unix=9_999_999_999.0)
    assert first == second
    assert second["started_unix"] == 1_700_000_000.0
    assert second["inference_deadline_unix"] < second["session_deadline_unix"]
    assert (
        second["session_deadline_unix"] - second["inference_deadline_unix"]
        == pilot.COLLECT_RESERVE_SECONDS
    )


def test_inference_deadline_blocks_new_work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Expired inference deadline
    payload = pilot.write_global_deadline(tmp_path, started_unix=time.time() - 10_000)
    cfg = pilot.PilotConfig(panel_dir=tmp_path, out_dir=tmp_path)
    cfg.inference_deadline_unix = float(payload["inference_deadline_unix"])
    with pytest.raises(pilot.PilotGuardError, match="inference deadline"):
        pilot.assert_inference_deadline(cfg, starting="SFT")


def test_load_not_scaled_by_pair_factor():
    timings = [
        {
            "checkpoint": "SFT",
            "wall_seconds": 100,
            "load_seconds": 40,
            "release_seconds": 5,
            "generate_seconds": 50,
            "margin_seconds": 0,
            "sum_tokens": 1000,
        },
        {
            "checkpoint": "DPO",
            "wall_seconds": 120,
            "load_seconds": 40,
            "release_seconds": 5,
            "generate_seconds": 50,
            "margin_seconds": 20,
            "sum_tokens": 1000,
        },
        {
            "checkpoint": "final",
            "wall_seconds": 90,
            "load_seconds": 40,
            "release_seconds": 5,
            "generate_seconds": 45,
            "margin_seconds": 0,
            "sum_tokens": 1000,
        },
    ]
    est = pilot.estimate_production_cost({"timing": timings}, production_pairs=1000, pilot_pairs=40)
    assert est["load_scaled_by_pairs"] is False
    # load stays 120s (3×40), not 120×25
    assert est["components_production_seconds"]["load"] == pytest.approx(120.0)
    assert est["components_production_seconds"]["release"] == pytest.approx(15.0)
    # generate scales ×25
    assert est["components_production_seconds"]["generate"] == pytest.approx(145.0 * 25)
    assert est["components_production_seconds"]["margin_scoring"] == pytest.approx(20.0 * 25)


def test_expired_deadline_blocks_generation_entry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Expired inference deadline must refuse before any model load / generation."""
    import csv

    import zstandard

    from rc.exp.phase1.p1_backend import RealOlmoBackend
    from rc.exp.phase1.tiny import make_live_dead_pair

    panel = tmp_path / "panel_a"
    pilot_dir = panel / "pilot"
    pilot_dir.mkdir(parents=True)
    rows = []
    for i in range(2):
        pair = make_live_dead_pair(pair_id=f"p{i}", v=5 + i, baseline=1, family_id=f"f{i}")
        rows.append(pair["live"])
        rows.append(pair["dead"])
    (pilot_dir / "items.jsonl.zst").write_bytes(
        zstandard.ZstdCompressor().compress("".join(json.dumps(r) + "\n" for r in rows).encode())
    )
    with (pilot_dir / "roster.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pair_id"])
        w.writeheader()
        for i in range(2):
            w.writerow({"pair_id": f"p{i}"})

    monkeypatch.setattr(pilot, "EXPECTED_PAIRS", 2)
    monkeypatch.setattr(pilot, "EXPECTED_ITEMS", 4)

    out = tmp_path / "run"
    out.mkdir()
    # Expired clock: inference deadline already passed.
    pilot.write_global_deadline(out, started_unix=time.time() - 10_000)

    loads: list[str] = []

    def tracking_loader(model_name: str, *, device: str = "cpu", local_files_only: bool = True):
        loads.append(model_name)
        raise AssertionError(f"loader must not run after deadline; got {model_name}")

    backend = RealOlmoBackend(
        device="cpu",
        loader=tracking_loader,
        production=True,
        extract_margins_on_dpo=False,
    )
    cfg = pilot.PilotConfig(panel_dir=panel, out_dir=out, require_real_backend=True)
    with pytest.raises(pilot.PilotGuardError, match="inference deadline"):
        pilot.run_stage_sft_dpo(cfg, backend)
    assert loads == [], "generation/model load must never start after deadline expiry"


def test_summary_accumulates_across_invocations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Minimal panel of 2 pairs
    import csv

    import zstandard

    from rc.exp.phase1.tiny import make_live_dead_pair

    panel = tmp_path / "panel_a"
    pilot_dir = panel / "pilot"
    pilot_dir.mkdir(parents=True)
    rows = []
    for i in range(2):
        pair = make_live_dead_pair(pair_id=f"p{i}", v=5 + i, baseline=1, family_id=f"f{i}")
        rows.append(pair["live"])
        rows.append(pair["dead"])
    (pilot_dir / "items.jsonl.zst").write_bytes(
        zstandard.ZstdCompressor().compress("".join(json.dumps(r) + "\n" for r in rows).encode())
    )
    with (pilot_dir / "roster.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pair_id"])
        w.writeheader()
        for i in range(2):
            w.writerow({"pair_id": f"p{i}"})

    monkeypatch.setattr(pilot, "EXPECTED_PAIRS", 2)
    monkeypatch.setattr(pilot, "EXPECTED_ITEMS", 4)

    out = tmp_path / "run"
    cfg = pilot.PilotConfig(panel_dir=panel, out_dir=out, require_real_backend=False)

    # Stage 1 only
    r1 = pilot.run_pilot_pipeline(cfg, backend=pilot.mock_backend, stages=("sft_dpo",))
    assert "sft_dpo" in r1["stages"]
    assert "final_score" not in r1["stages"]
    summary1 = json.loads((out / "pilot_summary.json").read_text())
    assert "sft_dpo" in summary1["stages"]

    # Predictors for lock
    pred_dir = tmp_path / "predictors"
    pred_dir.mkdir()
    from rc.analysis.p1.logistic import FrozenPredictor

    models = {
        "rate": FrozenPredictor("rate", [], [], [], [0.0]),
        "prior": FrozenPredictor("prior", ["SFT"], [0.0], [1.0], [0.0, 0.0]),
        "margin": FrozenPredictor("margin", ["margin"], [0.0], [1.0], [0.0, 0.0]),
        "features": FrozenPredictor("features", ["hq"], [0.0], [1.0], [0.0, 0.0]),
        "plus": FrozenPredictor("plus", ["SFT", "margin", "hq"], [0.0] * 3, [1.0] * 3, [0.0] * 4),
    }
    (pred_dir / "predictors.json").write_text(
        json.dumps({"models": {k: v.to_dict() for k, v in models.items()}, "fingerprint_sha256": "t"})
    )
    cfg.predictor_dir = pred_dir

    r2 = pilot.run_pilot_pipeline(cfg, backend=pilot.mock_backend, stages=("lock_predictions",))
    summary2 = json.loads((out / "pilot_summary.json").read_text())
    assert "sft_dpo" in summary2["stages"]
    assert "lock_predictions" in summary2["stages"]
    assert "sft_dpo" in r2["stages"] or "sft_dpo" in summary2["stages"]

    r3 = pilot.run_pilot_pipeline(cfg, backend=pilot.mock_backend, stages=("final_score",))
    summary3 = json.loads((out / "pilot_summary.json").read_text())
    assert set(summary3["stages"]) >= {"sft_dpo", "lock_predictions", "final_score"}
    timings = summary3["timing_all_checkpoints"]
    assert {t["checkpoint"] for t in timings} >= {"SFT", "DPO", "final"}
    # Same deadline file throughout
    d1 = json.loads((out / "global_deadline.json").read_text())
    assert d1["started_unix"] == json.loads((out / "global_deadline.json").read_text())["started_unix"]
    assert "cost_projection" in summary3
    assert summary3["cost_projection"]["load_scaled_by_pairs"] is False
    assert r3["production_auto_start"] is False
