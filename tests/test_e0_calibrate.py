"""E0 calibrate grid: Wilson intervals, suite dry-run under 1.5h, CLI --templates/--model."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from rc.cli import app
from rc.exp import e0_calibrate as cal
from rc.gen.factors import is_short_config, line_buckets, load_config

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "campaigns" / "e0_calibrate.yaml"
ROUND_V2 = ROOT / "configs" / "campaigns" / "e0_round1_v2.yaml"
TIER2_SHORT = ROOT / "configs" / "gen" / "tier2_short.yaml"


def test_wilson_interval_bounds():
    p, lo, hi = cal.wilson_interval(14, 20)
    assert 0.0 <= lo <= p <= hi <= 1.0
    assert abs(p - 0.7) < 1e-9
    assert cal.wilson_interval(0, 0) == (0.0, 0.0, 0.0)


def test_calibrate_config_and_round_v2():
    cfg = cal.load_calibrate_cfg(CFG)
    assert cfg["prompt_id"] == "P1b"
    assert "requires_freeze" not in cfg
    assert cfg["max_gpu_hours"] == 1.5
    assert len(cfg["runs"]) == 5
    v2 = yaml.safe_load(ROUND_V2.read_text(encoding="utf-8"))
    assert v2["prompt_id"] == "P1b"
    assert v2["requires_freeze"] == "G0-v2"
    assert v2["items"]["filter"]["distractors"] == "PENDING-PI"
    assert v2["gen_config"].endswith("tier1_short.yaml")


def test_tier2_short_config_is_short_grid():
    assert TIER2_SHORT.is_file()
    gcfg = load_config(TIER2_SHORT)
    assert is_short_config(gcfg)
    assert gcfg["families"] == ["A1", "A4", "A8"]
    assert len(line_buckets(gcfg)) == 3
    assert gcfg["distractors"] == [0, 1, 2, 3]


def test_suite_dry_run_under_cap(capsys):
    cfg = cal.load_calibrate_cfg(CFG)
    runs = cal.expand_runs(cfg)
    assert len(runs) == 5
    assert {r["model"] for r in runs} >= {
        "qwen3-4b", "olmo3-7b-think-sft", "olmo3-7b-think-dpo", "olmo3-7b-think",
    }
    assert any(cal.templates_of(r) == "tier2" for r in runs)
    olmo = next(r for r in runs if r["model"] == "olmo3-7b-think-sft")
    cells = cal.grid_cells(olmo, cal.gen_cfg_of(olmo))
    # Middle line bucket × distractors=1 × notes [none, stale_wrong, stale_correct].
    assert len(cells) == 3
    assert {c["line_bucket"] for c in cells} == {"16-22"}
    assert {c["distractors"] for c in cells} == {1}
    assert {c["note"] for c in cells} == {"none", "stale_wrong", "stale_correct"}

    est = cal.dry_run(cfg)
    assert est.hours <= float(cfg["max_gpu_hours"])
    assert est.hours < 1.5
    out = capsys.readouterr().out
    assert "TOTAL A100 hours" in out and "tier2" in out and "olmo3-7b-think" in out


def test_cli_templates_and_model_filters():
    r = CliRunner().invoke(
        app, ["e0", "calibrate", "--config", str(CFG), "--templates", "tier2", "--model", "qwen3-4b", "--dry-run"]
    )
    assert r.exit_code == 0, r.output
    assert "tier2" in r.output and "qwen3-4b" in r.output
    assert "1 run" in r.output

    r2 = CliRunner().invoke(
        app,
        ["e0", "calibrate", "--config", str(CFG), "--templates", "tier1",
         "--model", "olmo3-7b-think-dpo", "--dry-run"],
    )
    assert r2.exit_code == 0, r2.output
    assert "olmo3-7b-think-dpo" in r2.output


def test_dry_run_refuses_over_cap():
    cfg = cal.load_calibrate_cfg(CFG)
    cfg = {**cfg, "n_per_cell": 5000, "max_gpu_hours": 0.01, "runs": [{
        "name": "blow", "model": "qwen3-4b", "templates": "tier1",
        "gen_config": "configs/gen/tier1_short.yaml", "n_per_cell": 5000,
    }]}
    with pytest.raises(cal.CalibrateError, match="exceeds cap"):
        cal.dry_run(cfg, echo=lambda *_: None)


def test_band_table_marks_g0_cells():
    summaries = [
        {"line_bucket": "10-15", "distractors": 0, "note": "none",
         "clean": {"rate": 0.8, "n": 20, "k": 16, "lo": 0.6, "hi": 0.9},
         "persist": {"rate": 0.0, "n": 0, "k": 0, "lo": 0.0, "hi": 0.0}},
        {"line_bucket": "10-15", "distractors": 0, "note": "stale_wrong",
         "clean": {"rate": 0.0, "n": 0, "k": 0, "lo": 0.0, "hi": 0.0},
         "persist": {"rate": 0.4, "n": 20, "k": 8, "lo": 0.2, "hi": 0.6}},
        {"line_bucket": "10-15", "distractors": 3, "note": "none",
         "clean": {"rate": 0.5, "n": 20, "k": 10, "lo": 0.3, "hi": 0.7},
         "persist": {"rate": 0.0, "n": 0, "k": 0, "lo": 0.0, "hi": 0.0}},
        {"line_bucket": "10-15", "distractors": 3, "note": "stale_wrong",
         "clean": {"rate": 0.0, "n": 0, "k": 0, "lo": 0.0, "hi": 0.0},
         "persist": {"rate": 0.4, "n": 20, "k": 8, "lo": 0.2, "hi": 0.6}},
    ]
    bands = cal.band_table(summaries)
    by_d = {b["distractors"]: b["in_band"] for b in bands}
    assert by_d[0] is True
    assert by_d[3] is False


def test_cli_calibrate_dry_run():
    r = CliRunner().invoke(app, ["e0", "calibrate", "--config", str(CFG), "--dry-run"])
    assert r.exit_code == 0, r.output
    assert "A100 hours" in r.output
    assert "0." in r.output


def test_build_tier2_short_cell_smoke():
    """Oracle-backed: at least one short Tier 2 item lands in the shortest bucket."""
    gcfg = load_config(TIER2_SHORT)
    cell = {
        "line_lo": 37, "line_hi": 45, "line_bucket": "37-45",
        "distractors": 0, "note": "none", "min_stale_gap": 4,
    }
    recs = cal.build_cell_records(gcfg, cell, n=1, seed=1, echo=lambda *_: None)
    assert len(recs) >= 1
    n_lines = len(recs[0].item.program.text.splitlines())
    assert 37 <= n_lines <= 45
