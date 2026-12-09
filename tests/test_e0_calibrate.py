"""E0 calibrate grid: Wilson intervals, dry-run cost cap, CLI wiring."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from rc.cli import app
from rc.exp import e0_calibrate as cal

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "campaigns" / "e0_calibrate.yaml"
ROUND_V2 = ROOT / "configs" / "campaigns" / "e0_round1_v2.yaml"


def test_wilson_interval_bounds():
    p, lo, hi = cal.wilson_interval(14, 20)
    assert 0.0 <= lo <= p <= hi <= 1.0
    assert abs(p - 0.7) < 1e-9
    assert cal.wilson_interval(0, 0) == (0.0, 0.0, 0.0)


def test_calibrate_config_and_round_v2():
    cfg = cal.load_calibrate_cfg(CFG)
    assert cfg["prompt_id"] == "P1b"
    assert "requires_freeze" not in cfg
    assert cfg["max_gpu_hours"] == 2.0
    v2 = yaml.safe_load(ROUND_V2.read_text(encoding="utf-8"))
    assert v2["prompt_id"] == "P1b"
    assert v2["requires_freeze"] == "G0-v2"
    assert v2["items"]["filter"]["distractors"] == "PENDING-PI"
    assert v2["gen_config"].endswith("tier1_short.yaml")


def test_grid_cells_and_dry_run_under_cap(capsys):
    cfg = cal.load_calibrate_cfg(CFG)
    gcfg = cal.gen_cfg_of(cfg)
    cells = cal.grid_cells(cfg, gcfg)
    # 3 buckets × 4 distractors × 3 notes
    assert len(cells) == 3 * 4 * 3
    est = cal.dry_run(cfg)
    assert est.hours <= float(cfg["max_gpu_hours"])
    out = capsys.readouterr().out
    assert "P1b" in out and "A100 hours" in out


def test_dry_run_refuses_over_cap():
    cfg = cal.load_calibrate_cfg(CFG)
    cfg = {**cfg, "n_per_cell": 5000, "max_gpu_hours": 0.01}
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
