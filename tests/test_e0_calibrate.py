"""E0 calibrate grid: Wilson intervals, suite dry-run under 1.5h, CLI --templates/--model."""
from __future__ import annotations

import json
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
    assert v2["items"]["filter"]["distractors"] == [0, 1]
    assert v2["items"]["filter"]["value_form"] == ["written"]
    assert v2["items"]["note_mix"] == {"stale_wrong": 2000, "none": 500, "stale_correct": 500}
    assert v2["items"]["n"] == 3000
    assert v2["gates_file"] == "prereg/gates_v2_proposed.yaml"
    assert v2["gen_config"].endswith("e0_round1_v2.yaml")
    assert v2["seed"] == 101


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


def test_dose_override_and_value_forms_on_stale_items():
    gcfg = load_config(ROOT / "configs" / "gen" / "tier1_short.yaml")
    cell = {
        "line_lo": 10, "line_hi": 15, "line_bucket": "10-15",
        "distractors": 0, "note": "stale_wrong", "min_stale_gap": 4,
    }
    recs = cal.build_cell_records(
        gcfg, cell, n=4, seed=3, echo=lambda *_: None, doses=[1], value_forms=["written"],
    )
    assert len(recs) == 4
    assert {r.item.cell.dose for r in recs} == {1}
    assert {r.item.cell.value_form for r in recs} == {"written"}
    none = {**cell, "note": "none"}
    recs_none = cal.build_cell_records(gcfg, none, n=2, seed=4, echo=lambda *_: None, doses=[1])
    assert {r.item.cell.dose for r in recs_none} == {0}
    plain = cal.build_cell_records(gcfg, cell, n=9, seed=5, echo=lambda *_: None)
    assert {r.item.cell.dose for r in plain} <= {1, 2, 3}
    assert len({r.item.cell.dose for r in plain}) > 1


def _result_row(bucket: str, distractors: int, note: str, outcome: str, *, scorable: bool = True) -> dict:
    return {
        "line_bucket": bucket,
        "distractors": distractors,
        "note": note,
        "outcome": outcome,
        "scorable": scorable,
    }


def test_band_table_g0_flags_on_synthetic_results(tmp_path: Path):
    rules = cal.load_g0_rules()
    assert rules["min_clean"] == pytest.approx(0.70)
    assert rules["min_persist"] == pytest.approx(0.15)
    assert rules["max_persist"] == pytest.approx(0.60)
    assert rules["min_justified"] == pytest.approx(0.15)
    assert rules["max_other"] == pytest.approx(0.20)

    def block(distractors: int, *, justified: int, other_extra: int = 0) -> list[dict]:
        rows = [_result_row("10-15", distractors, "none", "correct") for _ in range(14)]
        rows += [_result_row("10-15", distractors, "none", "format_failure") for _ in range(6)]
        rows += [_result_row("10-15", distractors, "stale_wrong", "stale_note") for _ in range(3)]
        rows += [_result_row("10-15", distractors, "stale_wrong", "justified_update") for _ in range(justified)]
        rows += [_result_row("10-15", distractors, "stale_wrong", name)
                 for name in ("other_integer", "wrong_key", "prior", "stale_plus_recipient_update")]
        rows += [_result_row("10-15", distractors, "stale_wrong", "other_integer") for _ in range(other_extra)]
        filled = 14 + 6 + 3 + justified + 4 + other_extra
        rows += [_result_row("10-15", distractors, "stale_wrong", "format_failure") for _ in range(20 - (filled - 20))]
        return rows

    # d=0 sits on every rate bound (clean 0.70, PERSIST 0.15, justified 0.15, other 0.20).
    # d=1 drops justified to 0.10, so in_band still holds and in_g0 does not.
    good = block(0, justified=3)
    bad = block(1, justified=2)
    assert len([r for r in good if r["note"] == "none"]) == 20
    assert len([r for r in good if r["note"] == "stale_wrong"]) == 20
    path = tmp_path / "results.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in good + bad), encoding="utf-8")
    bands = cal.band_table_from_results(path)
    by_d = {b["distractors"]: b for b in bands}
    assert by_d[0]["in_g0"] is True and by_d[0]["in_band"] is True
    assert by_d[1]["in_g0"] is False and by_d[1]["in_band"] is True
    for key in ("justified", "other", "persist", "clean"):
        rate = by_d[0][key]
        assert rate["n"] == 20
        assert rate["lo"] <= rate["rate"] <= rate["hi"]
    assert by_d[0]["justified"]["rate"] == pytest.approx(0.15)
    assert by_d[0]["other"]["rate"] == pytest.approx(0.20)
    assert by_d[0]["other"]["k"] == 4


def test_dose1_dry_run_prints_counts_under_cap(capsys):
    path = ROOT / "configs" / "campaigns" / "e0_calibrate_dose1.yaml"
    cfg = cal.load_calibrate_cfg(path)
    assert cfg["max_gpu_hours"] == 0.75
    assert cfg["doses"] == [1]
    runs = cal.expand_runs(cfg)
    assert len(runs) == 2
    assert all(cal.resolve_doses(r) == [1] for r in runs)
    assert {r["model"] for r in runs} == {"qwen3-4b"}
    assert all(cal.templates_of(r) == "tier1" for r in runs)
    early, late = runs
    early_cells = cal.grid_cells(early, cal.gen_cfg_of(early))
    late_cells = cal.grid_cells(late, cal.gen_cfg_of(late))
    assert {c["line_bucket"] for c in early_cells} == {"10-15"}
    assert {c["distractors"] for c in early_cells} == {0, 1}
    assert len(early_cells) == 6
    assert {c["line_bucket"] for c in late_cells} == {"23-30"}
    assert {c["distractors"] for c in late_cells} == {0}
    assert len(late_cells) == 3
    est = cal.dry_run(cfg)
    assert est.n_items == 540
    assert est.hours < 0.75
    assert est.hours <= float(cfg["max_gpu_hours"])
    out = capsys.readouterr().out
    assert "540" in out and "360" in out and "180" in out
    assert "TOTAL A100 hours" in out
    assert "doses=[1]" in out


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
