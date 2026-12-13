"""Phase 1 CLI plan + runner script presence."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from rc.cli import app

ROOT = Path(__file__).resolve().parents[1]


def test_phase1_plan_all():
    runner = CliRunner()
    res = runner.invoke(app, ["phase1", "plan", "all"])
    assert res.exit_code == 0, res.output
    for name in ("AG", "G1", "G2", "R1", "L1", "W1"):
        assert name in res.output
    assert "frozen" in res.output.lower() or "G1" in res.output
    assert "57" in res.output  # transcoder GB


def test_runner_scripts_exist_and_end_flag_pattern():
    qwen = (ROOT / "scripts" / "run_phase1_qwen.sh").read_text(encoding="utf-8")
    olmo = (ROOT / "scripts" / "run_phase1_olmo.sh").read_text(encoding="utf-8")
    assert "P1Q_END" in qwen
    assert "P1O_END" in olmo
    assert "SHA256SUMS" in qwen and "SHA256SUMS" in olmo
    assert 'rm -f "$END_FLAG"' in qwen
    assert "never marks done mid-run" in qwen.splitlines()[3] or "Single end flag" in qwen
    assert "prereg/ledger.jsonl" in qwen
    assert "checkout --detach origin/rc-v1.1" in qwen
    assert "phase1 ag" in qwen and "phase1 g1" in qwen and "phase1 g2" in qwen
    assert "phase1 l1" in olmo and "phase1 w1" in olmo
    assert "--models qwen" in qwen
    assert "--models olmo" in olmo
    # STEPS + disk/GPU diagnostics + result gates
    assert 'STEPS="${STEPS:-' in qwen
    assert 'STEPS="${STEPS:-' in olmo
    assert "df -h /home" in qwen and "df -h /home" in olmo
    assert "nvidia-smi" in qwen and "nvidia-smi" in olmo
    assert "result_ok" in qwen and "result_ok" in olmo
    assert "rows.parquet" in qwen and "rows.parquet" in olmo
    assert "circuit-tracer==0.5.5" in qwen
    assert "want_step" in qwen
    assert "phase1 preflight qwen" in qwen
    assert "phase1 preflight olmo" in olmo
    assert "preflight" in qwen and "preflight" in olmo


def test_campaign_configs_exist():
    for name in ("phase1_qwen.yaml", "phase1_olmo.yaml"):
        path = ROOT / "configs" / "campaigns" / name
        assert path.is_file()
        text = path.read_text(encoding="utf-8")
        assert "gst: 0.18" in text
    qwen = (ROOT / "configs" / "campaigns" / "phase1_qwen.yaml").read_text(encoding="utf-8")
    assert "n_pairs: 320" in qwen
