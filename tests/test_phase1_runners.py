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
    for name in ("AG", "G1", "G1b", "G2", "G2n1", "R1", "R1nl", "L1", "L1n3", "W1", "W1b"):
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
    assert "phase1 g1b" in qwen and "phase1 g2n1" in qwen and "phase1 r1nl" in qwen
    assert "phase1 l1" in olmo and "phase1 w1" in olmo
    assert "phase1 l1n3" in olmo and "phase1 w1b" in olmo and "phase1 r1nl" in olmo
    assert "--models qwen" in qwen
    assert "--models olmo" in olmo
    # STEPS + disk/GPU diagnostics + result gates
    assert 'STEPS="${STEPS:-' in qwen
    assert 'STEPS="${STEPS:-' in olmo
    assert "g1b" in qwen and "g2n1" in qwen and "r1nl_qwen" in qwen
    assert "l1n3" in olmo and "w1b" in olmo and "r1nl_olmo" in olmo
    assert "cpu_smoke/fetch_heads" not in olmo
    assert "--w1-out" in olmo
    assert "preflight qwen --steps" in qwen or '--steps "$STEPS"' in qwen
    assert "preflight olmo --steps" in olmo or '--steps "$STEPS"' in olmo
    # Default order: G2/R1 before AG/G1b
    assert 'STEPS="${STEPS:-g2 g2n1 r1_qwen r1nl_qwen g1 g1b ag}"' in qwen
    assert "df -h /home" in qwen and "df -h /home" in olmo
    assert "nvidia-smi" in qwen and "nvidia-smi" in olmo
    assert "result_ok" in qwen and "result_ok" in olmo
    assert "rows.parquet" in qwen and "rows.parquet" in olmo
    assert "circuit-tracer==0.5.5" in qwen
    assert "want_step" in qwen
    assert "phase1 preflight qwen" in qwen
    assert "phase1 preflight olmo" in olmo
    assert "preflight" in qwen and "preflight" in olmo
    assert "intervention_status" in olmo
    # Tar must archive a log snapshot, not redirect into the live log being archived.
    assert "LOG_SNAP" in qwen and "LOG_SNAP" in olmo
    assert 'TAR_LIST+=("$LOG_SNAP" "$STATUS")' in qwen
    assert 'TAR_LIST+=("$LOG_SNAP" "$STATUS")' in olmo
    assert "TAR_DIAG" in qwen and "TAR_DIAG" in olmo


def test_campaign_configs_exist():
    for name in ("phase1_qwen.yaml", "phase1_olmo.yaml"):
        path = ROOT / "configs" / "campaigns" / name
        assert path.is_file()
        text = path.read_text(encoding="utf-8")
        assert "rates_include_gst: true" in text
        assert "a100_rupees_per_hour: 84.24" in text
    qwen = (ROOT / "configs" / "campaigns" / "phase1_qwen.yaml").read_text(encoding="utf-8")
    assert "n_pairs: 320" in qwen
    assert "n_random_sets: 20" in qwen
    olmo = (ROOT / "configs" / "campaigns" / "phase1_olmo.yaml").read_text(encoding="utf-8")
    assert "l1n3_out:" in olmo
