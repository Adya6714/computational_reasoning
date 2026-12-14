"""Launcher orchestration tests with mocked ``jl`` (no cloud / GPU)."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "launch_p1_pilot_jarvis.sh"
MOCK_JL = ROOT / "tests" / "fixtures" / "mock_jl.sh"


@pytest.fixture
def jl_env(tmp_path: Path):
    mock_dir = tmp_path / "mock_jl"
    mock_dir.mkdir()
    jl_bin = tmp_path / "jl"
    shutil.copy(MOCK_JL, jl_bin)
    jl_bin.chmod(jl_bin.stat().st_mode | stat.S_IEXEC)

    state = tmp_path / "state"
    fetch = tmp_path / "fetch"
    state.mkdir()
    fetch.mkdir()
    id_file = state / "instance_id.txt"
    id_file.write_text("609998\n")

    env = os.environ.copy()
    env.update(
        {
            "JL_BIN": str(jl_bin),
            "MOCK_JL_DIR": str(mock_dir),
            "INSTANCE_ID": "609998",
            "INSTANCE_ID_FILE": str(id_file),
            "LOCAL_FETCH_DIR": str(fetch),
            "STATE_LOCAL": str(state),
            "SESSION_STARTED_FILE": str(state / "session_started_unix.txt"),
            "PINNED_IMPL_COMMIT": "f95e52c5de61cd967dce6628c368a077d28eac82",
            "WATCH_INTERVAL_SEC": "1",
            "DOWNLOAD_RETRIES": "2",
            "JL_REPO": "/home/cr_a",
            "JL_OUT": "/tmp/p1_pilot/runs/p1_pilot_a",
            "JL_TMP": "/tmp/p1_pilot",
            "LC_ALL": "C",
            "LANG": "C",
        }
    )
    return env, mock_dir, id_file, fetch, state


def run_launcher(env: dict[str, str], *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(LAUNCHER), *args],
        cwd=str(ROOT),
        env=dict(env),
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=check,
    )


def json_deadline(started: float) -> str:
    return json.dumps(
        {
            "started_unix": started,
            "session_deadline_unix": started + 2700,
            "inference_deadline_unix": started + 2400,
            "session_budget_seconds": 2700,
            "collect_reserve_seconds": 300,
            "budget_rupees": 65,
            "rupees_per_hour_gst_inclusive": 84.24,
        }
    )


def test_bash_n_launcher():
    subprocess.run(["bash", "-n", str(LAUNCHER)], check=True)
    subprocess.run(["bash", "-n", str(ROOT / "scripts" / "p1_pilot_remote_run.sh")], check=True)


def test_jl_cli_help_compatibility():
    """Installed jl flags/help without cloud operations."""
    resume = subprocess.check_output(["jl", "resume", "--help"], text=True, errors="replace")
    assert "--gpu" in resume and "-g" in resume
    assert "--yes" in resume and "-y" in resume
    assert "--json" in resume
    assert "machine_id" in resume
    lst = subprocess.check_output(["jl", "list", "--help"], text=True, errors="replace")
    assert "--json" in lst
    status = subprocess.check_output(["jl", "status", "--help"], text=True, errors="replace")
    assert "--json" in status
    pause = subprocess.check_output(["jl", "pause", "--help"], text=True, errors="replace")
    assert "-y" in pause and "--json" in pause
    # Parsing logic matches CLI warning text (unicode arrow) + JSON machine_id.
    sample = 'WARNING: Instance ID changed: 609998 \u2192 611111\n{"machine_id": 611111, "status": "Running"}'
    got = subprocess.check_output(
        [
            "python3",
            "-c",
            "import json,re,sys\n"
            "raw=sys.argv[1]; new='609998'\n"
            "m=re.search(r'Instance ID changed:\\s*(\\d+)\\s*(?:->|\\u2192)\\s*(\\d+)', raw)\n"
            "print(m.group(2) if m else json.loads(raw.splitlines()[-1])['machine_id'])\n",
            sample,
        ],
        text=True,
    ).strip()
    assert got == "611111"


def test_changed_instance_id_persisted(jl_env):
    env, mock_dir, id_file, *_ = jl_env
    (mock_dir / "resume_new_id").write_text("611111\n")
    (mock_dir / "simulate_success").write_text("1\n")
    result = run_launcher(env, "start")
    assert result.returncode == 0, result.stderr + result.stdout
    assert id_file.read_text().strip() == "611111"


def test_billing_clock_before_resume(jl_env):
    env, mock_dir, _, _, state = jl_env
    (mock_dir / "simulate_success").write_text("1\n")
    result = run_launcher(env, "start")
    assert result.returncode == 0, result.stderr + result.stdout
    started = int((state / "session_started_unix.txt").read_text().strip())
    resume_at = int((mock_dir / "resume_called_at").read_text().strip())
    assert started <= resume_at
    deadline = json.loads((state / "global_deadline.json").read_text())
    assert abs(deadline["started_unix"] - started) < 0.5


def test_unattended_start_and_watch_success(jl_env):
    env, mock_dir, id_file, fetch, _ = jl_env
    (mock_dir / "simulate_success").write_text("1\n")
    # Pre-seed READY so watcher exits immediately after start tmux marks READY via simulate_success
    result = run_launcher(env, "start-and-watch", check=False)
    assert result.returncode == 0, result.stderr + result.stdout
    assert (fetch / "p1_pilot_results.tar.gz").exists()
    assert (mock_dir / "paused").exists()
    assert "pause" in (mock_dir / "calls" / "all.log").read_text()


def test_verification_failure_does_not_pause(jl_env):
    env, mock_dir, _, fetch, _ = jl_env
    (mock_dir / "simulate_success").write_text("1\n")
    run_launcher(env, "start")
    (mock_dir / "corrupt_archive").write_text("1\n")
    result = run_launcher(env, "fetch-results", check=False)
    assert result.returncode != 0
    assert not (mock_dir / "paused").exists(), "must not auto-pause after failed scientific verify"
    assert "ALERT" in (result.stderr + result.stdout)
    assert "no pause" in (result.stderr + result.stdout).lower() or "PRESERVED" in (
        result.stderr + result.stdout
    )


def test_interrupted_download_retries_no_pause(jl_env):
    env, mock_dir, _, fetch, _ = jl_env
    (mock_dir / "simulate_success").write_text("1\n")
    run_launcher(env, "start")
    (mock_dir / "fail_download").write_text("1\n")
    result = run_launcher(env, "fetch-results", check=False)
    assert result.returncode != 0
    assert not (mock_dir / "paused").exists()
    # Retries: multiple download attempts logged
    dl = (mock_dir / "calls" / "all.log").read_text().count("download")
    assert dl >= 2


def test_duplicate_launch_prevention(jl_env):
    env, mock_dir, *_ = jl_env
    (mock_dir / "simulate_success").write_text("1\n")
    assert run_launcher(env, "start").returncode == 0
    result = run_launcher(env, "start", check=False)
    assert result.returncode != 0


def test_watcher_ready_standalone(jl_env):
    env, mock_dir, *_ = jl_env
    (mock_dir / "simulate_success").write_text("1\n")
    run_launcher(env, "start")
    state = mock_dir / "remote" / "STATE"
    state.mkdir(parents=True, exist_ok=True)
    (state / "READY").write_text("ok\n")
    (state / "current_stage.txt").write_text("READY\n")
    (mock_dir / "remote" / "global_deadline.json").write_text(json_deadline(time.time()))
    result = subprocess.run(
        ["bash", str(LAUNCHER), "watch"],
        cwd=str(ROOT),
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0
    assert "READY" in result.stdout


def test_pause_only_after_verified_scientific(jl_env):
    env, mock_dir, *_ = jl_env
    (mock_dir / "simulate_success").write_text("1\n")
    run_launcher(env, "start")
    run_launcher(env, "fetch-results")
    assert (mock_dir / "paused").exists()
    pauses = list((mock_dir / "calls").glob("*_pause.txt"))
    assert pauses


def test_early_preflight_failure_fetches_report_and_pauses(jl_env):
    """SFT snapshot IncompleteSnapshotError before inference: download report + jl pause."""
    env, mock_dir, _, fetch, _ = jl_env
    (mock_dir / "fail_preflight").write_text("1\n")
    result = run_launcher(env, "start-and-watch", check=False)
    assert result.returncode != 0, result.stdout + result.stderr
    out = result.stderr + result.stdout
    assert "preflight failed before inference" in out.lower() or "early preflight" in out.lower()
    assert (mock_dir / "paused").exists(), "must auto-pause when preflight fails before inference"
    report = fetch / "preflight" / "preflight_report.json"
    assert report.is_file(), "compact preflight_report.json must be downloaded"
    payload = json.loads(report.read_text())
    assert payload["ok"] is False
    names = {c["name"] for c in payload["checks"] if not c.get("ok", True)}
    assert "snapshot:SFT" in names
    # Must not have started the pilot tmux session
    assert not (mock_dir / "tmux_running").exists()
    assert "tmux new-session" not in (mock_dir / "calls" / "all.log").read_text()


def test_preflight_cmd_pauses_on_failure(jl_env):
    env, mock_dir, _, fetch, _ = jl_env
    (mock_dir / "fail_preflight").write_text("1\n")
    result = run_launcher(env, "preflight", check=False)
    assert result.returncode != 0
    assert (mock_dir / "paused").exists()
    assert (fetch / "preflight" / "preflight_report.json").is_file()
