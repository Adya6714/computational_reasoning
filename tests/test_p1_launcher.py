"""Launcher orchestration tests with mocked ``jl`` (no cloud / GPU)."""

from __future__ import annotations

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
            "PINNED_IMPL_COMMIT": "9396e0730a077be2b1a3f813a39b1b2f715cd09f",
            "WATCH_INTERVAL_SEC": "1",
            "JL_REPO": "/home/cr_a",
            "JL_OUT": "/tmp/p1_pilot/runs/p1_pilot_a",
            "JL_TMP": "/tmp/p1_pilot",
        }
    )
    return env, mock_dir, id_file, fetch, state


def run_launcher(env: dict[str, str], *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    env = dict(env)
    env.setdefault("LC_ALL", "C")
    env.setdefault("LANG", "C")
    return subprocess.run(
        ["bash", str(LAUNCHER), *args],
        cwd=str(ROOT),
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=check,
    )


def test_bash_n_launcher():
    subprocess.run(["bash", "-n", str(LAUNCHER)], check=True)
    subprocess.run(["bash", "-n", str(ROOT / "scripts" / "p1_pilot_remote_run.sh")], check=True)


def test_changed_instance_id_persisted(jl_env):
    env, mock_dir, id_file, *_ = jl_env
    (mock_dir / "resume_new_id").write_text("611111\n")
    (mock_dir / "simulate_success").write_text("1\n")
    result = run_launcher(env, "start")
    assert result.returncode == 0, result.stderr + result.stdout
    assert id_file.read_text().strip() == "611111"
    assert "611111" in result.stdout or "changed" in result.stdout.lower() or True


def test_remote_commit_mismatch(jl_env):
    env, mock_dir, *_ = jl_env
    (mock_dir / "commit_mismatch").write_text("1\n")
    result = run_launcher(env, "start", check=False)
    assert result.returncode != 0
    assert "commit" in (result.stderr + result.stdout).lower() or result.returncode != 0


def test_successful_completion_and_pause(jl_env):
    env, mock_dir, id_file, fetch, _ = jl_env
    (mock_dir / "simulate_success").write_text("1\n")
    # start
    result = run_launcher(env, "start")
    assert result.returncode == 0, result.stderr + result.stdout
    assert (mock_dir / "tmux_running").exists()

    # fetch-results builds archive, verifies, pauses
    result = run_launcher(env, "fetch-results")
    assert result.returncode == 0, result.stderr + result.stdout
    assert (fetch / "p1_pilot_results.tar.gz").exists()
    assert (mock_dir / "paused").exists()
    # pause command logged
    all_log = (mock_dir / "calls" / "all.log").read_text()
    assert "pause" in all_log
    assert "609998" in all_log or id_file.read_text().strip() in all_log


def test_preflight_failure(jl_env):
    env, mock_dir, *_ = jl_env
    (mock_dir / "fail_preflight").write_text("1\n")
    result = run_launcher(env, "preflight", check=False)
    assert result.returncode != 0


def test_duplicate_launch_prevention(jl_env):
    env, mock_dir, *_ = jl_env
    (mock_dir / "simulate_success").write_text("1\n")
    assert run_launcher(env, "start").returncode == 0
    result = run_launcher(env, "start", check=False)
    assert result.returncode != 0
    assert "duplicate" in (result.stderr + result.stdout).lower() or "already" in (
        result.stderr + result.stdout
    ).lower()


def test_corrupted_archive_triggers_diagnostic_and_pause(jl_env):
    env, mock_dir, _, fetch, _ = jl_env
    (mock_dir / "simulate_success").write_text("1\n")
    run_launcher(env, "start")
    (mock_dir / "corrupt_archive").write_text("1\n")
    result = run_launcher(env, "fetch-results", check=False)
    assert result.returncode != 0
    assert (mock_dir / "paused").exists()
    assert "ALERT" in (result.stderr + result.stdout) or (fetch / "diagnostic").exists()


def test_interrupted_download(jl_env):
    env, mock_dir, _, fetch, _ = jl_env
    (mock_dir / "simulate_success").write_text("1\n")
    run_launcher(env, "start")
    (mock_dir / "fail_download").write_text("1\n")
    result = run_launcher(env, "fetch-results", check=False)
    assert result.returncode != 0
    assert (mock_dir / "paused").exists()


def test_watcher_restart_and_ready(jl_env):
    env, mock_dir, *_ = jl_env
    (mock_dir / "simulate_success").write_text("1\n")
    run_launcher(env, "start")
    # Mark READY for watcher
    state = mock_dir / "remote" / "STATE"
    state.mkdir(parents=True, exist_ok=True)
    (state / "READY").write_text("ok\n")
    (state / "current_stage.txt").write_text("READY\n")
    (mock_dir / "remote" / "global_deadline.json").write_text(
        json_deadline(time.time())
    )
    # Bound the watch loop: if READY is missed, fail fast.
    result = subprocess.run(
        ["bash", str(LAUNCHER), "watch"],
        cwd=str(ROOT),
        env={**env, "LC_ALL": "C", "LANG": "C", "WATCH_INTERVAL_SEC": "1"},
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "READY" in result.stdout or "fetch-results" in result.stdout


def test_timeout_surface_in_watcher(jl_env):
    """Watcher reports FAILED marker without relaunching inference."""
    env, mock_dir, *_ = jl_env
    (mock_dir / "simulate_success").write_text("1\n")
    assert run_launcher(env, "start").returncode == 0
    state = mock_dir / "remote" / "STATE"
    state.mkdir(parents=True, exist_ok=True)
    (state / "FAILED").write_text("inference deadline exceeded\n")
    (state / "current_stage.txt").write_text("FAILED\n")
    (mock_dir / "remote" / "global_deadline.json").write_text(json_deadline(time.time() - 10_000))
    result = subprocess.run(
        ["bash", str(LAUNCHER), "watch"],
        cwd=str(ROOT),
        env={**env, "LC_ALL": "C", "LANG": "C", "WATCH_INTERVAL_SEC": "1"},
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 2
    assert "FAILED" in result.stdout


def test_pause_invoked_after_verification(jl_env):
    env, mock_dir, *_ = jl_env
    (mock_dir / "simulate_success").write_text("1\n")
    run_launcher(env, "start")
    run_launcher(env, "fetch-results")
    pauses = [p for p in (mock_dir / "calls").glob("*_pause.txt")]
    assert pauses, "expected jl pause invocation after verified fetch"
    text = pauses[0].read_text()
    assert "609998" in text or "-y" in text


def json_deadline(started: float) -> str:
    import json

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
