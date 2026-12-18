"""Production JarvisLabs launcher tests with mocked jl (no cloud)."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "launch_p1_production_jarvis.sh"
PILOT_LAUNCHER = ROOT / "scripts" / "launch_p1_pilot_jarvis.sh"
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
            "PINNED_IMPL_COMMIT": "fba690b5111e45f0d21ceae9ca4fb8f348ab3e4b",
            "BUDGET_RUPEES": "150",
            "WATCH_INTERVAL_SEC": "1",
            "DOWNLOAD_RETRIES": "2",
            "JL_REPO": "/home/cr_a",
            "JL_OUT": "/tmp/p1_prod/runs/p1_panel_a",
            "JL_TMP": "/tmp/p1_prod",
            "LC_ALL": "C",
            "LANG": "C",
        }
    )
    return env, mock_dir, fetch


def run_launcher(env, *args, check=True):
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


def test_bash_n_production_scripts():
    subprocess.run(["bash", "-n", str(LAUNCHER)], check=True)
    subprocess.run(["bash", "-n", str(ROOT / "scripts" / "p1_production_remote_run.sh")], check=True)


def test_production_start_and_watch_success(jl_env):
    env, mock_dir, fetch = jl_env
    (mock_dir / "simulate_success").write_text("1\n")
    result = run_launcher(env, "start-and-watch", check=False)
    assert result.returncode == 0, result.stderr + result.stdout
    assert (fetch / "p1_panel_a_results.tar.gz").exists()
    assert (mock_dir / "paused").exists()
    sha_line = (fetch / "p1_panel_a_results.tar.gz.sha256").read_text().strip()
    assert "$NAME" not in sha_line
    assert "p1_panel_a_results.tar.gz" in sha_line


def test_production_budget_default_150():
    text = LAUNCHER.read_text()
    assert 'BUDGET_RUPEES="${BUDGET_RUPEES:-150}"' in text


def test_sha256_sidecar_uses_archive_filename_not_literal_dollar_name(tmp_path: Path):
    """Regression: remote .sha256 must contain the archive basename, not '$NAME'."""
    block = PILOT_LAUNCHER.read_text().split("build_remote_archive()")[1].split("verify_local_archive()")[0]
    assert "shasum -a 256" in block
    assert "| awk" not in block
    # Launcher embeds: shasum -a 256 "\$NAME" > "\$NAME.sha256"
    assert 'shasum -a 256 "\\$NAME"' in block
    import hashlib

    name = "p1_panel_a_results.tar.gz"
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "production_summary.json").write_text("{}")
    archive = tmp_path / name
    subprocess.run(["tar", "-czf", str(archive), "-C", str(stage), "."], check=True)
    # Equivalent to the fixed remote one-liner: shasum -a 256 "$NAME" > "$NAME.sha256"
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    (tmp_path / f"{name}.sha256").write_text(f"{digest}  {name}\n")
    line = (tmp_path / f"{name}.sha256").read_text().strip()
    got_digest, fname = line.split()
    assert fname == name
    assert "$NAME" not in line
    assert got_digest == digest
