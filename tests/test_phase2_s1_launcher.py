"""Phase 2 S1 Jarvis launcher operational tests with mock jl (no GPU/cloud)."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from rc.exp.phase2.act_cache import ActivationCache, CacheKey
from rc.exp.phase2.checkpoints import CHECKPOINT_PINS
from rc.exp.phase2.s1_manifest import build_counterfactual_manifest, write_manifest
from rc.exp.phase2.s1_verify import check_deadline, verify_activation_cache

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "launch_phase2_s1_jarvis.sh"
REMOTE = ROOT / "scripts" / "remote_run_phase2_s1.sh"
MOCK_JL = ROOT / "tests" / "fixtures" / "mock_jl_phase2_s1.sh"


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
    id_file.write_text("611230\n")
    # Pre-build a tiny local manifest so start does not need uv network
    man = build_counterfactual_manifest(design="pilot")
    keep = sorted({m.pair_id for m in man.items})[:2]
    man.items = [m for m in man.items if m.pair_id in keep]
    man.n_pairs = len(keep)
    import hashlib
    from dataclasses import asdict

    canon = json.dumps(
        [asdict(m) for m in sorted(man.items, key=lambda x: x.item_id)],
        sort_keys=True,
        separators=(",", ":"),
    )
    man.fingerprints["counterfactual_items_sha256"] = hashlib.sha256(canon.encode()).hexdigest()
    man_path = state / "manifest.json"
    write_manifest(man, man_path)
    env = os.environ.copy()
    env.update(
        {
            "JL_BIN": str(jl_bin),
            "MOCK_JL_DIR": str(mock_dir),
            "INSTANCE_ID": "611230",
            "INSTANCE_ID_FILE": str(id_file),
            "EXPECTED_INSTANCE_ID": "611230",
            "LOCAL_FETCH_DIR": str(fetch),
            "STATE_LOCAL": str(state),
            "SESSION_STARTED_FILE": str(state / "session_started_unix.txt"),
            "PINNED_IMPL_COMMIT": "a" * 40,
            "ALLOW_PHASE2_GPU_START": "1",
            "FORCE_NEW_SESSION": "1",
            "BUDGET_RUPEES": "40",
            "RUPEES_PER_HOUR": "99.40",
            "GPU_SKU": "A100",
            "WATCH_INTERVAL_SEC": "1",
            "DOWNLOAD_RETRIES": "2",
            "JL_REPO": "/home/cr_a",
            "JL_OUT": "/home/cr_a/phase2_s1/runs/test_pilot",
            "JL_TMP": "/tmp/phase2_s1/test_pilot",
            "RUN_ID": "test_pilot",
            "MANIFEST_LOCAL": str(man_path),
            "EXPECTED_STORAGE_GB": "350",
            "EXPECTED_INSTANCE_NAME": "cr-olmo",
            "EXPECTED_REGION": "IN",
            "MOCK_INSTANCE_NAME": "cr-olmo",
            "MOCK_REGION": "IN",
            "MOCK_STORAGE_GB": "350",
            "MOCK_GPU_SKU": "A100",
            "LC_ALL": "C",
            "LANG": "C",
        }
    )
    return env, mock_dir, fetch, id_file, state


def run_launcher(env, *args, check=True, timeout=60):
    return subprocess.run(
        ["bash", str(LAUNCHER), *args],
        cwd=str(ROOT),
        env=dict(env),
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=check,
        timeout=timeout,
    )


def test_bash_n_scripts():
    subprocess.run(["bash", "-n", str(LAUNCHER)], check=True)
    subprocess.run(["bash", "-n", str(REMOTE)], check=True)
    subprocess.run(["bash", "-n", str(MOCK_JL)], check=True)


def test_no_launch_without_gpu_gate(jl_env):
    env, *_ = jl_env
    env["ALLOW_PHASE2_GPU_START"] = "0"
    r = run_launcher(env, "start", check=False)
    assert r.returncode != 0
    assert "ALLOW_PHASE2_GPU_START" in (r.stderr + r.stdout)


def test_changed_instance_id_and_requested_gpu_sku(jl_env):
    env, mock_dir, _, id_file, _ = jl_env
    (mock_dir / "resume_new_id").write_text("611999\n")
    (mock_dir / "simulate_success").write_text("1\n")
    r = run_launcher(env, "start", check=False)
    assert r.returncode == 0, r.stderr + r.stdout
    assert id_file.read_text().strip() == "611999"
    gpu_log = (mock_dir / "calls" / "resume_gpu.log").read_text()
    assert "A100" in gpu_log
    # resume argv must include -g
    all_log = (mock_dir / "calls" / "all.log").read_text()
    assert "resume 611230 -g A100" in all_log or "resume 611230 -g" in all_log
    out = r.stderr + r.stdout
    assert "611999" in out
    assert "GPU_SKU=A100" in out or "gpu=A100" in out.lower() or "A100" in out


def test_failed_resume_does_not_poll_paused(jl_env):
    env, mock_dir, *_ = jl_env
    (mock_dir / "fail_resume").write_text("1\n")
    (mock_dir / "paused").write_text("1\n")  # remains paused
    r = run_launcher(env, "start", check=False)
    assert r.returncode != 0
    assert "resume failed" in (r.stderr + r.stdout).lower()
    # Must not have started tmux
    assert not (mock_dir / "tmux_running").exists()


def test_successful_verified_download_then_jl_pause(jl_env):
    env, mock_dir, fetch, *_ = jl_env
    (mock_dir / "simulate_success").write_text("1\n")
    r = run_launcher(env, "start-and-watch", check=False, timeout=90)
    assert r.returncode == 0, r.stderr + r.stdout
    assert (fetch / "phase2_s1_results.tar.gz").is_file()
    assert (mock_dir / "paused").exists()
    assert "pause" in (mock_dir / "calls" / "all.log").read_text()


def test_failed_archive_download_no_pause(jl_env):
    env, mock_dir, fetch, *_ = jl_env
    (mock_dir / "simulate_success").write_text("1\n")
    run_launcher(env, "start", check=False)
    (mock_dir / "fail_download").write_text("1\n")
    r = run_launcher(env, "fetch-results", check=False)
    assert r.returncode != 0
    assert not (mock_dir / "paused").exists()


def test_planning_rate_default_9940():
    text = LAUNCHER.read_text(encoding="utf-8")
    assert 'RUPEES_PER_HOUR="${RUPEES_PER_HOUR:-99.40}"' in text
    assert 'resume "$INSTANCE_ID" -g "$GPU_SKU"' in text
    # Bash pitfall: never assign $? on the same statement as `local`.
    import re

    assert not re.search(r"local +\w+=\$\?", text)
    # And never `local x` immediately before `x=$?`
    lines = text.splitlines()
    for i, line in enumerate(lines[:-1]):
        if re.match(r"\s*local \w+\s*$", line) and re.match(r"\s*\w+=\$\?\s*$", lines[i + 1]):
            raise AssertionError(f"local before $? capture at lines {i + 1}-{i + 2}")


def test_failed_preflight_zero_science_pauses(jl_env):
    env, mock_dir, *_ = jl_env
    (mock_dir / "simulate_fail_preflight").write_text("1\n")
    r = run_launcher(env, "start-and-watch", check=False, timeout=90)
    assert r.returncode != 0, r.stderr + r.stdout
    out = (r.stderr + r.stdout).lower()
    assert "failed" in out
    assert (mock_dir / "paused").exists(), "zero-science preflight failure must jl pause"
    assert "paused" in out or "gpu paused" in out


def test_failed_with_partial_science_preserves_no_pause(jl_env):
    env, mock_dir, *_ = jl_env
    (mock_dir / "simulate_fail_partial").write_text("1\n")
    r = run_launcher(env, "start-and-watch", check=False, timeout=90)
    assert r.returncode != 0
    assert not (mock_dir / "paused").exists(), "partial scientific outputs must not auto-pause"
    assert "preserved" in (r.stderr + r.stdout).lower() or "no automatic pause" in (r.stderr + r.stdout).lower()


def test_deadline_expiration_mid_run(tmp_path: Path):
    deadline = tmp_path / "global_deadline.json"
    deadline.write_text(
        json.dumps(
            {
                "started_unix": time.time() - 100,
                "inference_deadline_unix": time.time() - 1,
                "session_deadline_unix": time.time() + 10,
                "budget_rupees": 40,
                "rupees_per_hour_gst_inclusive": 99.40,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="deadline exhausted"):
        check_deadline(deadline, where="item_loop:SFT:0")


def test_missing_fourth_checkpoint_preflight():
    from rc.exp.phase2.s1_preflight import preflight_checkpoints

    with pytest.raises(RuntimeError, match="missing checkpoint pins"):
        preflight_checkpoints(["SFT", "DPO", "RLVR", "NOT_A_PIN"])


def test_corrupt_and_missing_activation(tmp_path: Path):
    man = build_counterfactual_manifest(design="pilot")
    keep = sorted({m.pair_id for m in man.items})[:1]
    man.items = [m for m in man.items if m.pair_id in keep]
    man.n_pairs = 1
    import hashlib
    from dataclasses import asdict

    canon = json.dumps(
        [asdict(m) for m in sorted(man.items, key=lambda x: x.item_id)],
        sort_keys=True,
        separators=(",", ":"),
    )
    man.fingerprints["counterfactual_items_sha256"] = hashlib.sha256(canon.encode()).hexdigest()
    man_path = tmp_path / "manifest.json"
    write_manifest(man, man_path)
    run_dir = tmp_path / "run"
    cache = ActivationCache(run_dir / "cache")
    cache.write_meta({"fingerprints": man.fingerprints})
    # Only write one of two items for SFT — missing activations
    it = man.items[0]
    key = CacheKey(
        item_id=it.item_id,
        checkpoint="SFT",
        revision=CHECKPOINT_PINS["SFT"]["revision"],
        site_keys=tuple(sorted(("assign_orig", "guard", "assign_compete", "use"))),
        layers=(0,),
        prompt_sha256="abc",
    )
    resid = np.zeros((1, 4, 8), dtype=np.float16)
    cache.store(
        key,
        {
            "resid": resid,
            "layers": np.array([0]),
            "position_keys": np.array(["assign_orig", "guard", "assign_compete", "use"]),
            "positions": np.array([0, 1, 2, 3]),
            "ids": np.array([1]),
        },
        positions={"assign_orig": 0, "guard": 1, "assign_compete": 2, "use": 3},
        d_model=8,
        extra={"family_id": it.family_id, "pair_id": it.pair_id},
    )
    with pytest.raises(RuntimeError, match="incomplete|missing"):
        verify_activation_cache(
            run_dir,
            manifest_path=man_path,
            checkpoints=("SFT",),
            layers=(0,),
            expected_entries=2,  # two live/dead items
        )

    # Corrupt checksum on a single-item manifest
    man1 = build_counterfactual_manifest(design="pilot")
    man1.items = man1.items[:1]
    man1.n_pairs = 1
    canon1 = json.dumps(
        [asdict(m) for m in sorted(man1.items, key=lambda x: x.item_id)],
        sort_keys=True,
        separators=(",", ":"),
    )
    man1.fingerprints["counterfactual_items_sha256"] = hashlib.sha256(canon1.encode()).hexdigest()
    man1_path = tmp_path / "manifest1.json"
    write_manifest(man1, man1_path)
    run1 = tmp_path / "run1"
    cache1 = ActivationCache(run1 / "cache")
    cache1.write_meta({"fingerprints": man1.fingerprints})
    it1 = man1.items[0]
    key1 = CacheKey(
        item_id=it1.item_id,
        checkpoint="SFT",
        revision=CHECKPOINT_PINS["SFT"]["revision"],
        site_keys=tuple(sorted(("assign_orig", "guard", "assign_compete", "use"))),
        layers=(0,),
        prompt_sha256="abc",
    )
    cache1.store(
        key1,
        {
            "resid": np.zeros((1, 4, 8), dtype=np.float16),
            "layers": np.array([0]),
            "position_keys": np.array(["assign_orig", "guard", "assign_compete", "use"]),
            "positions": np.array([0, 1, 2, 3]),
            "ids": np.array([1]),
        },
        positions={"assign_orig": 0, "guard": 1, "assign_compete": 2, "use": 3},
        d_model=8,
        extra={"family_id": it1.family_id, "pair_id": it1.pair_id},
    )
    entry = next(iter(cache1._known.values()))
    (cache1.root / entry.path).write_bytes(b"corrupt-bytes-not-zstd")
    with pytest.raises(RuntimeError, match="corrupt|incomplete|checksum|defects"):
        verify_activation_cache(
            run1,
            manifest_path=man1_path,
            checkpoints=("SFT",),
            layers=(0,),
            expected_entries=1,
        )


def test_wrong_manifest_fingerprint(tmp_path: Path):
    man = build_counterfactual_manifest(design="pilot")
    man_path = tmp_path / "manifest.json"
    write_manifest(man, man_path)
    run_dir = tmp_path / "run"
    cache = ActivationCache(run_dir / "cache")
    cache.write_meta({"fingerprints": {"counterfactual_items_sha256": "deadbeef"}})
    with pytest.raises(RuntimeError, match="fingerprint"):
        verify_activation_cache(
            run_dir,
            manifest_path=man_path,
            checkpoints=("SFT",),
            expected_entries=0,
        )
