"""S1 production path: mandatory manifest, no fallbacks, plumbing, launcher gates."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from rc.exp.phase2.act_cache import ActivationCache, CacheKey
from rc.exp.phase2.checkpoints import CHECKPOINT_PINS
from rc.exp.phase2.s1_manifest import (
    build_counterfactual_manifest,
    build_val_c_stub_manifest,
    load_manifest,
    write_manifest,
)
from rc.exp.phase2.s1_runner import S1Config, fit_probes_from_cache, run_production_extract
from rc.exp.phase2.s3_contrasts import compare_s1_caches, load_aligned_cache_matrices


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "launch_phase2_s1_jarvis.sh"


def test_pilot_manifest_pair_counts(tmp_path: Path):
    man = build_counterfactual_manifest(design="pilot")
    assert 8 <= man.n_pairs <= 16
    assert len(man.items) == man.n_pairs * 2  # LIVE+DEAD
    roles = {m.pair_role for m in man.items}
    assert roles == {"live", "dead"}
    path = tmp_path / "m.json"
    write_manifest(man, path)
    loaded = load_manifest(path)
    assert loaded.fingerprints["counterfactual_items_sha256"]
    assert loaded.n_pairs == man.n_pairs


def test_production_refuses_missing_manifest(tmp_path: Path):
    cfg = S1Config(out_dir=tmp_path / "out", mode="production", manifest_path=None)
    with pytest.raises(RuntimeError, match="mandatory real input manifest"):
        run_production_extract(cfg)


def test_production_refuses_val_c(tmp_path: Path):
    man = build_val_c_stub_manifest()
    path = tmp_path / "valc.json"
    write_manifest(man, path)
    # empty val_c written; load with allow for stub file existence then extract refuses
    raw = json.loads(path.read_text())
    assert raw["items"] == []
    cfg = S1Config(out_dir=tmp_path / "out", mode="production", manifest_path=path)
    with pytest.raises(RuntimeError, match="empty|Val-C|fingerprint|validate"):
        run_production_extract(cfg)


def test_production_plumbing_e2e(tmp_path: Path):
    from rc.exp.phase1.tiny import qwen3_tiny

    man = build_counterfactual_manifest(design="pilot")
    keep = sorted({m.pair_id for m in man.items})[:4]
    man.items = [m for m in man.items if m.pair_id in keep]
    man.n_pairs = len(keep)
    from dataclasses import asdict
    import hashlib

    canon = json.dumps(
        [asdict(m) for m in sorted(man.items, key=lambda x: x.item_id)],
        sort_keys=True,
        separators=(",", ":"),
    )
    man.fingerprints["counterfactual_items_sha256"] = hashlib.sha256(canon.encode()).hexdigest()
    man_path = tmp_path / "manifest.json"
    write_manifest(man, man_path)

    tiny = qwen3_tiny(n_layers=2, d_model=32, n_heads=4, n_kv=2, seed=1)

    def loader(model_name: str, *, device: str = "cpu"):
        return tiny

    cfg = S1Config(
        out_dir=tmp_path / "run",
        mode="production_plumbing",
        checkpoints=("SFT", "DPO"),
        layers=(0, 1),
        manifest_path=man_path,
        device="cpu",
        resume=True,
    )
    out = run_production_extract(cfg, loader=loader)
    assert out["n_wrote"] >= 1
    assert (tmp_path / "run" / "plan.json").is_file()
    assert (tmp_path / "run" / "summary.json").is_file()
    assert (tmp_path / "run" / "runtime_report.json").is_file()
    assert (tmp_path / "run" / "cache" / "phase2_cache_meta.json").is_file()
    # Resume skips
    out2 = run_production_extract(cfg, loader=loader)
    assert out2["n_skipped"] >= out2["n_ops"] - out2.get("n_wrote", 0)

    probes = fit_probes_from_cache(
        cache_dir=tmp_path / "run" / "cache",
        manifest_path=man_path,
        out_dir=tmp_path / "probes",
        checkpoint="SFT",
        layer=0,
        site="use",
    )
    assert probes["n"] >= 4

    # S3 real cache compare on plumbing cache
    cmp = compare_s1_caches(
        tmp_path / "run" / "cache",
        checkpoint_a="SFT",
        checkpoint_b="DPO",
        layer=0,
        site="use",
        out_dir=tmp_path / "s3",
    )
    assert cmp["n_shared_items"] >= 1
    assert cmp["revision_a"] == CHECKPOINT_PINS["SFT"]["revision"]


def test_s3_refuses_missing_family_metadata(tmp_path: Path):
    cache = ActivationCache(tmp_path / "cache")
    key = CacheKey(
        item_id="x1",
        checkpoint="SFT",
        revision=CHECKPOINT_PINS["SFT"]["revision"],
        site_keys=("use",),
        layers=(0,),
        prompt_sha256="abc",
    )
    resid = np.zeros((1, 1, 8), dtype=np.float16)
    cache.store(
        key,
        {"resid": resid, "layers": np.array([0]), "position_keys": np.array(["use"]), "positions": np.array([0]), "ids": np.array([1])},
        positions={"use": 0},
        d_model=8,
        extra={},  # missing family_id
    )
    with pytest.raises(RuntimeError, match="family"):
        load_aligned_cache_matrices(
            tmp_path / "cache",
            checkpoint_a="SFT",
            checkpoint_b="final",
            layer=0,
            site="use",
        )


def test_launcher_start_refuses_without_gate():
    env = {**os.environ, "ALLOW_PHASE2_GPU_START": "0", "PINNED_IMPL_COMMIT": ""}
    r = subprocess.run(
        ["bash", str(LAUNCHER), "start"],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(ROOT),
    )
    assert r.returncode != 0
    assert "ALLOW_PHASE2_GPU_START" in (r.stderr + r.stdout) or "GPU start refused" in (r.stderr + r.stdout)


def test_launcher_start_refuses_without_pin():
    env = {**os.environ, "ALLOW_PHASE2_GPU_START": "1", "PINNED_IMPL_COMMIT": ""}
    r = subprocess.run(
        ["bash", str(LAUNCHER), "start"],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(ROOT),
    )
    assert r.returncode != 0
    assert "PINNED_IMPL_COMMIT" in (r.stderr + r.stdout)


def test_launcher_changed_instance_detection(tmp_path: Path):
    state = tmp_path / "jl"
    state.mkdir()
    (state / "instance_id.txt").write_text("999999\n", encoding="utf-8")
    env = {
        **os.environ,
        "ALLOW_PHASE2_GPU_START": "1",
        "PINNED_IMPL_COMMIT": "a" * 40,
        "INSTANCE_ID_FILE": str(state / "instance_id.txt"),
        "EXPECTED_INSTANCE_ID": "611230",
        "INSTANCE_ID": "999999",
    }
    r = subprocess.run(
        ["bash", str(LAUNCHER), "preflight-check"],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(ROOT),
    )
    assert r.returncode != 0
    assert "instance" in (r.stderr + r.stdout).lower()


def test_launcher_preflight_ok_matching_id(tmp_path: Path):
    state = tmp_path / "jl"
    state.mkdir()
    (state / "instance_id.txt").write_text("611230\n", encoding="utf-8")
    env = {
        **os.environ,
        "PINNED_IMPL_COMMIT": "a" * 40,
        "INSTANCE_ID_FILE": str(state / "instance_id.txt"),
        "EXPECTED_INSTANCE_ID": "611230",
        "INSTANCE_ID": "611230",
        "STATE_LOCAL": str(state),
    }
    r = subprocess.run(
        ["bash", str(LAUNCHER), "preflight-check"],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(ROOT),
    )
    assert r.returncode == 0, r.stderr + r.stdout
    assert "OK" in r.stdout
