"""S1 GPU/CPU memory lifecycle: release before next load; exceptional cleanup."""

from __future__ import annotations

import gc
import json
import weakref
from dataclasses import asdict
from pathlib import Path

import pytest

from rc.exp.phase2.s1_manifest import build_counterfactual_manifest, write_manifest
from rc.exp.phase2.s1_runner import (
    S1Config,
    a30_sequential_olmo_compatibility,
    release_checkpoint_slot,
    run_production_extract,
)
from rc.exp.phase2.storage_estimate import pilot_home_free_requirement


def _tiny_manifest(tmp_path: Path, n_pairs: int = 1):
    import hashlib

    man = build_counterfactual_manifest(design="pilot")
    keep = sorted({m.pair_id for m in man.items})[:n_pairs]
    man.items = [m for m in man.items if m.pair_id in keep]
    man.n_pairs = len(keep)
    canon = json.dumps(
        [asdict(m) for m in sorted(man.items, key=lambda x: x.item_id)],
        sort_keys=True,
        separators=(",", ":"),
    )
    man.fingerprints["counterfactual_items_sha256"] = hashlib.sha256(canon.encode()).hexdigest()
    path = tmp_path / "manifest.json"
    write_manifest(man, path)
    return path, man


def test_a30_sequential_audit_compatible():
    audit = a30_sequential_olmo_compatibility()
    assert audit["dtype"] == "bfloat16"
    assert audit["attn_implementation"] == "eager"
    assert audit["compatible_sequential"] is True
    assert audit["requirement"] == "one_checkpoint_loaded_at_a_time"
    assert "selected_site_resid_detached_to_cpu" in audit["activation_retention"]


def test_pilot_home_free_floor_1gib():
    req = pilot_home_free_requirement()
    assert req["absolute_floor_bytes"] == 1 * 1024 * 1024 * 1024
    assert req["required_home_free_bytes"] >= req["absolute_floor_bytes"]
    assert req["cache_bytes_estimate"] > 0
    assert req["durable_root"] == "/home"
    assert req["temporary_root"] == "/tmp"


def test_previous_model_collectible_before_next_load(tmp_path: Path):
    from rc.exp.phase1.tiny import qwen3_tiny

    man_path, _ = _tiny_manifest(tmp_path, n_pairs=1)
    live_refs: list[weakref.ref] = []
    n_loads = 0

    def loader(model_name: str, *, device: str = "cpu"):
        nonlocal n_loads
        # Before creating the next model, prior Loaded must already be collectible.
        if live_refs:
            gc.collect()
            assert live_refs[-1]() is None, "previous checkpoint still reachable at next load_fn"
        obj = qwen3_tiny(n_layers=2, d_model=32, n_heads=4, n_kv=2, seed=n_loads)
        live_refs.append(weakref.ref(obj))
        n_loads += 1
        return obj

    cfg = S1Config(
        out_dir=tmp_path / "run",
        mode="production_plumbing",
        checkpoints=("SFT", "DPO"),
        layers=(0, 1),
        manifest_path=man_path,
        device="cpu",
        resume=False,
        refuse_nonempty_out=False,
    )
    out = run_production_extract(cfg, loader=loader)
    assert n_loads == 2
    assert out["n_ops"] >= 1
    assert len(out["runtime"]["mem_log"]) == 2
    for row in out["runtime"]["mem_log"]:
        assert "before_load" in row and "after_load" in row and "after_release" in row
    gc.collect()
    assert live_refs[-1]() is None


def test_exceptional_cleanup_releases_before_propagate(tmp_path: Path):
    from rc.exp.phase1.tiny import qwen3_tiny

    man_path, _ = _tiny_manifest(tmp_path, n_pairs=1)
    refs: list[weakref.ref] = []

    def loader(model_name: str, *, device: str = "cpu"):
        obj = qwen3_tiny(n_layers=2, d_model=32, n_heads=4, n_kv=2, seed=3)
        refs.append(weakref.ref(obj))
        return obj

    # Force failure after load by using a broken site key policy via monkeypatch of align.
    import rc.exp.phase2.s1_runner as s1r

    real_align = s1r.align_manifest_item

    def boom(*args, **kwargs):
        raise RuntimeError("forced_align_failure")

    s1r.align_manifest_item = boom  # type: ignore[assignment]
    try:
        cfg = S1Config(
            out_dir=tmp_path / "run_exc",
            mode="production_plumbing",
            checkpoints=("SFT",),
            layers=(0,),
            manifest_path=man_path,
            device="cpu",
            resume=False,
            refuse_nonempty_out=False,
        )
        with pytest.raises(RuntimeError, match="forced_align_failure"):
            run_production_extract(cfg, loader=loader)
    finally:
        s1r.align_manifest_item = real_align  # type: ignore[assignment]

    gc.collect()
    assert refs
    assert refs[-1]() is None, "model must be released in finally after exception"


def test_release_checkpoint_slot_clears_holder():
    holder = {"loaded": object(), "arrays": object()}
    release_checkpoint_slot(holder, "loaded", "arrays")
    assert holder == {}
