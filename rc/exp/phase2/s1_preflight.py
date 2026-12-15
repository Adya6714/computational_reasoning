"""Offline all-checkpoint preflight for S1 production (no downloads)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rc.exp.phase2.checkpoints import CHECKPOINT_PINS, OLMO_N_LAYERS, assert_pins_match_backend
from rc.exp.phase2.s1_manifest import load_manifest
from rc.exp.phase2.s1_runner import PRIMARY_SITE_KEYS, align_manifest_item, assert_no_answer_leakage


def _verify_snapshot_files(snap: Path, *, revision: str) -> dict[str, Any]:
    from rc.exp.phase1.snapshot_resolve import verify_inference_root, verify_tokenizer_ready

    verify_inference_root(snap)
    # Optional: confirm refs contain revision when present
    detail = {
        "path": str(snap),
        "revision_expected": revision,
        "safetensors": sorted(p.name for p in snap.glob("*.safetensors"))[:8],
        "has_index": (snap / "model.safetensors.index.json").is_file(),
        "has_config": (snap / "config.json").is_file(),
        "has_tokenizer_json": (snap / "tokenizer.json").is_file(),
    }
    if not detail["safetensors"] and not detail["has_index"]:
        raise RuntimeError(f"missing safetensors shards/index in {snap}")
    if detail["has_index"]:
        meta = json.loads((snap / "model.safetensors.index.json").read_text(encoding="utf-8"))
        shards = sorted(set((meta.get("weight_map") or {}).values()))
        missing = [s for s in shards if not (snap / s).is_file()]
        if missing:
            raise RuntimeError(f"missing safetensors shards: {missing[:5]}")
        detail["n_shards"] = len(shards)
    verify_tokenizer_ready(snap, hf_id="", revision=revision, allow_download=False)
    return detail


def preflight_one_checkpoint(
    name: str,
    *,
    sample_item=None,
) -> dict[str, Any]:
    """Validate one pinned checkpoint offline: revision, shards, tok, config, prompt/sites."""
    from transformers import AutoConfig, AutoTokenizer

    from rc.exp.phase1.p1_backend import resolve_chat_template
    from rc.exp.phase1.snapshot_resolve import resolve_model_yaml_snapshot
    from rc.run import prompts

    if name not in CHECKPOINT_PINS:
        raise RuntimeError(f"unknown checkpoint {name!r}")
    spec = CHECKPOINT_PINS[name]
    snap = resolve_model_yaml_snapshot(spec["model"], allow_download=False)
    files = _verify_snapshot_files(Path(snap), revision=spec["revision"])
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    cfg = AutoConfig.from_pretrained(str(snap), local_files_only=True)
    n_layers = int(getattr(cfg, "num_hidden_layers", 0) or 0)
    d_model = int(getattr(cfg, "hidden_size", 0) or 0)
    if n_layers < OLMO_N_LAYERS:
        raise RuntimeError(f"{name}: expected >= {OLMO_N_LAYERS} layers, got {n_layers}")
    if d_model <= 0:
        raise RuntimeError(f"{name}: invalid hidden_size {d_model}")

    # Chat template / prompt rendering
    pt = spec.get("prompt_template")
    chat = resolve_chat_template(pt if pt not in ("",) else None)
    program = "x = 1\nprint(x+3)\n"
    if sample_item is not None:
        program = sample_item.program
    text = prompts.render(tok, program, prompt_id="P1", chat_template=chat)
    ids = prompts.encode(tok, text)
    if not ids:
        raise RuntimeError(f"{name}: empty prompt ids")

    # Site alignment on CF-shaped sample when provided
    site_ok = None
    if sample_item is not None:
        aligned = align_manifest_item(tok, sample_item)
        assert_no_answer_leakage(aligned.positions, PRIMARY_SITE_KEYS)
        missing = [k for k in PRIMARY_SITE_KEYS if k not in aligned.positions]
        if missing:
            raise RuntimeError(f"{name}: site alignment missing {missing}")
        site_ok = {k: int(aligned.positions[k]) for k in PRIMARY_SITE_KEYS}

    return {
        "checkpoint": name,
        "model": spec["model"],
        "revision": spec["revision"],
        "prompt_template": pt,
        "n_layers": n_layers,
        "d_model": d_model,
        "n_prompt_ids": len(ids),
        "sites": site_ok,
        "files": files,
        "ok": True,
    }


def preflight_checkpoints(
    checkpoints: Sequence[str],
    *,
    manifest_path: Path | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Validate every requested checkpoint before inference. Offline only."""
    pins = assert_pins_match_backend()
    wanted = [c.strip() for c in checkpoints if c.strip()]
    if not wanted:
        raise RuntimeError("no checkpoints requested for preflight")
    missing_pin = [c for c in wanted if c not in CHECKPOINT_PINS]
    if missing_pin:
        raise RuntimeError(f"missing checkpoint pins: {missing_pin}")

    sample = None
    if manifest_path is not None:
        man = load_manifest(manifest_path)
        sample = man.items[0] if man.items else None

    checks = []
    for name in wanted:
        checks.append(preflight_one_checkpoint(name, sample_item=sample))

    payload = {
        "ok": all(c.get("ok") for c in checks),
        "pins": pins,
        "checkpoints": wanted,
        "checks": checks,
        "offline_only": True,
        "allow_download": False,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    if not payload["ok"]:
        raise RuntimeError("checkpoint preflight failed")
    return payload
