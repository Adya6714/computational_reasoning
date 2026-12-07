"""SWARM-GENERATED | role=pipeline | item=2.4/2.5 | date=2026-12-04

Run helper: config hash, run ID (YYYYMMDD-HHMM-<name>-<hash8>), env.json, MANIFEST.json (sha256 of every
output file), exclusive creation (never overwrite), committed copy of small outputs under reports/<run_id>/.

v1.1: every CLI command calls ``write_manifest(out_dir, config)`` before doing any work. It writes
``out_dir/manifest.json`` exclusively (never overwrites) with the code, config, preregistration and
environment provenance of the run. ``finish_manifest`` stamps the end time and compute cost.
A dirty working tree is refused when the config says ``device: gpu``.
"""
from __future__ import annotations

import importlib.metadata as md
import json
import platform
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rc.common.config import config_hash
from rc.common.hashing import sha256_file

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_NAME = "manifest.json"
LIBRARIES = (
    "torch", "transformers", "accelerate", "peft", "safetensors", "tokenizers", "huggingface_hub",
    "numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "pydantic", "vllm",
)
GPU_DEVICES = ("gpu", "cuda")


class DirtyTreeError(RuntimeError):
    """Raised when a GPU run is requested from a working tree with uncommitted changes."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_commit(root: Path = ROOT) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def git_dirty(root: Path = ROOT) -> bool:
    """True if tracked or untracked (non-ignored) files differ from HEAD."""
    try:
        out = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True)
    except Exception:
        return True
    return bool(out.strip())


def library_versions() -> dict[str, str]:
    out = {}
    for name in LIBRARIES:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            pass
    return out


def _sha_or_none(path: Path) -> str | None:
    return sha256_file(path) if path.is_file() else None


def _wants_gpu(config: dict) -> bool:
    return str(config.get("device", "cpu")).lower() in GPU_DEVICES


def detect_device(config: dict) -> str:
    """Return "cpu", or the CUDA device name when the config asks for a GPU."""
    if not _wants_gpu(config):
        return "cpu"
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("config says device=gpu but no CUDA device is available")
    return str(torch.cuda.get_device_name(0))


def _seeds(config: dict) -> list[int]:
    if "seeds" in config:
        return [int(s) for s in config["seeds"]]
    if "seed" in config:
        return [int(config["seed"])]
    return []


def _revisions(config: dict) -> dict[str, str]:
    out = {}
    nested = config.get("model")
    model: dict = nested if isinstance(nested, dict) else config
    for key in ("hf_id", "revision", "tokenizer_revision"):
        if key in model:
            out[key] = str(model[key])
    return out


def write_manifest(out_dir: str | Path, config: dict, root: Path = ROOT) -> Path:
    """Write ``out_dir/manifest.json`` and return its path. Refuses to overwrite an existing manifest."""
    out = Path(out_dir)
    dirty = git_dirty(root)
    if dirty and _wants_gpu(config):
        raise DirtyTreeError("working tree is dirty: commit before any GPU run")
    device = detect_device(config)
    out.mkdir(parents=True, exist_ok=True)
    path = out / MANIFEST_NAME
    manifest: dict[str, Any] = {
        "git_commit": git_commit(root),
        "git_dirty": dirty,
        "config_sha256": config_hash(config),
        "prereg_ledger_sha256": _sha_or_none(root / "prereg" / "ledger.jsonl"),
        "uv_lock_sha256": _sha_or_none(root / "uv.lock"),
        "python": platform.python_version(),
        "libraries": library_versions(),
        "hostname": socket.gethostname(),
        "device": device,
        "seeds": _seeds(config),
        **_revisions(config),
        "start_utc": _utc_now(),
        "end_utc": None,
        "gpu_seconds": 0.0,
        "rupees_estimate": None,
        "config": config,
    }
    with open(path, "x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    return path


def finish_manifest(path: str | Path, gpu_seconds: float = 0.0, rupees_per_gpu_hour: float | None = None) -> dict:
    """Stamp end time and compute cost into an existing manifest. CPU runs keep ``rupees_estimate`` null."""
    p = Path(path)
    manifest = json.loads(p.read_text(encoding="utf-8"))
    manifest["end_utc"] = _utc_now()
    manifest["gpu_seconds"] = float(gpu_seconds)
    if manifest["device"] != "cpu" and rupees_per_gpu_hour is not None:
        manifest["rupees_estimate"] = round(gpu_seconds / 3600 * rupees_per_gpu_hour, 2)
    p.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest
