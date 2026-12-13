"""Phase 1 HF snapshot preflight: download/verify weights needed by selected STEPS.

Fails loudly on IncompleteSnapshotError before any GPU step. Logs sizes.
Must not import torch at module top level; must never import rc.grading.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from rc.exp.phase1 import common as c

ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = ROOT / "configs" / "models"

QWEN_MODELS = ("qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen3-8b")
OLMO_MODELS = (
    "olmo3-7b-think-sft",
    "olmo3-7b-think-dpo",
    "olmo3-7b-think-rlvr-step_0825",
    "olmo3-7b-think",
)
AG_TRANSCODER = ("mwhanna/qwen3-4b-transcoders", None)  # (hf_id, revision|None)

# Step → model YAML names (and optional transcoder sentinel).
# Execution order is runner-controlled; this map is dependency-only.
STEP_MODEL_DEPS: dict[str, tuple[str, ...]] = {
    "ag": ("qwen3-4b", "qwen3-4b-transcoders"),
    "g1": ("qwen3-4b",),
    "g1b": ("qwen3-4b",),
    "g2": ("qwen3-4b",),
    "g2n1": ("qwen3-4b",),
    "r1_qwen": QWEN_MODELS,
    "r1nl_qwen": QWEN_MODELS,
    "r1": QWEN_MODELS,  # alias when family unspecified
    "r1nl": QWEN_MODELS,
    "l1": OLMO_MODELS,
    "l1n3": ("olmo3-7b-think-dpo", "olmo3-7b-think"),
    "w1": OLMO_MODELS,  # streams all stage checkpoints
    "w1b": ("olmo3-7b-think", "olmo3-7b-think-dpo"),
    "r1_olmo": ("olmo3-7b-think-dpo", "olmo3-7b-think"),
    "r1nl_olmo": ("olmo3-7b-think-dpo", "olmo3-7b-think"),
}


def _model_spec(name: str) -> dict[str, Any]:
    if name == "qwen3-4b-transcoders":
        return {"name": name, "hf_id": AG_TRANSCODER[0], "revision": AG_TRANSCODER[1]}
    path = MODELS_DIR / f"{name}.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {"name": name, "hf_id": str(raw["hf_id"]), "revision": str(raw["revision"])}


def normalize_steps(steps: Sequence[str] | str | None) -> list[str]:
    if steps is None:
        return []
    if isinstance(steps, str):
        parts = steps.replace(",", " ").split()
    else:
        parts = list(steps)
    return [str(s).strip().lower() for s in parts if str(s).strip()]


def models_for_steps(batch: str, steps: Sequence[str] | None = None) -> list[str]:
    """Return unique model/transcoder names required by batch ∩ steps."""
    batch = batch.lower().strip()
    step_list = normalize_steps(steps)
    if not step_list:
        # Full batch when steps omitted (back-compat).
        if batch == "qwen":
            return list(QWEN_MODELS) + ["qwen3-4b-transcoders"]
        if batch == "olmo":
            return list(OLMO_MODELS)
        if batch == "all":
            return list(QWEN_MODELS) + ["qwen3-4b-transcoders"] + list(OLMO_MODELS)
        raise ValueError(f"unknown batch {batch!r}; use qwen|olmo|all")

    needed: list[str] = []
    seen: set[str] = set()
    for step in step_list:
        deps = STEP_MODEL_DEPS.get(step)
        if deps is None:
            # Unknown step name: fail closed rather than silently skipping.
            raise ValueError(
                f"unknown STEPS entry {step!r}; known: {sorted(STEP_MODEL_DEPS)}"
            )
        for name in deps:
            # Filter by batch family.
            if batch == "qwen" and name.startswith("olmo"):
                continue
            if batch == "olmo" and (name.startswith("qwen") or name.endswith("transcoders")):
                continue
            if name not in seen:
                seen.add(name)
                needed.append(name)
    if not needed:
        raise ValueError(f"no model deps for batch={batch!r} steps={step_list}")
    return needed


def batch_specs(batch: str, steps: Sequence[str] | str | None = None) -> list[dict[str, Any]]:
    return [_model_spec(n) for n in models_for_steps(batch, normalize_steps(steps) or None)]


def _dir_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def verify_or_download(
    hf_id: str,
    revision: str | None = None,
    *,
    allow_download: bool = True,
) -> dict[str, Any]:
    """Ensure a complete HF snapshot is present. Downloads with network when allowed."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from huggingface_hub.utils import HfHubHTTPError

    try:
        from huggingface_hub.errors import IncompleteSnapshotError
    except ImportError:  # pragma: no cover
        IncompleteSnapshotError = RuntimeError  # type: ignore[misc, assignment]

    kwargs: dict[str, Any] = {"repo_id": hf_id}
    if revision:
        kwargs["revision"] = revision

    try:
        path = Path(snapshot_download(**kwargs, local_files_only=True))
        size = _dir_size_bytes(path)
        return {
            "hf_id": hf_id,
            "revision": revision,
            "path": str(path),
            "bytes": size,
            "gb": round(size / (1024**3), 3),
            "status": "ok_cached",
        }
    except Exception as exc:
        incomplete = isinstance(exc, IncompleteSnapshotError) or "Incomplete" in type(exc).__name__
        missing = isinstance(exc, (LocalEntryNotFoundError, FileNotFoundError, OSError))
        if not allow_download:
            raise RuntimeError(f"snapshot incomplete or missing for {hf_id}@{revision or 'main'}: {exc}") from exc
        if not (incomplete or missing or isinstance(exc, HfHubHTTPError)):
            pass

    try:
        path = Path(snapshot_download(**kwargs, local_files_only=False))
    except Exception as exc:
        raise RuntimeError(
            f"preflight failed for {hf_id}@{revision or 'main'}: {exc}. Fix the snapshot before any GPU step."
        ) from exc
    size = _dir_size_bytes(path)
    return {
        "hf_id": hf_id,
        "revision": revision,
        "path": str(path),
        "bytes": size,
        "gb": round(size / (1024**3), 3),
        "status": "ok_downloaded",
    }


def run_preflight(
    batch: str,
    *,
    allow_download: bool = True,
    out: Path | None = None,
    steps: Sequence[str] | str | None = None,
) -> dict[str, Any]:
    step_list = normalize_steps(steps)
    specs = batch_specs(batch, step_list or None)
    results = []
    errors = []
    for spec in specs:
        try:
            row = verify_or_download(
                spec["hf_id"],
                spec.get("revision"),
                allow_download=allow_download,
            )
            row["name"] = spec["name"]
            results.append(row)
            print(f"preflight ok  {spec['name']}: {row['gb']:.3f} GB  ({row['status']})  {row['path']}")
        except Exception as exc:
            errors.append({"name": spec["name"], "hf_id": spec["hf_id"], "error": str(exc)})
            print(f"preflight FAIL {spec['name']}: {exc}")
    payload = {
        "batch": batch,
        "steps": step_list or None,
        "models_required": [s["name"] for s in specs],
        "n_ok": len(results),
        "n_fail": len(errors),
        "results": results,
        "errors": errors,
        "total_gb": round(sum(r["gb"] for r in results), 3),
    }
    if out is not None:
        c.write_json(Path(out), payload)
    if errors:
        names = ", ".join(e["name"] for e in errors)
        raise RuntimeError(f"Phase 1 preflight failed for: {names}. Refusing to start GPU steps.")
    return payload
