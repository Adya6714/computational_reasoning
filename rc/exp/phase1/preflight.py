"""Phase 1 HF snapshot preflight: download/verify every weight the batch needs.

Fails loudly on IncompleteSnapshotError before any GPU step. Logs sizes.
Must not import torch at module top level; must never import rc.grading.
"""

from __future__ import annotations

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


def _model_spec(name: str) -> dict[str, str]:
    path = MODELS_DIR / f"{name}.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {"name": name, "hf_id": str(raw["hf_id"]), "revision": str(raw["revision"])}


def batch_specs(batch: str) -> list[dict[str, Any]]:
    batch = batch.lower().strip()
    specs: list[dict[str, Any]] = []
    if batch in ("qwen", "all"):
        specs.extend(_model_spec(n) for n in QWEN_MODELS)
        specs.append({"name": "qwen3-4b-transcoders", "hf_id": AG_TRANSCODER[0], "revision": AG_TRANSCODER[1]})
    if batch in ("olmo", "all"):
        specs.extend(_model_spec(n) for n in OLMO_MODELS)
    if not specs:
        raise ValueError(f"unknown batch {batch!r}; use qwen|olmo|all")
    return specs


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

    # Prefer verifying cache first (no network) so we can log incomplete early.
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
            # Still try download for IncompleteSnapshotError-like cases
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
) -> dict[str, Any]:
    specs = batch_specs(batch)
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
