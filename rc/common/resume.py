"""Append-only / skip-complete resume helpers for E4, E5 and repr campaigns.

Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from rc.common.hashing import sha256_file


def read_jsonl_ids(path: Path, id_key: str = "unit_id") -> set[str]:
    """Ids already present in an append-only JSONL (missing file → empty)."""
    if not path.is_file():
        return set()
    out: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if id_key in row:
            out.add(str(row[id_key]))
    return out


def append_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    """Append rows as JSONL; create parent dirs. Returns number of rows written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(dict(row), sort_keys=True, default=str) + "\n")
            n += 1
    return n


def verify_files_sha256(path: Path, expected: Mapping[str, str]) -> bool:
    """True when every expected basename exists under ``path`` with matching sha256."""
    if not path.is_dir():
        return False
    for name, digest in expected.items():
        p = path / name
        if not p.is_file() or sha256_file(p) != digest:
            return False
    return True


def e4_run_complete(run_dir: Path) -> bool:
    """True when a grid run has final metrics + last checkpoint with verified sha256."""
    metrics = run_dir / "metrics.json"
    ckpts = run_dir / "checkpoints.json"
    if not metrics.is_file() or not ckpts.is_file():
        return False
    try:
        meta = json.loads(metrics.read_text(encoding="utf-8"))
        saved = json.loads(ckpts.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not saved or not isinstance(saved, list):
        return False
    final = saved[-1]
    files = final.get("files") or {}
    ckpt_path = Path(final.get("path") or "")
    if not ckpt_path.is_dir():
        # path may be relative to run_dir
        ckpt_path = run_dir / "checkpoints" / ckpt_path.name if ckpt_path.name else Path()
        if not ckpt_path.is_dir():
            # try step from record
            step = final.get("step")
            if step is None:
                return False
            ckpt_path = run_dir / "checkpoints" / f"step_{int(step):05d}"
    if not verify_files_sha256(ckpt_path, files):
        return False
    return bool(meta.get("complete")) and meta.get("final_adapter_sha256") == final.get("adapter_sha256")


def e4_latest_checkpoint(run_dir: Path) -> dict[str, Any] | None:
    """Latest checkpoint record from checkpoints.json, or None."""
    ckpts = run_dir / "checkpoints.json"
    if not ckpts.is_file():
        return None
    try:
        saved = json.loads(ckpts.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(saved, list) or not saved:
        return None
    return saved[-1]


def jsonl_unit_id(row: Mapping[str, Any], id_keys: Sequence[str] | None = None) -> str:
    """Stable unit id for append-only JSONL rows (prefers ``unit_id``, else joined keys)."""
    if "unit_id" in row and row["unit_id"] is not None:
        return str(row["unit_id"])
    keys = list(id_keys or ("triad_id", "mode", "layer", "position", "neuron", "condition", "donor"))
    parts = [f"{k}={row[k]}" for k in keys if k in row and row[k] is not None]
    if not parts:
        raise ValueError(f"row has no unit_id and none of {keys}: {sorted(row)}")
    return "|".join(parts)


def filter_pending_rows(
    rows: Iterable[Mapping[str, Any]],
    done_ids: set[str],
    id_keys: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Drop rows whose unit id is already in ``done_ids`` or earlier in ``rows``."""
    out: list[dict[str, Any]] = []
    seen = set(done_ids)
    for row in rows:
        uid = jsonl_unit_id(row, id_keys)
        if uid in seen:
            continue
        seen.add(uid)
        payload = dict(row)
        payload.setdefault("unit_id", uid)
        out.append(payload)
    return out


def write_e4_metrics(run_dir: Path, record: Mapping[str, Any]) -> Path:
    """Write metrics.json marking the run complete (used for skip-on-resume)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    final = (record.get("checkpoints") or [{}])[-1]
    payload = {
        "complete": True,
        "name": record.get("name"),
        "steps": record.get("steps"),
        "final_loss": (record.get("losses") or [None])[-1],
        "final_adapter_sha256": final.get("adapter_sha256"),
        "gate": record.get("gate"),
        "eval": {k: record.get("eval", {}).get(k) for k in ("n", "parse_rate", "accuracy")}
        if isinstance(record.get("eval"), dict)
        else None,
        "max_memory_allocated": record.get("max_memory_allocated"),
    }
    path = run_dir / "metrics.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
