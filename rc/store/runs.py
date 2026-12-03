"""Run configuration, IDs, INDEX.csv and run directory layout.

Checklist items 2.4 and 2.5 fill run creation and storage layout.

Must not import torch, transformers, huggingface_hub, pandas, or pyarrow at
module top level (import inside functions only when needed).
"""

from __future__ import annotations

import json
import os
from pathlib import Path


def create_run(runs_dir, run_id) -> Path:
    """Create ``runs_dir/run_id`` exclusively and mark STATUS open."""
    run_dir = Path(runs_dir) / run_id
    try:
        os.makedirs(run_dir, exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(
            "run ID already exists: never overwrite a run"
        ) from exc
    (run_dir / "STATUS").write_text("open", encoding="utf-8")
    return run_dir


def mark_complete(run_dir) -> None:
    """Write STATUS complete for an existing run directory."""
    Path(run_dir, "STATUS").write_text("complete", encoding="utf-8")


def append_event(run_dir, event: dict) -> None:
    """Append one JSON line to events.jsonl; refuse completed runs."""
    run_path = Path(run_dir)
    status = (run_path / "STATUS").read_text(encoding="utf-8").strip()
    if status == "complete":
        raise RuntimeError("run is complete: never append events")
    with (run_path / "events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, sort_keys=True) + "\n")


def write_event(run_id: str, event: dict) -> None:
    """Append one event line under runs/<id>/events.jsonl."""
    raise NotImplementedError("checklist item 2.5")
