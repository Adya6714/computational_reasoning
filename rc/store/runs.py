"""Run configuration, IDs, INDEX.csv and run directory layout.

Checklist items 2.4 and 2.5 fill run creation and storage layout.

Must not import torch, transformers, huggingface_hub, pandas, or pyarrow at
module top level (import inside functions only when needed).
"""

from __future__ import annotations


def create_run(config: dict) -> str:
    """Create a new run directory and INDEX row; return run_id."""
    raise NotImplementedError("checklist item 2.4")


def write_event(run_id: str, event: dict) -> None:
    """Append one event line under runs/<id>/events.jsonl."""
    raise NotImplementedError("checklist item 2.5")
