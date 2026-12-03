"""Event and artefact schemas (dataclasses / JSONL IO).

Checklist item 2.1 fills schemas that separate rendering, inference, scoring
and writing.

Must not import torch, transformers, huggingface_hub, pandas, or pyarrow at
module top level (import inside functions only when needed).
"""

from __future__ import annotations


def load_event(path: str) -> dict:
    """Load one event record from JSONL/JSON."""
    raise NotImplementedError("checklist item 2.1")


def dump_event(event: dict, path: str) -> None:
    """Write one event record."""
    raise NotImplementedError("checklist item 2.1")
