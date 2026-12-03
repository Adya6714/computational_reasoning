"""Activation shard write/read with checksums and resume.

Checklist item 2.6 fills atomic shard checkpointing.

Must not import torch, transformers, huggingface_hub, pandas, or pyarrow at
module top level (import inside functions only when needed).
"""

from __future__ import annotations


def write_shard(path: str, payload, meta: dict) -> None:
    """Atomically write a shard and its .meta.json."""
    raise NotImplementedError("checklist item 2.6")


def read_shard(path: str):
    """Read a shard after verifying metadata checksums."""
    raise NotImplementedError("checklist item 2.6")
