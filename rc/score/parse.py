"""Strict letter/action parsing from raw model responses.

Checklist item 2.3 fills the strict parser.

Must not import torch, transformers, huggingface_hub, pandas, or pyarrow at
module top level (import inside functions only when needed).
"""

from __future__ import annotations


def strict_parse(text: str) -> str | None:
    """Parse a standalone letter choice; return None if unparseable."""
    raise NotImplementedError("checklist item 2.3")
