"""Action string normalization and action-class mapping helpers.

Checklist item 2.3 fills normalize-and-classify for free-form tool actions.

Must not import torch, transformers, huggingface_hub, pandas, or pyarrow at
module top level (import inside functions only when needed).
"""

from __future__ import annotations


def normalize_action(text: str) -> str:
    """Normalize a free-form tool action string."""
    raise NotImplementedError("checklist item 2.3")


def action_class(text: str) -> str:
    """Map a normalized action to its action class."""
    raise NotImplementedError("checklist item 2.3")
