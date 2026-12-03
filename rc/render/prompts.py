"""Prompt rendering from decision cards and variants.

Checklist item 2.2 fills prompt templates and hashing.

Must never import rc.grading. Must not import torch, transformers,
huggingface_hub, pandas, or pyarrow at module top level.
"""

from __future__ import annotations


def render_prompt(card: dict, variant: dict) -> str:
    """Render a prompt string for one (card, variant)."""
    raise NotImplementedError("checklist item 2.2")
