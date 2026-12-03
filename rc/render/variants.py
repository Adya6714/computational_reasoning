"""Observation variant generator (REL/IRR/rotations and extensions).

Checklist item 1.12 fills generator extensions before mechanism work.

Must never import rc.grading. Must not import torch, transformers,
huggingface_hub, pandas, or pyarrow at module top level.
"""

from __future__ import annotations


def build_variants(card: dict) -> list[dict]:
    """Build observation variants for a decision card."""
    raise NotImplementedError("checklist item 1.12")
