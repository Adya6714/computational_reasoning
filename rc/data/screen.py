"""Automated keyword screen for state-dependency shortlist.

Checklist item 1.3 fills scoring against configs/screen.yaml.

Must not import torch, transformers, huggingface_hub, pandas, or pyarrow at
module top level (import inside functions only when needed).
"""

from __future__ import annotations


def screen_candidates() -> None:
    """Score inventory rows and write manifests/screen_candidates.csv."""
    raise NotImplementedError("checklist item 1.3")
