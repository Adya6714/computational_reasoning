"""Denominator waterfall for coverage reporting.

Checklist item 7.3 fills the screening/coverage waterfall figure.

Must not import torch, transformers, huggingface_hub, pandas, or pyarrow at
module top level (import inside functions only when needed).
"""

from __future__ import annotations


def denominator_waterfall(*args, **kwargs) -> None:
    """Build the denominator waterfall from screening manifests."""
    raise NotImplementedError("checklist item 7.3")
