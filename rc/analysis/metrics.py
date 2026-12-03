"""Primary metrics for RQs and campaigns.

Checklist items 6.2–6.5 fill metric definitions and tables.

Must not import torch, transformers, huggingface_hub, pandas, or pyarrow at
module top level (import inside functions only when needed).
"""

from __future__ import annotations


def compute_metrics(*args, **kwargs) -> dict:
    """Compute analysis metrics for a run or study."""
    raise NotImplementedError("checklist item 6.2")
