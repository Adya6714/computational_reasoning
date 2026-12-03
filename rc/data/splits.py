"""Train/eval split assignment before variants.

Checklist item 1.13 fills repo/family splits and leakage checks.

Must not import torch, transformers, huggingface_hub, pandas, or pyarrow at
module top level (import inside functions only when needed).
"""

from __future__ import annotations


def assign_splits(*, scheme: str) -> None:
    """Write manifests/splits.csv and manifests/splits.hash."""
    raise NotImplementedError("checklist item 1.13")
