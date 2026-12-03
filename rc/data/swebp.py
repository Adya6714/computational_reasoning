"""SWE-Bench Pro fetch and inventory.

Checklist items 1.1 and 1.2 fill dataset download and row inventory.

Must not import torch, transformers, huggingface_hub, pandas, or pyarrow at
module top level (import inside functions only when needed).
"""

from __future__ import annotations


def fetch_dataset(*, config: str, revision: str) -> None:
    """Download SWE-Bench Pro at a pinned revision."""
    raise NotImplementedError("checklist item 1.1")


def build_inventory() -> None:
    """Write manifests/inventory.csv for every row."""
    raise NotImplementedError("checklist item 1.2")
