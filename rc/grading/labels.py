"""Independent human label packets and label IO.

Checklist item 1.10 fills two-reader label export and storage.

Must not import torch, transformers, huggingface_hub, pandas, or pyarrow at
module top level (import inside functions only when needed).
"""

from __future__ import annotations


def export_label_packet(instance_id: str) -> None:
    """Export visible prefix and options for human labelling."""
    raise NotImplementedError("checklist item 1.10")
