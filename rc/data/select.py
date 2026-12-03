"""Manual screening display and issue selection.

Checklist items 1.4 and 1.7 fill show/select flows.

Must not import torch, transformers, huggingface_hub, pandas, or pyarrow at
module top level (import inside functions only when needed).
"""

from __future__ import annotations


def show_instance(instance_id: str) -> None:
    """Display one candidate for manual screening."""
    raise NotImplementedError("checklist item 1.4")


def select_issues(ids: list[str], note: str) -> None:
    """Append selected issue IDs to manifests/selected.yaml."""
    raise NotImplementedError("checklist item 1.7")
