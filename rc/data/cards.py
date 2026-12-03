"""Decision cards for selected issues.

Checklist item 1.8 fills one observable decision per issue.

Must not import torch, transformers, huggingface_hub, pandas, or pyarrow at
module top level (import inside functions only when needed).
"""

from __future__ import annotations


def write_decision_card(instance_id: str) -> None:
    """Author or update the decision card for an issue."""
    raise NotImplementedError("checklist item 1.8")
