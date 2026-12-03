"""Action-class rubric and equivalence adjudication.

Checklist item 2.3 fills free-form action class mapping tables.

Must not import torch, transformers, huggingface_hub, pandas, or pyarrow at
module top level (import inside functions only when needed).
"""

from __future__ import annotations


def map_action_class(action: str) -> str:
    """Map a free-form action to its adjudicated class."""
    raise NotImplementedError("checklist item 2.3")
