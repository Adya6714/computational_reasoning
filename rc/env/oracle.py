"""Oracle scripts that return observable decision values.

Checklist item 1.8 fills oracle outputs aligned with decision cards.

Must not import torch, transformers, huggingface_hub, pandas, or pyarrow at
module top level (import inside functions only when needed).
"""

from __future__ import annotations


def run_oracle(instance_id: str, **kwargs) -> dict:
    """Run the oracle for an issue and return structured fields."""
    raise NotImplementedError("checklist item 1.8")
