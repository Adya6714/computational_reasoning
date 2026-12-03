"""Pure-Python executable excerpt environment (no Docker).

Checklist item 1.9 fills the three linked views / excerpt env.

Must not import torch, transformers, huggingface_hub, pandas, or pyarrow at
module top level (import inside functions only when needed).
"""

from __future__ import annotations


def run_excerpt(*args, **kwargs):
    """Execute an excerpt environment step or episode."""
    raise NotImplementedError("checklist item 1.9")
