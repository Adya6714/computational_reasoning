"""Capture and patch hooks for residual / layer sites.

Checklist item 3.4 fills GPT-NeoX (and later) hook registration.

Must never import rc.grading. Must not import torch, transformers,
huggingface_hub, pandas, or pyarrow at module top level.
"""

from __future__ import annotations


def capture_residual(*args, **kwargs):
    """Register capture hooks for residual stream sites."""
    raise NotImplementedError("checklist item 3.4")


def patch_residual(*args, **kwargs):
    """Register patch hooks that substitute activations."""
    raise NotImplementedError("checklist item 3.4")
