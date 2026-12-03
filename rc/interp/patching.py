"""Interchange / ablation / control patching interventions.

Checklist item 5.2 fills E2A-style patching protocols.

Must never import rc.grading. Must not import torch, transformers,
huggingface_hub, pandas, or pyarrow at module top level.
"""

from __future__ import annotations


def interchange_patch(*args, **kwargs):
    """Run an interchange (or related) patch intervention."""
    raise NotImplementedError("checklist item 5.2")
