"""Linear probes and control-task readouts.

Checklist item 5.1 fills probe fitting on cached features.

Must never import rc.grading. Must not import torch, transformers,
huggingface_hub, pandas, or pyarrow at module top level.
"""

from __future__ import annotations


def fit_probe(*args, **kwargs):
    """Fit a linear probe with group-aware validation."""
    raise NotImplementedError("checklist item 5.1")
