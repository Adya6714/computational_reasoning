"""Full action log-probability scoring.

Checklist item 2.3 fills sum log P(action tokens | prefix) and class logsumexp.

Must not import torch, transformers, huggingface_hub, pandas, or pyarrow at
module top level (import inside functions only when needed).
"""

from __future__ import annotations


def action_logprob(*args, **kwargs):
    """Sum log-probabilities of action tokens given a prefix."""
    raise NotImplementedError("checklist item 2.3")


def class_logprob(*args, **kwargs):
    """Logsumexp over equivalent action strings in a class."""
    raise NotImplementedError("checklist item 2.3")
