"""Teacher-forced full-sequence replay.

Checklist item 4.5 fills replay for interventions and uncached scores.

Must never import rc.grading. Must not import torch, transformers,
huggingface_hub, pandas, or pyarrow at module top level.
"""

from __future__ import annotations


def replay_sequence(*args, **kwargs):
    """Run a teacher-forced full-sequence forward pass."""
    raise NotImplementedError("checklist item 4.5")
