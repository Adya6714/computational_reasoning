"""V0 known-route policies for instrument checks.

Checklist item 3.5 fills constructed copy / relevant-read / irrelevant-read /
redundant routes.

Must never import rc.grading. Must not import torch, transformers,
huggingface_hub, pandas, or pyarrow at module top level.
"""

from __future__ import annotations


def build_known_routes(*args, **kwargs):
    """Construct known-route policies for scorer and patch tests."""
    raise NotImplementedError("checklist item 3.5")
