"""Paper and site figures from run tables.

Checklist item 7.3 fills figure generation.

Must not import torch, transformers, huggingface_hub, pandas, or pyarrow at
module top level (import inside functions only when needed).
"""

from __future__ import annotations


def make_figures(*args, **kwargs) -> None:
    """Render analysis figures for a run or report."""
    raise NotImplementedError("checklist item 7.3")
