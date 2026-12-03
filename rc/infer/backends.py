"""Inference backends: oracle, constant, random, hf_open, hosted.

Checklist items 2.3, 3.2 and 4.4 fill backend implementations.

Must never import rc.grading. Must not import torch, transformers,
huggingface_hub, pandas, or pyarrow at module top level.
"""

from __future__ import annotations


def get_backend(name: str):
    """Return a backend callable by name."""
    raise NotImplementedError("checklist item 2.3")


def oracle(prompt: str, **kwargs):
    """Oracle backend (gold action)."""
    raise NotImplementedError("checklist item 2.3")


def constant(prompt: str, **kwargs):
    """Constant backend (always first option)."""
    raise NotImplementedError("checklist item 2.3")


def random(prompt: str, **kwargs):
    """Seeded random backend."""
    raise NotImplementedError("checklist item 2.3")


def hf_open(prompt: str, **kwargs):
    """Local Hugging Face open-weights backend."""
    raise NotImplementedError("checklist item 3.2")


def hosted(prompt: str, **kwargs):
    """Hosted API backend."""
    raise NotImplementedError("checklist item 4.4")
