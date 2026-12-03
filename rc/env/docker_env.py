"""Disposable Docker checkouts for reproduce and fix verification.

Checklist items 1.5 and 1.6 fill failing-test and reference-fix runs.

Must not import torch, transformers, huggingface_hub, pandas, or pyarrow at
module top level (import inside functions only when needed).
"""

from __future__ import annotations


def reproduce_failing_test(instance_id: str) -> None:
    """Run the failing test in a disposable checkout."""
    raise NotImplementedError("checklist item 1.5")


def verify_reference_fix(instance_id: str) -> None:
    """Confirm the reference fix in a separate checkout."""
    raise NotImplementedError("checklist item 1.6")
