"""Endpoint classification for generated integer answers."""

from __future__ import annotations

from enum import Enum
from typing import Any


class EndpointLabel(str, Enum):
    ASSIGNED = "assigned"
    CORRECT = "correct"
    OTHER = "other"
    INVALID = "invalid"


def _as_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        if isinstance(value, float) and value != value:  # NaN
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def classify_generation(gen: Any, assigned: Any, baseline: Any) -> EndpointLabel:
    """Classify one generation against assigned and baseline rivals.

    1. Assigned incorrect value (equals assigned).
    2. Correct baseline value (equals baseline, not assigned).
    3. Other valid incorrect value (parsed int, neither assigned nor baseline).
    4. Invalid or missing generation.
    """
    g = _as_int(gen)
    a = _as_int(assigned)
    b = _as_int(baseline)
    if g is None or a is None or b is None:
        return EndpointLabel.INVALID
    if a == b:
        # Distinctness is required for DEAD items; treat as invalid for scoring.
        return EndpointLabel.INVALID
    if g == a:
        return EndpointLabel.ASSIGNED
    if g == b:
        return EndpointLabel.CORRECT
    return EndpointLabel.OTHER
