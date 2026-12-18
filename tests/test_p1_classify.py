"""P1 endpoint classification and missing-output handling."""

from __future__ import annotations

import math

import pytest

from rc.analysis.p1.classify import EndpointLabel, classify_generation


@pytest.mark.parametrize(
    "gen,assigned,baseline,expected",
    [
        (45, 45, 97, EndpointLabel.ASSIGNED),
        (97, 45, 97, EndpointLabel.CORRECT),
        (12, 45, 97, EndpointLabel.OTHER),
        (None, 45, 97, EndpointLabel.INVALID),
        ("", 45, 97, EndpointLabel.INVALID),
        ("x", 45, 97, EndpointLabel.INVALID),
        (45, 45, 45, EndpointLabel.INVALID),  # non-distinct rivals
        (float("nan"), 1, 2, EndpointLabel.INVALID),
    ],
)
def test_classify_generation(gen, assigned, baseline, expected):
    if isinstance(gen, float) and math.isnan(gen):
        assert classify_generation(gen, assigned, baseline) == expected
    else:
        assert classify_generation(gen, assigned, baseline) == expected
