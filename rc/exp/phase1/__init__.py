"""Phase 1 mech-interp instruments: AG, G1, G2, R1, L1, W1.

CPU dry-runs, alpha=0 / no-op sanity gates, SHA256SUMS skip, manifests with primary
contrasts. LLMs never produce labels.
"""

from __future__ import annotations

from rc.exp.phase1.cli import app, register

__all__ = ["app", "register"]
