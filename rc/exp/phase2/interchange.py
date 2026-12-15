"""S2 same-checkpoint causal interchange interventions.

Uses rc.run.hooks for real tensor edits. Distinguishes availability from causal use.
Must not import torch at module top level.

Reuse notes (from Phase 1 G1/L1):
- Prefer residual/component patch via ``rc.run.hooks`` for site interchange.
- If adapting L1 donor-cache head-z patches: compact answer-only z requires
  ``source_rows=list(range(len(answer)))``, never absolute prompt indices
  (see ``tests/test_phase1_head_patch.py``).
- Keep discovery vs evaluation families disjoint; do not claim unique circuits
  without sham/random/norm-matched controls.
- Tokenizer alignment: use ``rc.exp.phase1.tokenizer_align`` and fail closed on
  ambiguous spans (same policy as L1; unlike G2 silent fallbacks).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rc.exp.phase2.storage_estimate import budget_check, cost_rupees, estimate_forwards_s2

ARMS = (
    "clean_recipient",
    "clean_donor",
    "sham",
    "guard_patch",
    "assignment_patch",
    "read_patch",
    "attn_out_patch",
    "mlp_out_patch",
    "random_site",
    "norm_matched_random",
)


@dataclass
class InterchangeUnit:
    unit_id: str
    family_id: str
    split: str  # discovery | evaluation
    recipient_ids: list[int]
    donor_ids: list[int]
    recipient_pos: dict[str, int]
    donor_pos: dict[str, int]
    oracle_recipient: int
    oracle_donor: int
    factors: dict[str, Any] = field(default_factory=dict)


@dataclass
class ArmResult:
    arm: str
    direction: str  # donor_to_recipient | recipient_to_donor
    layer: int
    site: str
    gen_value: int | None
    margin_delta: float | None
    tensor_changed: bool
    sham: bool = False


def verify_tensor_change(before, after, positions: Sequence[int]) -> bool:

    if before.shape != after.shape:
        raise ValueError("tensor shape mismatch in instrumentation test")
    pos = [int(p) for p in positions]
    delta = (before[:, pos] - after[:, pos]).abs().max().item()
    return bool(delta > 0)


def run_sham_instrumentation(loaded, *, layer: int, positions: Sequence[int], ids: Sequence[int]) -> dict[str, Any]:
    """Confirm sham hook attaches and leaves activations unchanged."""
    import torch

    from rc.run import hooks

    store_a: dict = {}
    store_b: dict = {}
    x = torch.tensor([list(ids)], device=loaded.device)
    with torch.no_grad():
        with hooks.capture(loaded, "resid", [layer], store_a, list(positions)):
            loaded.model(input_ids=x)
        with hooks.sham(loaded, "resid", layer, list(positions)):
            with hooks.capture(loaded, "resid", [layer], store_b, list(positions)):
                loaded.model(input_ids=x)
    a = store_a[("resid", layer)]
    b = store_b[("resid", layer)]
    changed = verify_tensor_change(a, b, range(a.shape[1]))  # compare captured slices
    # sham should NOT change
    return {
        "arm": "sham",
        "tensor_changed": bool(changed),
        "ok": not changed,
        "max_abs_delta": float((a - b).abs().max().item()),
    }


def run_patch_instrumentation(
    loaded,
    *,
    layer: int,
    positions: Sequence[int],
    ids: Sequence[int],
    values,
) -> dict[str, Any]:
    """Confirm a real residual patch changes tensors at valid positions."""
    import torch

    from rc.run import hooks

    store_a: dict = {}
    store_b: dict = {}
    x = torch.tensor([list(ids)], device=loaded.device)
    with torch.no_grad():
        with hooks.capture(loaded, "resid", [layer], store_a, list(positions)):
            loaded.model(input_ids=x)
        with hooks.patch_resid(loaded, layer, list(positions), values):
            with hooks.capture(loaded, "resid", [layer], store_b, list(positions)):
                loaded.model(input_ids=x)
    a = store_a[("resid", layer)]
    b = store_b[("resid", layer)]
    changed = verify_tensor_change(a, b, range(a.shape[1]))
    return {
        "arm": "assignment_patch",
        "tensor_changed": bool(changed),
        "ok": bool(changed),
        "max_abs_delta": float((a - b).abs().max().item()),
    }


def bidirectional_plan(unit: InterchangeUnit, arms: Sequence[str] = ARMS) -> list[dict[str, str]]:
    rows = []
    for arm in arms:
        for direction in ("donor_to_recipient", "recipient_to_donor"):
            rows.append({"unit_id": unit.unit_id, "arm": arm, "direction": direction})
    return rows


def dry_run_s2(
    units: Sequence[InterchangeUnit],
    *,
    n_layers_sites: int = 6,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    n_pairs = len(units)
    fwd = estimate_forwards_s2(n_pairs=n_pairs, n_arms=len(ARMS), n_layers_sites=n_layers_sites)
    cost = cost_rupees(fwd["forwards"], seconds_per_forward=0.45, sku="a100")
    bud = budget_check("S2", cost["rupees_gst_inclusive"])
    disc = sum(1 for u in units if u.split == "discovery")
    ev = sum(1 for u in units if u.split == "evaluation")
    payload = {
        "study": "S2",
        "mode": "dry_run",
        "n_units": n_pairs,
        "n_discovery": disc,
        "n_evaluation": ev,
        "arms": list(ARMS),
        "forwards": fwd,
        "cost": cost,
        "budget": bud,
        "primary_endpoints": [
            "bidirectional_interchange_accuracy_minus_sham",
            "live_preservation_under_dead_restoration",
        ],
        "result_status": "NO_EXPERIMENTAL_RESULTS",
        "claim_boundary": (
            "Do not claim unique circuits without specificity controls; "
            "availability (S1) ≠ causal use (S2)."
        ),
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "s2_dry_run.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return payload


def score_interchange_accuracy(
    results: Sequence[Mapping[str, Any]],
    *,
    target_key: str = "matches_counterfactual",
) -> dict[str, Any]:
    by_arm: dict[str, list[int]] = {}
    for row in results:
        by_arm.setdefault(str(row["arm"]), []).append(int(bool(row.get(target_key))))
    summary = {
        arm: {"n": len(vs), "rate": (sum(vs) / len(vs) if vs else None)} for arm, vs in by_arm.items()
    }
    sham = summary.get("sham", {}).get("rate")
    primary = summary.get("assignment_patch", {}).get("rate")
    return {
        "by_arm": summary,
        "primary_minus_sham": (None if primary is None or sham is None else primary - sham),
        "endpoint": "primary",
    }
