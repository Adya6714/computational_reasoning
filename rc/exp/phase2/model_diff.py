"""S3 developmental model diffing across SFT/DPO/RLVR/final.

Separates hypotheses A–E. Neuron index ≠ functional identity.
Must not import torch at module top level.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Reuse existing developmental helpers (do not reimplement relative-depth mapping).
# Do NOT reuse developmental.dry_run_cost — it uses pre-GST-inclusive rates.
from rc.analysis.developmental import local_sweep, map_site_layer

HYPOTHESES = {
    "A": "representation_repair",
    "B": "suppression_of_incorrect_computation",
    "C": "emergence_of_alternative_computation",
    "D": "output_level_correction",
    "E": "stable_item_difficulty",
}


@dataclass(frozen=True)
class HypothesisSpec:
    key: str
    name: str
    predicted: str
    falsification: str
    confounds: str


HYPOTHESIS_SPECS = [
    HypothesisSpec(
        "A",
        HYPOTHESES["A"],
        "Correct-state decode↑; CKA to correct donor↑ on recovered items",
        "Decode flat while behaviour corrects",
        "Output-only readout change",
    ),
    HypothesisSpec(
        "B",
        HYPOTHESES["B"],
        "Assigned-state decode↓ or causal effect↓; LIVE preserved",
        "Assigned decode intact and still causal",
        "Global capacity loss",
    ),
    HypothesisSpec(
        "C",
        HYPOTHESES["C"],
        "New sites/layers gain causal effect; old sites retain decode",
        "New causal sites absent",
        "Prompt-template shift",
    ),
    HypothesisSpec(
        "D",
        HYPOTHESES["D"],
        "Behaviour corrects; probes/interchange null at computation sites",
        "Site-level causal restoration succeeds",
        "Answer-token lexical shortcut",
    ),
    HypothesisSpec(
        "E",
        HYPOTHESES["E"],
        "Trajectory groups explained by static features alone",
        "History adds predictive value after features (P1 M3−M4)",
        "Family leakage",
    ),
]


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear CKA between examples×features matrices (centered)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    xtx = x.T @ x
    yty = y.T @ y
    xty = x.T @ y
    hsic_xy = np.linalg.norm(xty, ord="fro") ** 2
    hsic_xx = np.linalg.norm(xtx, ord="fro") ** 2
    hsic_yy = np.linalg.norm(yty, ord="fro") ** 2
    denom = np.sqrt(hsic_xx * hsic_yy)
    if denom <= 0:
        return float("nan")
    return float(hsic_xy / denom)


def centered_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    if ss_tot <= 0:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def subspace_alignment(a: np.ndarray, b: np.ndarray, k: int = 8) -> float:
    """Principal-angle based alignment of top-k subspaces (0–1)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean(axis=0, keepdims=True)
    b = b - b.mean(axis=0, keepdims=True)
    ua, _, _ = np.linalg.svd(a, full_matrices=False)
    ub, _, _ = np.linalg.svd(b, full_matrices=False)
    k = min(k, ua.shape[1], ub.shape[1])
    m = ua[:, :k].T @ ub[:, :k]
    # singular values of subspace overlap
    s = np.linalg.svd(m, compute_uv=False)
    return float(np.mean(s**2))


def activation_displacement(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = a - b
    return {
        "mean_l2": float(np.linalg.norm(d, axis=-1).mean()),
        "mean_cosine": float(
            np.mean(
                np.sum(a * b, axis=-1)
                / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-8)
            )
        ),
    }


def neuron_activation_diff(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Per-neuron mean activation difference. Index identity ≠ function."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    da = a.mean(axis=0) - b.mean(axis=0)
    return {
        "mean_abs_diff": float(np.mean(np.abs(da))),
        "max_abs_diff": float(np.max(np.abs(da))),
        "top_neuron_indices_are_not_functional_ids": True,
    }


def permutation_stability(a: np.ndarray, b: np.ndarray, n_perm: int = 20, seed: int = 0) -> dict[str, float]:
    """Compare true CKA to feature-permutation null (cross-checkpoint control)."""
    rng = np.random.default_rng(seed)
    true = linear_cka(a, b)
    nulls = []
    for _ in range(n_perm):
        bp = b[:, rng.permutation(b.shape[1])]
        nulls.append(linear_cka(a, bp))
    arr = np.asarray(nulls, dtype=np.float64)
    return {
        "cka": true,
        "null_mean": float(arr.mean()),
        "null_std": float(arr.std(ddof=1) if len(arr) > 1 else 0.0),
        "cka_minus_null": float(true - arr.mean()),
    }


def interaction_corrected_vs_relapsed(
    metric_by_item: Mapping[str, float],
    groups: Mapping[str, str],
) -> dict[str, Any]:
    """Simple group means for corrected vs relapsed contrast (exploratory until prereg)."""
    buckets: dict[str, list[float]] = {}
    for item_id, val in metric_by_item.items():
        g = groups.get(item_id, "unknown")
        buckets.setdefault(g, []).append(float(val))
    summary = {g: {"n": len(vs), "mean": float(np.mean(vs)) if vs else None} for g, vs in buckets.items()}
    return {"by_group": summary, "endpoint": "primary_proposed"}


def crosscoder_feasibility(n_items: int, n_layers: int, d_model: int) -> dict[str, Any]:
    """Optional sparse-feature / crosscoder recommendation vs simpler baselines."""
    est_bytes = n_items * n_layers * d_model * 2 * 2  # two checkpoints fp16
    recommend = est_bytes < 2_000_000_000 and n_items >= 200
    return {
        "optional": True,
        "estimated_activation_bytes_two_ckpts": est_bytes,
        "recommend_compute": False if not recommend else "conditional",
        "justify_against": [
            "linear_cka",
            "ridge_probes",
            "neuron_overlap_with_permutation_controls",
        ],
        "default": (
            "Defer crosscoder unless baselines leave residual structure unexplained."
        ),
    }


def dry_run_s3(
    *,
    n_items: int = 120,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    payload = {
        "study": "S3",
        "mode": "dry_run",
        "hypotheses": [h.__dict__ for h in HYPOTHESIS_SPECS],
        "analyses": [
            "per_layer_representation_change",
            "linear_cka",
            "centered_r2_heldout",
            "subspace_alignment",
            "activation_displacement",
            "neuron_activation_differences",
            "coactive_neuron_groups",
            "corrected_vs_relapsed_interaction",
            "cross_checkpoint_functional_transfer",
            "component_causal_effect_changes",
        ],
        "crosscoder": crosscoder_feasibility(n_items, 16, 4096),
        "budget_ceiling": 400.0,
        "result_status": "NO_EXPERIMENTAL_RESULTS",
        "neuron_identity_warning": (
            "Do not equate neuron index identity across checkpoints with functional identity."
        ),
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "s3_dry_run.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return payload


def compare_checkpoints(
    acts_a: np.ndarray,
    acts_b: np.ndarray,
    *,
    heldout_pred: np.ndarray | None = None,
    heldout_true: np.ndarray | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "cka": linear_cka(acts_a, acts_b),
        "subspace_alignment": subspace_alignment(acts_a, acts_b),
        "displacement": activation_displacement(acts_a, acts_b),
        "neuron_diff": neuron_activation_diff(acts_a, acts_b),
        "permutation_control": permutation_stability(acts_a, acts_b),
    }
    if heldout_pred is not None and heldout_true is not None:
        out["centered_r2_heldout"] = centered_r2(heldout_true, heldout_pred)
    return out


def transfer_site_layers(
    source_layer: int,
    *,
    source_n_layers: int = 32,
    target_n_layers: int = 32,
    sweep_offsets: tuple[int, ...] = (-2, -1, 0, 1, 2),
) -> dict[str, Any]:
    """Map a discovery-site layer across checkpoints via relative depth + local sweep."""
    mapped = map_site_layer(source_layer, source_n_layers, target_n_layers)
    sweep = local_sweep(int(mapped["target_layer"]), target_n_layers, offsets=sweep_offsets)
    return {**mapped, "local_sweep": sweep}
