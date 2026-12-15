"""S3 developmental contrasts with trajectory-aware controls (PROPOSED)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from rc.exp.phase2.model_diff import compare_checkpoints, crosscoder_feasibility, dry_run_s3

PRIMARY_CONTRASTS = (
    ("true_recurrence", "durable_recovery"),
    ("true_recurrence", "newly_introduced_assigned_error"),
    ("persistent_assigned_error", "stable_correctness"),
)


def contrast_plan() -> dict[str, Any]:
    return {
        "status": "PROPOSED",
        "primary_contrasts": [
            {
                "a": a,
                "b": b,
                "control_for": ["family_structure", "observed_task_difficulty", "tier", "template"],
                "discovery_eval": "separate families; lock discovery components before eval",
            }
            for a, b in PRIMARY_CONTRASTS
        ],
        "forbidden_interpretations": [
            "neuron_index_identity_across_checkpoints",
            "cka_alone_as_functional_correspondence",
        ],
        "causal_validation": {
            "select_on": "discovery items only",
            "validate_with": "S2 targeted interventions on held-out families",
            "components": ["resid_site", "attn_out", "mlp_out"],
        },
        "reuse": "S1 activation cache; map_site_layer/local_sweep for layer transfer",
    }


def mean_diff_by_group(
    metric_by_item: Mapping[str, float],
    group_by_item: Mapping[str, str],
    contrast: tuple[str, str],
) -> dict[str, Any]:
    a_name, b_name = contrast
    a_vals = [float(metric_by_item[i]) for i, g in group_by_item.items() if g == a_name and i in metric_by_item]
    b_vals = [float(metric_by_item[i]) for i, g in group_by_item.items() if g == b_name and i in metric_by_item]
    return {
        "contrast": list(contrast),
        "n_a": len(a_vals),
        "n_b": len(b_vals),
        "mean_a": float(np.mean(a_vals)) if a_vals else None,
        "mean_b": float(np.mean(b_vals)) if b_vals else None,
        "mean_diff_a_minus_b": (
            None if not a_vals or not b_vals else float(np.mean(a_vals) - np.mean(b_vals))
        ),
        "endpoint": "primary_proposed",
    }


def dry_run_with_contrasts(*, n_items: int = 120, out_dir=None) -> dict[str, Any]:
    base = dry_run_s3(n_items=n_items, out_dir=out_dir)
    base["contrasts"] = contrast_plan()
    base["crosscoder"] = crosscoder_feasibility(n_items, 16, 4096)
    # Fixture comparison only
    rng = np.random.default_rng(0)
    a = rng.normal(size=(40, 16))
    b = a + rng.normal(scale=0.05, size=a.shape)
    base["fixture_compare_checkpoints"] = compare_checkpoints(a, b)
    base["result_status"] = "NO_EXPERIMENTAL_RESULTS"
    return base
