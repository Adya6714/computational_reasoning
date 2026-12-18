"""Activation storage and forward-count estimators (no GPU)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rc.exp.phase2.checkpoints import (
    BUDGET_CEILINGS,
    OLMO_D_MODEL,
    OLMO_N_LAYERS,
    RATES_INR,
)


@dataclass(frozen=True)
class StorageEstimate:
    n_items: int
    n_checkpoints: int
    n_sites: int
    n_layers: int
    d_model: int
    bytes_per_item_raw: int
    bytes_per_item_fp16_resid: int
    bytes_total_fp16_resid: int
    bytes_total_with_attn_mlp: int
    note: str


def pilot_home_free_requirement(
    *,
    n_items: int = 18,
    n_checkpoints: int = 4,
    n_sites: int = 4,
    n_layers: int = 16,
    safety_margin_bytes: int = 256 * 1024 * 1024,
    absolute_floor_bytes: int = 1 * 1024 * 1024 * 1024,
) -> dict[str, Any]:
    """Engineering-pilot /home free-space requirement with cache estimate + margin.

    Durable activations stay under /home; /tmp is temporary only.
    """
    est = estimate_storage(
        n_items=n_items,
        n_checkpoints=n_checkpoints,
        n_sites=n_sites,
        n_layers=n_layers,
        include_attn_mlp=False,
    )
    need = int(est.bytes_total_fp16_resid) + int(safety_margin_bytes)
    required = max(need, int(absolute_floor_bytes))
    return {
        "cache_bytes_estimate": int(est.bytes_total_fp16_resid),
        "safety_margin_bytes": int(safety_margin_bytes),
        "absolute_floor_bytes": int(absolute_floor_bytes),
        "required_home_free_bytes": required,
        "durable_root": "/home",
        "temporary_root": "/tmp",
        "note": "Pilot may use 1 GiB floor when cache+margin is smaller; never drop below floor.",
    }


def resid_bytes_per_item(
    *,
    n_sites: int = 5,
    n_layers: int = OLMO_N_LAYERS,
    d_model: int = OLMO_D_MODEL,
    zstd_ratio: float = 1.6,
) -> int:
    """fp16 residual [L, P, d] plus small int metadata; approximate compressed size."""
    raw = n_layers * n_sites * d_model * 2  # float16
    meta = 256
    return int((raw + meta) / max(zstd_ratio, 1.0))


def estimate_storage(
    *,
    n_items: int,
    n_checkpoints: int = 4,
    n_sites: int = 5,
    n_layers: int = OLMO_N_LAYERS,
    d_model: int = OLMO_D_MODEL,
    include_attn_mlp: bool = False,
) -> StorageEstimate:
    per = resid_bytes_per_item(n_sites=n_sites, n_layers=n_layers, d_model=d_model)
    total = per * n_items * n_checkpoints
    # attn + mlp outputs ≈ 2× resid if stored at same sites/layers
    full = total * 3 if include_attn_mlp else total
    return StorageEstimate(
        n_items=n_items,
        n_checkpoints=n_checkpoints,
        n_sites=n_sites,
        n_layers=n_layers,
        d_model=d_model,
        bytes_per_item_raw=n_layers * n_sites * d_model * 2,
        bytes_per_item_fp16_resid=per,
        bytes_total_fp16_resid=total,
        bytes_total_with_attn_mlp=full,
        note=(
            "Estimates assume selected-site residual capture on remote storage. "
            "Do not download multi-GB activations to the Mac. Prefer /tmp then "
            "verify persistent volume before retention."
        ),
    )


def estimate_forwards_s1(
    *,
    n_items: int,
    n_checkpoints: int = 4,
    forwards_per_item: int = 1,
) -> dict[str, Any]:
    """One forward per item per checkpoint when all layers/sites captured together."""
    forwards = n_items * n_checkpoints * forwards_per_item
    return {
        "forwards": forwards,
        "n_items": n_items,
        "n_checkpoints": n_checkpoints,
        "forwards_per_item": forwards_per_item,
    }


def estimate_forwards_s2(
    *,
    n_pairs: int,
    n_arms: int,
    n_layers_sites: int,
    bidirectional: bool = True,
) -> dict[str, Any]:
    direction = 2 if bidirectional else 1
    # clean recipient + clean donor + arms × directions (approx)
    forwards = n_pairs * (2 + n_arms * direction) * max(n_layers_sites, 1)
    return {
        "forwards": forwards,
        "n_pairs": n_pairs,
        "n_arms": n_arms,
        "n_layers_sites": n_layers_sites,
        "bidirectional": bidirectional,
    }


def cost_rupees(
    forwards: int,
    *,
    seconds_per_forward: float = 0.35,
    sku: str = "a100",
    overhead_hours: float = 0.15,
) -> dict[str, Any]:
    hours = forwards * seconds_per_forward / 3600.0 + overhead_hours
    rate_key = "a100_rupees_per_hour" if sku == "a100" else "a30_rupees_per_hour"
    rate = RATES_INR[rate_key]
    rupees = hours * rate
    return {
        "sku": sku,
        "forwards": forwards,
        "seconds_per_forward": seconds_per_forward,
        "hours": hours,
        "rupees_gst_inclusive": rupees,
        "rate": rate,
    }


def budget_check(study: str, rupees: float) -> dict[str, Any]:
    ceiling = BUDGET_CEILINGS[study]
    return {
        "study": study,
        "rupees": rupees,
        "ceiling": ceiling,
        "within_budget": rupees <= ceiling,
        "headroom": ceiling - rupees,
    }


def default_pilot_report() -> dict[str, Any]:
    """Disk-efficient planning numbers for handoff (not empirical GPU timings)."""
    # Retrospective strata subsample proposal
    n_extract = 120  # stratified across groups; not full 320×4 dump
    storage = estimate_storage(n_items=n_extract, n_layers=16)  # every-2nd layer
    s1_fwd = estimate_forwards_s1(n_items=n_extract)
    s1_cost = cost_rupees(s1_fwd["forwards"], seconds_per_forward=0.40, sku="a100")
    s2_fwd = estimate_forwards_s2(n_pairs=80, n_arms=8, n_layers_sites=6)
    s2_cost = cost_rupees(s2_fwd["forwards"], seconds_per_forward=0.45, sku="a100")
    s3_fwd = {"forwards": 0, "note": "mostly CPU on S1 cache; small causal confirm GPU"}
    return {
        "assumptions": {
            "seconds_per_forward_s1": 0.40,
            "seconds_per_forward_s2": 0.45,
            "sku": "a100",
            "rate_inr_per_hour_gst": RATES_INR["a100_rupees_per_hour"],
            "n_extract_items": n_extract,
            "layers_stored": 16,
            "sites": 5,
        },
        "storage": storage.__dict__,
        "s1": {**s1_fwd, **s1_cost, **budget_check("S1", s1_cost["rupees_gst_inclusive"])},
        "s2": {**s2_fwd, **s2_cost, **budget_check("S2", s2_cost["rupees_gst_inclusive"])},
        "s3": {
            **s3_fwd,
            **budget_check("S3", 80.0),
            "rupees_gst_inclusive_placeholder": 80.0,
            "note": "CPU-heavy; placeholder GPU causal confirm ≤ ₹80 within ₹400",
        },
        "mac_policy": "Do not download full activation dumps to Mac (disk critical).",
    }
