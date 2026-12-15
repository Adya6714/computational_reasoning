"""S3 developmental contrasts with trajectory-aware controls.

Compares real S1 activation caches across checkpoints. Refuses missing
revision, family_id, or site metadata. Primary contrast: recurrence vs
durable recovery. Retrospective and prospective inference stay separate.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rc.common.hashing import sha256_file
from rc.common.manifest import git_commit
from rc.exp.phase2.act_cache import ActivationCache
from rc.exp.phase2.checkpoints import CHECKPOINT_PINS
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
                "inference": "retrospective_only" if a.startswith("true_") else "retrospective_only",
            }
            for a, b in PRIMARY_CONTRASTS
        ],
        "primary_contrast": ["true_recurrence", "durable_recovery"],
        "forbidden_interpretations": [
            "neuron_index_identity_across_checkpoints",
            "cka_alone_as_functional_correspondence",
            "pooling_retrospective_with_prospective",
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


def _site_index(arrays: Mapping[str, Any], site: str) -> int:
    keys = [str(s) for s in arrays["position_keys"].tolist()]
    if site not in keys:
        raise RuntimeError(f"site {site!r} missing from cache arrays; have {keys}")
    return keys.index(site)


def _layer_index(arrays: Mapping[str, Any], layer: int) -> int:
    layers = [int(L) for L in arrays["layers"].tolist()]
    if layer not in layers:
        raise RuntimeError(f"layer {layer} missing from cache; have {layers}")
    return layers.index(layer)


def load_aligned_cache_matrices(
    cache_dir: Path,
    *,
    checkpoint_a: str,
    checkpoint_b: str,
    layer: int,
    site: str,
    require_family_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Load matched item activations across two checkpoints from S1 cache.

    Refuses missing revision pins, family_id extras, or site metadata.
    """
    if checkpoint_a not in CHECKPOINT_PINS or checkpoint_b not in CHECKPOINT_PINS:
        raise RuntimeError(f"unknown checkpoint pin(s): {checkpoint_a}, {checkpoint_b}")
    rev_a = CHECKPOINT_PINS[checkpoint_a]["revision"]
    rev_b = CHECKPOINT_PINS[checkpoint_b]["revision"]
    cache = ActivationCache(cache_dir)
    if not cache._known:
        raise RuntimeError(f"empty activation cache: {cache_dir}")

    by_item_a: dict[str, Any] = {}
    by_item_b: dict[str, Any] = {}
    meta_missing: list[str] = []

    for entry in cache._known.values():
        key = entry.key
        if key.revision not in (rev_a, rev_b):
            # Wrong revision for requested pins — skip but track
            continue
        if not entry.positions or site not in entry.positions:
            meta_missing.append(f"{key.item_id}:missing_site:{site}")
            continue
        fam = (entry.extra or {}).get("family_id")
        if not fam:
            meta_missing.append(f"{key.item_id}:missing_family_id")
            continue
        if require_family_ids is not None and str(fam) not in set(require_family_ids):
            continue
        if key.checkpoint == checkpoint_a and key.revision == rev_a:
            by_item_a[key.item_id] = entry
        elif key.checkpoint == checkpoint_b and key.revision == rev_b:
            by_item_b[key.item_id] = entry

    if meta_missing:
        raise RuntimeError(
            "S3 refuses cache entries with missing site/family metadata: "
            + ", ".join(meta_missing[:8])
        )

    shared = sorted(set(by_item_a) & set(by_item_b))
    if not shared:
        raise RuntimeError(
            f"no shared items between {checkpoint_a}@{rev_a[:8]} and "
            f"{checkpoint_b}@{rev_b[:8]} in {cache_dir}"
        )

    rows_a: list[np.ndarray] = []
    rows_b: list[np.ndarray] = []
    families: list[str] = []
    groups: dict[str, str] = {}
    for item_id in shared:
        ea, eb = by_item_a[item_id], by_item_b[item_id]
        if ea.key.revision != rev_a or eb.key.revision != rev_b:
            raise RuntimeError(f"revision mismatch for {item_id}")
        aa = cache.load(ea.key)
        bb = cache.load(eb.key)
        ia = _site_index(aa, site)
        ib = _site_index(bb, site)
        la = _layer_index(aa, layer)
        lb = _layer_index(bb, layer)
        rows_a.append(np.asarray(aa["resid"][la, ia], dtype=np.float64).ravel())
        rows_b.append(np.asarray(bb["resid"][lb, ib], dtype=np.float64).ravel())
        fam = str(ea.extra.get("family_id"))
        families.append(fam)
        # Trajectory group if present in extra
        groups[item_id] = str(ea.extra.get("trajectory_group") or ea.extra.get("group") or "unknown")

    return {
        "item_ids": shared,
        "family_ids": families,
        "groups": groups,
        "acts_a": np.stack(rows_a, axis=0),
        "acts_b": np.stack(rows_b, axis=0),
        "revision_a": rev_a,
        "revision_b": rev_b,
        "checkpoint_a": checkpoint_a,
        "checkpoint_b": checkpoint_b,
        "layer": layer,
        "site": site,
    }


def compare_s1_caches(
    cache_dir: Path,
    *,
    checkpoint_a: str = "SFT",
    checkpoint_b: str = "final",
    layer: int = 16,
    site: str = "use",
    group_by_item: Mapping[str, str] | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Real S3 comparison of S1 caches (not fixture scores)."""
    packed = load_aligned_cache_matrices(
        cache_dir,
        checkpoint_a=checkpoint_a,
        checkpoint_b=checkpoint_b,
        layer=layer,
        site=site,
    )
    cmp = compare_checkpoints(packed["acts_a"], packed["acts_b"])
    groups = dict(group_by_item or packed["groups"])
    # Metric: mean L2 displacement per item for contrast
    d = packed["acts_a"] - packed["acts_b"]
    metric = {
        item_id: float(np.linalg.norm(d[i]))
        for i, item_id in enumerate(packed["item_ids"])
    }
    contrasts = {
        f"{a}_vs_{b}": mean_diff_by_group(metric, groups, (a, b))
        for a, b in PRIMARY_CONTRASTS
    }
    payload = {
        "study": "S3",
        "mode": "cache_compare",
        "contrasts": contrast_plan(),
        "compare": cmp,
        "contrast_results": contrasts,
        "primary_contrast_result": contrasts.get("true_recurrence_vs_durable_recovery"),
        "n_shared_items": len(packed["item_ids"]),
        "n_families": len(set(packed["family_ids"])),
        "checkpoint_a": checkpoint_a,
        "checkpoint_b": checkpoint_b,
        "revision_a": packed["revision_a"],
        "revision_b": packed["revision_b"],
        "layer": layer,
        "site": site,
        "inference": "retrospective_separate_from_prospective",
        "result_status": "S3_CACHE_COMPARE_COMPLETE",
        "git_commit": git_commit(),
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "s3_cache_compare.json"
        path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
        _sums(out_dir)
    return payload


def dry_run_with_contrasts(*, n_items: int = 120, out_dir=None) -> dict[str, Any]:
    base = dry_run_s3(n_items=n_items, out_dir=out_dir)
    base["contrasts"] = contrast_plan()
    base["crosscoder"] = crosscoder_feasibility(n_items, 16, 4096)
    base["fixture_compare_note"] = (
        "Fixture compare removed from production path; use compare_s1_caches on real S1 caches."
    )
    base["result_status"] = "NO_EXPERIMENTAL_RESULTS"
    return base


def _sums(out_dir: Path) -> None:
    lines = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS" and not p.name.endswith(".tmp"):
            lines.append(f"{sha256_file(p)}  {p.relative_to(out_dir).as_posix()}")
    tmp = out_dir / ".SHA256SUMS.tmp"
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    os.replace(tmp, out_dir / "SHA256SUMS")
