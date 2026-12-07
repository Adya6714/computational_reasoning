"""Developmental comparison across Olmo Think stage checkpoints (SFT -> DPO -> RLVR).

Per checkpoint: E0 competence rates, E1 probe accuracy, E2 triad labels. The ordering test asks
whether readability (E1) rises before causal use (E2), with family-bootstrap confidence intervals.
All labels and grades come from program execution and frozen probe / triad rules; never from an LLM.

Descriptive only: the Think stages are not a randomized training experiment (design S9.8 / C2).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from rc.analysis.stats import family_bootstrap

# Public post-training order for allenai/Olmo-3-7B-Think-* (HF collection, verified 2026-12-08).
CHECKPOINTS: tuple[str, ...] = ("sft", "dpo", "rlvr")
MODEL_NAMES: dict[str, str] = {
    "sft": "olmo3-7b-think-sft",
    "dpo": "olmo3-7b-think-dpo",
    "rlvr": "olmo3-7b-think",
}
HF_IDS: dict[str, str] = {
    "sft": "allenai/Olmo-3-7B-Think-SFT",
    "dpo": "allenai/Olmo-3-7B-Think-DPO",
    "rlvr": "allenai/Olmo-3-7B-Think",
}

# JarvisLabs A100 40GB on-demand (design budget table, 6 Dec 2026).
RUPEES_PER_HOUR = 84.0
GST = 0.18


def map_site_layer(
    source_layer: int | None,
    source_n_layers: int,
    target_n_layers: int,
    *,
    fallback_relative_depth: float = 0.5,
) -> dict[str, Any]:
    """Map a site by relative depth ``layer / num_layers`` into ``target_n_layers``.

    When ``source_layer`` is None (G1 not frozen), uses ``fallback_relative_depth``.
    Returns the relative depth, the integer target layer, and whether the fallback was used.
    """
    if source_n_layers <= 0 or target_n_layers <= 0:
        raise ValueError("layer counts must be positive")
    if source_layer is None:
        used_fallback = True
        depth = float(fallback_relative_depth)
    else:
        used_fallback = False
        if not 0 <= source_layer < source_n_layers:
            raise ValueError(f"source_layer {source_layer} outside 0..{source_n_layers - 1}")
        depth = source_layer / float(source_n_layers)
    layer = int(round(depth * target_n_layers))
    layer = max(0, min(target_n_layers - 1, layer))
    return dict(
        relative_depth=depth,
        target_layer=layer,
        source_layer=source_layer,
        source_n_layers=source_n_layers,
        target_n_layers=target_n_layers,
        used_fallback=used_fallback,
    )


def local_sweep(center: int, n_layers: int, offsets: Sequence[int] = (-2, -1, 0, 1, 2)) -> list[int]:
    """Clamped unique layers around ``center`` in ascending order."""
    if n_layers <= 0:
        raise ValueError("n_layers must be positive")
    if not 0 <= center < n_layers:
        raise ValueError(f"center {center} outside 0..{n_layers - 1}")
    layers = sorted({max(0, min(n_layers - 1, center + int(o))) for o in offsets})
    return layers


def e0_rates_by_checkpoint(
    rows: Sequence[Mapping[str, Any]],
    *,
    checkpoint_key: str = "checkpoint",
) -> dict[str, dict[str, Any]]:
    """Aggregate E0 rates per checkpoint from execution-graded rows.

    Each row needs ``checkpoint`` in CHECKPOINTS and numeric fields among:
    ``clean_correct``, ``persist``, ``justified_update``, ``other_integer``, ``format_failure``,
    with ``attempted`` (default 1). Rates are attempted-weighted means.
    """
    out: dict[str, dict[str, Any]] = {}
    for ck in CHECKPOINTS:
        sel = [r for r in rows if r.get(checkpoint_key) == ck]
        attempted = float(sum(float(r.get("attempted", 1)) for r in sel))
        def rate(field: str) -> float | None:
            if not sel or attempted <= 0:
                return None
            return float(sum(float(r.get(field, 0)) for r in sel) / attempted)

        out[ck] = dict(
            n_rows=len(sel),
            attempted=attempted,
            clean_acc=rate("clean_correct"),
            persist_rate=rate("persist"),
            justified_update_rate=rate("justified_update"),
            other_integer_rate=rate("other_integer"),
            format_failure_rate=rate("format_failure"),
        )
    return out


def e1_accuracy_by_checkpoint(
    rows: Sequence[Mapping[str, Any]],
    *,
    checkpoint_key: str = "checkpoint",
    accuracy_key: str = "accuracy",
    family_key: str = "family",
    n_boot: int = 4000,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """Per-checkpoint E1 probe accuracy with a family-bootstrap interval."""
    out: dict[str, dict[str, Any]] = {}
    for ck in CHECKPOINTS:
        sel = [r for r in rows if r.get(checkpoint_key) == ck]
        if not sel:
            out[ck] = dict(estimate=None, lo=None, hi=None, n_families=0, n_items=0, interval_ok=False)
            continue
        values = [float(r[accuracy_key]) for r in sel]
        families = [r[family_key] for r in sel]
        out[ck] = family_bootstrap(values, families, n_boot=n_boot, seed=seed, weighting="family")
    return out


def e2_labels_by_checkpoint(
    rows: Sequence[Mapping[str, Any]],
    *,
    checkpoint_key: str = "checkpoint",
    label_key: str = "label",
    family_key: str = "family",
) -> dict[str, dict[str, Any]]:
    """Per-checkpoint E2 triad label shares (execution-graded labels only)."""
    from collections import Counter

    out: dict[str, dict[str, Any]] = {}
    for ck in CHECKPOINTS:
        sel = [r for r in rows if r.get(checkpoint_key) == ck]
        labels = [str(r[label_key]) for r in sel]
        counts = Counter(labels)
        n = len(labels)
        shares = {k: (counts[k] / n if n else None) for k in ("value", "instruction", "binding", "none", "unmatched")}
        families = sorted({str(r[family_key]) for r in sel})
        out[ck] = dict(n_triads=n, n_families=len(families), counts=dict(counts), shares=shares)
    return out


def _first_above(
    series: Sequence[float | None],
    threshold: float,
) -> int | None:
    """Index of the first non-None value strictly above ``threshold``, else None."""
    for i, v in enumerate(series):
        if v is not None and v > threshold:
            return i
    return None


def readability_before_use(
    e1_by_family: Mapping[str, Mapping[str, float]],
    e2_by_family: Mapping[str, Mapping[str, float]],
    *,
    e1_threshold: float = 0.5,
    e2_threshold: float = 0.25,
    n_boot: int = 4000,
    seed: int = 0,
) -> dict[str, Any]:
    """Ordering test: does E1 readability exceed its threshold before E2 causal use?

    ``e1_by_family`` / ``e2_by_family`` map family_id -> {checkpoint: score} for each of CHECKPOINTS.
    Per family, ``lag = first_e2_index - first_e1_index`` (positive => readability first).
    Families where either threshold is never crossed are dropped from the lag estimate and counted
    in ``n_inconclusive``. Returns the family-mean lag with a family bootstrap CI, plus the share of
    families with lag >= 0 among those with both crossings.
    """
    lags: list[float] = []
    families: list[str] = []
    n_read_only = n_use_only = n_neither = n_both = 0
    for fam, e1_map in e1_by_family.items():
        e2_map = e2_by_family.get(fam)
        if e2_map is None:
            continue
        e1_series = [e1_map.get(ck) for ck in CHECKPOINTS]
        e2_series = [e2_map.get(ck) for ck in CHECKPOINTS]
        i_read = _first_above(e1_series, e1_threshold)
        i_use = _first_above(e2_series, e2_threshold)
        if i_read is None and i_use is None:
            n_neither += 1
            continue
        if i_read is None:
            n_use_only += 1
            continue
        if i_use is None:
            n_read_only += 1
            continue
        n_both += 1
        lags.append(float(i_use - i_read))
        families.append(str(fam))

    if not lags:
        return dict(
            estimate=None, lo=None, hi=None, interval_ok=False, n_families=0,
            n_both=n_both, n_read_only=n_read_only, n_use_only=n_use_only, n_neither=n_neither,
            share_readability_first=None, e1_threshold=e1_threshold, e2_threshold=e2_threshold,
            checkpoints=list(CHECKPOINTS),
        )

    boot = family_bootstrap(lags, families, n_boot=n_boot, seed=seed, weighting="item")
    share = float(np.mean(np.asarray(lags) >= 0))
    return dict(
        **boot,
        n_both=n_both,
        n_read_only=n_read_only,
        n_use_only=n_use_only,
        n_neither=n_neither,
        share_readability_first=share,
        e1_threshold=e1_threshold,
        e2_threshold=e2_threshold,
        checkpoints=list(CHECKPOINTS),
    )


def dry_run_cost(
    *,
    e0_hours_per_checkpoint: float = 2.5,
    e2_hours: float = 3.5,
    e2_replay_hours: float = 4.0,
    n_e0_checkpoints: int = 3,
    rupees_per_hour: float = RUPEES_PER_HOUR,
    gst: float = GST,
) -> dict[str, Any]:
    """CPU-side cost estimate for the Olmo developmental campaign (no model load)."""
    e0_hours = e0_hours_per_checkpoint * n_e0_checkpoints
    hours = e0_hours + e2_hours + e2_replay_hours
    before = hours * rupees_per_hour
    with_gst = before * (1.0 + gst)
    return dict(
        e0_hours=e0_hours,
        e2_hours=e2_hours,
        e2_replay_hours=e2_replay_hours,
        total_hours=hours,
        rupees_before_gst=before,
        rupees_with_gst=with_gst,
        rupees_per_hour=rupees_per_hour,
        gst=gst,
        gpu="A100-40GB",
        note="estimates; replace with measured S6.1 / Olmo timings before spend",
    )
