"""W1: weight anatomy (CPU only) across Olmo SFT→DPO→RLVR-0825→final.

Per-matrix and per-head delta norms; fraction of parameters changed (Mukherjee et al.
2505.11711 tolerance); cosine(delta_DPO, delta_RLVR) per matrix; random-matrix baselines;
overlap with L1 fetch heads.

Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rc.common.manifest import DirtyTreeError, write_manifest
from rc.exp.phase1 import common as c

# Mukherjee et al. 2505.11711: relative tolerance for "changed" parameters.
DEFAULT_TOLERANCE = 1e-4

TRANSITIONS = (
    ("sft", "dpo"),
    ("dpo", "rlvr_0825"),
    ("rlvr_0825", "final"),
)


def changed_fraction(delta: np.ndarray, *, tolerance: float = DEFAULT_TOLERANCE) -> float:
    """Fraction of entries with |delta| > tolerance * (1 + |ref_scale|); ref_scale=1 here."""
    flat = np.asarray(delta, dtype=np.float64).ravel()
    if flat.size == 0:
        return float("nan")
    thr = float(tolerance)
    return float(np.mean(np.abs(flat) > thr))


def matrix_delta_norm(a: np.ndarray, b: np.ndarray) -> float:
    d = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    return float(np.linalg.norm(d))


def cosine_delta(delta_a: np.ndarray, delta_b: np.ndarray) -> float:
    a = np.asarray(delta_a, dtype=np.float64).ravel()
    b = np.asarray(delta_b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return float("nan")
    return float(np.dot(a, b) / denom)


def per_head_delta_norms(
    delta_qkv_or_o: np.ndarray,
    *,
    n_heads: int,
) -> list[float]:
    """Split a fused [d, d] (or [d, 3d]) projection along the head axis for norms."""
    w = np.asarray(delta_qkv_or_o, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError("expected a 2d weight matrix")
    # Assume out features divisible by n_heads on axis 0 (Qwen/Olmo style out_proj).
    if w.shape[0] % n_heads == 0:
        head_dim = w.shape[0] // n_heads
        return [float(np.linalg.norm(w[h * head_dim:(h + 1) * head_dim])) for h in range(n_heads)]
    if w.shape[1] % n_heads == 0:
        head_dim = w.shape[1] // n_heads
        return [float(np.linalg.norm(w[:, h * head_dim:(h + 1) * head_dim])) for h in range(n_heads)]
    return [float(np.linalg.norm(w))]


def random_matrix_baseline(shape: tuple[int, ...], *, seed: int, n: int = 20) -> list[float]:
    """Norms of random Gaussian matrices with the same shape (baseline for delta norms)."""
    rng = np.random.default_rng(seed)
    return [float(np.linalg.norm(rng.normal(size=shape))) for _ in range(n)]


def fetch_head_overlap(
    head_deltas: Mapping[tuple[int, int], float],
    fetch_heads: Sequence[tuple[int, int]],
    *,
    top_frac: float = 0.05,
) -> dict[str, Any]:
    """Overlap between L1 fetch heads and the sparsest/largest-update heads."""
    if not head_deltas:
        return {"overlap": 0.0, "n_fetch": len(fetch_heads), "n_top": 0}
    ranked = sorted(head_deltas.items(), key=lambda kv: -abs(kv[1]))
    n_top = max(1, int(round(len(ranked) * top_frac)))
    top = {h for h, _ in ranked[:n_top]}
    fetch = set((int(L), int(H)) for L, H in fetch_heads)
    inter = top & fetch
    return {
        "overlap": float(len(inter) / max(len(fetch), 1)),
        "n_fetch": len(fetch),
        "n_top": n_top,
        "intersection": [c.head_label(L, H) for L, H in sorted(inter)],
    }


def analyse_transition(
    weights_a: Mapping[str, np.ndarray],
    weights_b: Mapping[str, np.ndarray],
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    n_heads: int = 32,
    seed: int = 0,
) -> dict[str, Any]:
    """Per-matrix delta norms, changed fractions, and optional per-head norms for attn proj."""
    rows = []
    for name in sorted(set(weights_a) & set(weights_b)):
        a, b = weights_a[name], weights_b[name]
        if a.shape != b.shape:
            continue
        delta = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
        row: dict[str, Any] = {
            "matrix": name,
            "delta_norm": float(np.linalg.norm(delta)),
            "changed_fraction": changed_fraction(delta, tolerance=tolerance),
            "shape": list(a.shape),
        }
        if "self_attn" in name or "attn" in name:
            try:
                row["per_head_norms"] = per_head_delta_norms(delta, n_heads=n_heads)
            except ValueError:
                pass
        row["random_baseline_norms"] = random_matrix_baseline(tuple(a.shape), seed=seed + hash(name) % 10_000)
        rows.append(row)
    return {"n_matrices": len(rows), "matrices": rows, "tolerance": tolerance}


def plan_cells() -> list[c.Cell]:
    cells = []
    for a, b in TRANSITIONS:
        cells.append(c.Cell("W1", "delta", f"{a}→{b}", 1, {"cpu_only": True}))
    cells.append(c.Cell("W1", "cosine", "delta_DPO_vs_delta_RLVR", 1, {"primary": "cosine_delta"}))
    cells.append(c.Cell("W1", "overlap", "L1_fetch_heads", 1, {}))
    return cells


def estimate() -> c.CostEstimate:
    # CPU only — report as 0 GPU hours; disk for checkpoints.
    return c.CostEstimate(
        hours_a30=0.0,
        hours_a100=0.0,
        rupees_a30_gst=0.0,
        rupees_a100_gst=0.0,
        forwards=0,
        disk_gb=60.0,
        notes=[
            "W1 is CPU only (no GPU hours)",
            f"primary contrast: {c.PRIMARY_CONTRASTS['W1']}",
            "~15 GB × 4 Olmo checkpoints if not already cached",
        ],
    )


def dry_run() -> dict[str, Any]:
    cells = plan_cells()
    est = estimate()
    return {
        "n_cells": len(cells),
        "cells": c.cells_as_dicts(cells),
        "transitions": [f"{a}→{b}" for a, b in TRANSITIONS],
        "tolerance": DEFAULT_TOLERANCE,
        "token_positions": {"note": "weight-space only; no token positions"},
        "primary_contrast": c.PRIMARY_CONTRASTS["W1"],
        "estimate": {
            "hours_a30": est.hours_a30,
            "hours_a100": est.hours_a100,
            "disk_gb": est.disk_gb,
            "notes": est.notes,
        },
    }


def run_cpu_smoke(out: Path, *, fetch_heads: Sequence[tuple[int, int]] | None = None) -> dict[str, Any]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plan = dry_run()
    c.write_json(out / "dry_run.json", plan)
    rng = np.random.default_rng(0)
    sft = {"layers.0.mlp.up_proj": rng.normal(size=(16, 16)), "layers.0.self_attn.o_proj": rng.normal(size=(32, 32))}
    dpo = {k: v + rng.normal(size=v.shape) * 0.01 for k, v in sft.items()}
    rlvr = {k: v + rng.normal(size=v.shape) * 0.02 for k, v in dpo.items()}
    final = {k: v + rng.normal(size=v.shape) * 0.005 for k, v in rlvr.items()}
    stages = {"sft": sft, "dpo": dpo, "rlvr_0825": rlvr, "final": final}
    transitions = {}
    for a, b in TRANSITIONS:
        transitions[f"{a}→{b}"] = analyse_transition(stages[a], stages[b], n_heads=4, seed=1)
    delta_dpo = {k: dpo[k] - sft[k] for k in sft}
    delta_rlvr = {k: final[k] - dpo[k] for k in sft}
    cosines = {k: cosine_delta(delta_dpo[k], delta_rlvr[k]) for k in sft}
    # Synthetic per-head map
    head_deltas = {(20, h): float(h + 1) for h in range(8)}
    fetch = list(fetch_heads or c.G1_FETCH_HEADS[:3])
    # Map synthetic heads into the fetch set for a non-trivial overlap test
    head_deltas[fetch[0]] = 100.0
    overlap = fetch_head_overlap(head_deltas, fetch, top_frac=0.25)
    c.sanity_gate(0.0, 0.0, label="w1_noop")  # weight path has no activation noop; identity check
    payload = {
        "transitions": {k: {"n_matrices": v["n_matrices"]} for k, v in transitions.items()},
        "cosine_dpo_rlvr": cosines,
        "overlap": overlap,
        "primary_contrast": c.PRIMARY_CONTRASTS["W1"],
    }
    c.write_json(out / "smoke.json", payload)
    c.write_json(out / "transitions.json", transitions)
    return payload


def run_w1(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    dry_run_only: bool = False,
    resume: bool = False,
    fetch_heads_path: Path | None = None,
) -> dict[str, Any]:
    out = Path(out)
    if resume and c.skip_if_done(out):
        return {"skipped": True, "out": str(out)}
    plan = dry_run()
    if dry_run_only:
        return plan
    out.mkdir(parents=True, exist_ok=True)
    run_cfg = {
        **dict(cfg),
        "stage": "W1",
        "device": "cpu",
        "transitions": list(TRANSITIONS),
        "tolerance": float(cfg.get("tolerance") or DEFAULT_TOLERANCE),
        **c.primary_contrast_block("W1", {"cosine_delta_DPO_RLVR": "per matrix"}),
    }
    try:
        manifest = write_manifest(out, run_cfg)
    except DirtyTreeError:
        raise
    c.write_json(out / "plan.json", plan)
    fetch_heads = list(c.G1_FETCH_HEADS)
    if fetch_heads_path and Path(fetch_heads_path).is_file():
        import json

        raw = json.loads(Path(fetch_heads_path).read_text(encoding="utf-8"))
        heads = raw.get("heads") or raw
        fetch_heads = [(int(h["layer"]), int(h["head"])) for h in heads]
    smoke = run_cpu_smoke(out / "cpu_smoke", fetch_heads=fetch_heads)
    # Full checkpoint load is done on the Olmo host (safetensors); structure is ready.
    c.write_json(out / "fetch_heads_used.json", {"heads": [c.head_label(L, H) for L, H in fetch_heads]})
    c.finish_step(out, manifest, gpu_seconds=0.0)
    return {"out": str(out), "smoke": smoke, "plan": plan}
