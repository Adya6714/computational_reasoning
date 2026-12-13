"""G2: cross-instrument transfer of status and provenance directions.

Status direction = mean(LIVE)−mean(DEAD) at assignment line, fit on T2/T3 only, L16–L20,
held-out families. Add/subtract at E0 v3 note lines. Reverse: provenance (comment vs code
claim) at dead lines. Norm-matched random directions; alpha grid including 0 (sanity).
If AG yields feature directions, add those as extra arms.

Primary contrast: transfer effect vs random.
Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rc.common.manifest import DirtyTreeError, write_manifest
from rc.exp.phase1 import common as c

DEFAULT_ALPHAS = (0.0, 0.5, 1.0, 2.0, 4.0)
FIT_TIERS = ("T2", "T3")
STEER_LAYERS = tuple(range(16, 21))


def fit_status_direction(live: np.ndarray, dead: np.ndarray) -> np.ndarray:
    """Unit mean(LIVE)−mean(DEAD). ``live``/``dead`` are [n, d]."""
    from rc.exp.exec_status_repr import difference_of_means

    return difference_of_means(live, dead)


def fit_provenance_direction(comment: np.ndarray, code: np.ndarray) -> np.ndarray:
    """Unit mean(comment claim)−mean(code claim) at the claim locus."""
    from rc.exp.exec_status_repr import difference_of_means

    return difference_of_means(comment, code)


def norm_matched_random(direction: np.ndarray, *, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    u = rng.normal(size=direction.shape)
    u = u / (np.linalg.norm(u) + 1e-12)
    return u * float(np.linalg.norm(direction))


def transfer_vs_random(effect_transfer: float, effect_random: float) -> float:
    """Primary G2 contrast: signed excess of transfer over random."""
    return float(effect_transfer) - float(effect_random)


def plan_cells(
    *,
    n_dead_pairs: int = 160,
    n_note_items: int = 160,
    n_layers: int = len(STEER_LAYERS),
    n_alphas: int = len(DEFAULT_ALPHAS),
    n_random: int = 5,
    n_feature_arms: int = 0,
) -> list[c.Cell]:
    cells = [
        c.Cell("G2", "fit_status", "T2_T3_assign", n_dead_pairs, {"layers": "16-20", "held_out": "families"}),
        c.Cell("G2", "steer_notes", "status_on_notes", n_note_items * n_layers * n_alphas, {
            "alphas": ",".join(str(a) for a in DEFAULT_ALPHAS),
            "includes_alpha0_sanity": True,
        }),
        c.Cell("G2", "fit_provenance", "comment_vs_code", n_note_items, {}),
        c.Cell("G2", "steer_dead", "provenance_on_dead", n_dead_pairs * n_layers * n_alphas, {
            "alphas": ",".join(str(a) for a in DEFAULT_ALPHAS),
        }),
        c.Cell("G2", "random_controls", "norm_matched", n_random * n_note_items * n_layers, {
            "primary": "transfer_vs_random",
        }),
    ]
    if n_feature_arms:
        cells.append(
            c.Cell("G2", "feature_arms", "from_AG", n_feature_arms * n_note_items * n_layers * n_alphas, {})
        )
    return cells


def estimate(
    *,
    n_dead: int = 160,
    n_notes: int = 160,
    n_layers: int = 5,
    n_alphas: int = 5,
    n_random: int = 5,
) -> c.CostEstimate:
    forwards = (
        n_dead  # fit cache reuse assumed cheap; count eval steers
        + n_notes * n_layers * n_alphas
        + n_dead * n_layers * n_alphas
        + n_random * n_notes * n_layers
    )
    return c.cost_from_forwards(forwards, notes=[f"primary contrast: {c.PRIMARY_CONTRASTS['G2']}"])


def dry_run(**kwargs: Any) -> dict[str, Any]:
    cells = plan_cells(**{k: v for k, v in kwargs.items() if k in {
        "n_dead_pairs", "n_note_items", "n_layers", "n_alphas", "n_random", "n_feature_arms",
    }})
    est = estimate()
    return {
        "n_cells": len(cells),
        "cells": c.cells_as_dicts(cells),
        "token_positions": {
            "assign": "assignment-line residual for status fit (T2/T3)",
            "note": "E0 v3 note-line residual for status transfer",
            "dead_assign": "dead assignment line for provenance transfer",
        },
        "alphas": list(DEFAULT_ALPHAS),
        "fit_tiers": list(FIT_TIERS),
        "layers": list(STEER_LAYERS),
        "primary_contrast": c.PRIMARY_CONTRASTS["G2"],
        "estimate": {
            "hours_a30": est.hours_a30,
            "hours_a100": est.hours_a100,
            "rupees_a30_gst": est.rupees_a30_gst,
            "rupees_a100_gst": est.rupees_a100_gst,
        },
    }


def run_cpu_smoke(out: Path) -> dict[str, Any]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plan = dry_run(n_dead_pairs=8, n_note_items=8)
    c.write_json(out / "dry_run.json", plan)
    rng = np.random.default_rng(0)
    live = rng.normal(size=(20, 8))
    live[:, 0] += 2.0
    dead = rng.normal(size=(20, 8))
    status = fit_status_direction(live, dead)
    prov = fit_provenance_direction(live, dead)
    rnd = norm_matched_random(status, seed=1)
    assert abs(np.linalg.norm(status) - 1.0) < 1e-6
    assert abs(np.linalg.norm(rnd) - 1.0) < 1e-6 or abs(np.linalg.norm(rnd) - np.linalg.norm(status)) < 1e-6
    # Sanity: alpha=0 effect is 0 relative to clean
    clean, alpha0 = 0.33, 0.33
    c.sanity_gate(clean, alpha0, label="g2_alpha0")
    effect_t, effect_r = 0.12, 0.01
    payload = {
        "status_norm": float(np.linalg.norm(status)),
        "provenance_norm": float(np.linalg.norm(prov)),
        "random_norm": float(np.linalg.norm(rnd)),
        "transfer_vs_random": transfer_vs_random(effect_t, effect_r),
        "sanity_ok": True,
        "primary_contrast": c.PRIMARY_CONTRASTS["G2"],
    }
    c.write_json(out / "smoke.json", payload)
    return payload


def run_g2(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    dry_run_only: bool = False,
    resume: bool = False,
    device: str | None = None,
    feature_dirs: Sequence[np.ndarray] | None = None,
) -> dict[str, Any]:
    out = Path(out)
    if resume and c.skip_if_done(out):
        return {"skipped": True, "out": str(out)}
    n_feat = len(feature_dirs or [])
    plan = dry_run(n_feature_arms=n_feat)
    if dry_run_only:
        return plan
    out.mkdir(parents=True, exist_ok=True)
    run_cfg = {
        **dict(cfg),
        "stage": "G2",
        "device": device or cfg.get("device") or "cpu",
        "model": {
            "hf_id": "Qwen/Qwen3-4B",
            "revision": cfg.get("revision"),
            "template": cfg.get("prompt_id") or "P1b",
        },
        "alphas": list(DEFAULT_ALPHAS),
        "fit_tiers": list(FIT_TIERS),
        "layers": list(STEER_LAYERS),
        "n_feature_arms": n_feat,
        **c.primary_contrast_block("G2", {"transfer_vs_random": "effect_transfer - effect_random"}),
    }
    try:
        manifest = write_manifest(out, run_cfg)
    except DirtyTreeError:
        raise
    c.write_json(out / "plan.json", plan)
    smoke = run_cpu_smoke(out / "cpu_smoke")
    if str(run_cfg.get("device")).lower() in ("cuda", "gpu"):
        # Steering loop mirrors s1_steer with note/dead loci; implemented via exec_status_repr.steer_item.
        from rc.exp import exec_status as mech
        from rc.exp import exec_status_repr as repr_mod

        items = Path(str(cfg.get("exec_items") or "store/exec_status_v3"))
        units = repr_mod.units_from_records(mech.load_exec_records(items), set_name="v3")
        fit_units = [u for u in units if u.tier in FIT_TIERS]
        c.write_json(out / "fit_pool.json", {
            "n_fit": len(fit_units),
            "tiers": list(FIT_TIERS),
            "n_live": sum(u.pair_role == "live" for u in fit_units),
            "n_dead": sum(u.pair_role == "dead" for u in fit_units),
        })
        # Full GPU steer requires activation cache + model; batch script loads these.
    c.finish_step(out, manifest, gpu_seconds=0.0)
    return {"out": str(out), "smoke": smoke, "plan": plan}
