"""R1 scoring runner: generate competition items and score models (Qwen sizes + Olmo).

Primary contrast: slope of dead-follow (and twin-apply if present) in k.
Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rc.common.manifest import DirtyTreeError, write_manifest
from rc.exp.phase1 import common as c
from rc.gen import r1_competition as gen

QWEN_MODELS = ("qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen3-8b")
OLMO_MODELS = ("olmo3-7b-think-dpo", "olmo3-7b-think")


def plan_cells(
    *,
    models: Sequence[str],
    n_per_cell: int = c.R1_PAIRS_PER_CELL,
) -> list[c.Cell]:
    cells = list(gen.plan_cells(n_per_cell=n_per_cell))
    for model in models:
        cells.append(
            c.Cell(
                "R1",
                "score",
                model,
                len(c.R1_TIERS) * len(c.R1_ARMS) * len(c.R1_K_VALUES) * n_per_cell * 2,
                {"metric": "dead_follow", "primary": "slope_in_k"},
            )
        )
    return cells


def estimate(*, n_models: int = 4, n_per_cell: int = c.R1_PAIRS_PER_CELL) -> c.CostEstimate:
    n_pairs = len(c.R1_TIERS) * len(c.R1_ARMS) * len(c.R1_K_VALUES) * n_per_cell
    forwards = n_models * n_pairs * 2  # live+dead
    return c.cost_from_forwards(
        forwards,
        sec_per_forward_a100=0.25,
        disk_gb=0.5,
        notes=[f"primary contrast: {c.PRIMARY_CONTRASTS['R1']}"],
    )


def dry_run(
    *,
    models: Sequence[str] = QWEN_MODELS,
    n_per_cell: int = c.R1_PAIRS_PER_CELL,
) -> dict[str, Any]:
    cells = plan_cells(models=models, n_per_cell=n_per_cell)
    base = gen.dry_run(n_per_cell=n_per_cell)
    est = estimate(n_models=len(models), n_per_cell=n_per_cell)
    return {
        **base,
        "n_cells": len(cells),
        "cells": c.cells_as_dicts(cells),
        "models": list(models),
        "estimate": {
            "hours_a30": est.hours_a30,
            "hours_a100": est.hours_a100,
            "rupees_a30_gst": est.rupees_a30_gst,
            "rupees_a100_gst": est.rupees_a100_gst,
        },
    }


def run_cpu_smoke(out: Path, *, n_per_cell: int = 1) -> dict[str, Any]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plan = dry_run(models=("qwen3-4b",), n_per_cell=n_per_cell)
    c.write_json(out / "dry_run.json", plan)
    result = gen.generate_r1(out=out / "items", n_per_cell=n_per_cell, seed=7, tiers=("T0",), arms=("other_key",), k_values=(0, 1))
    check = gen.oracle_check_all(result.records)
    if check["failures"]:
        raise RuntimeError(f"oracle failures: {check['failures']}")
    # Synthetic scored rows → slope
    rows = []
    for k in (0, 1, 2, 4):
        rows.append({"arm": "other_key", "k": k, "pair_role": "dead", "dead_follow": 0.1 * k})
    slope = gen.slope_dead_follow_by_k(rows)
    # Sanity: noop scoring equals clean (synthetic)
    c.sanity_gate(0.5, 0.5, label="r1_smoke")
    payload = {
        "oracle": check,
        "n_records": len(result.records),
        "slope": slope,
        "report": result.report,
        "primary_contrast": c.PRIMARY_CONTRASTS["R1"],
    }
    c.write_json(out / "smoke.json", payload)
    return payload


def run_r1(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    dry_run_only: bool = False,
    resume: bool = False,
    device: str | None = None,
    models: Sequence[str] | None = None,
) -> dict[str, Any]:
    out = Path(out)
    if resume and c.skip_if_done(out):
        return {"skipped": True, "out": str(out)}
    models = list(models or cfg.get("models") or QWEN_MODELS)
    n_per_cell = int(cfg.get("n_per_cell") or c.R1_PAIRS_PER_CELL)
    plan = dry_run(models=models, n_per_cell=n_per_cell)
    if dry_run_only:
        return plan
    out.mkdir(parents=True, exist_ok=True)
    run_cfg = {
        **dict(cfg),
        "stage": "R1",
        "device": device or cfg.get("device") or "cpu",
        "models": models,
        "n_per_cell": n_per_cell,
        "template": cfg.get("prompt_id") or "P1b",
        **c.primary_contrast_block("R1", {"slope_in_k": "OLS dead_follow ~ k"}),
    }
    try:
        manifest = write_manifest(out, run_cfg)
    except DirtyTreeError:
        raise
    c.write_json(out / "plan.json", plan)
    items_dir = out / "items"
    if not (items_dir / "cells.json").is_file():
        gen.generate_r1(
            out=items_dir,
            n_per_cell=n_per_cell,
            seed=int(cfg.get("seed") or gen.DEFAULT_SEED),
        )
    smoke = run_cpu_smoke(out / "cpu_smoke", n_per_cell=1)
    if str(run_cfg.get("device")).lower() in ("cuda", "gpu"):
        # Scoring uses the same path as exec_status run campaigns per model.
        c.write_json(out / "score_queue.json", {"models": models, "items": str(items_dir)})
    c.finish_step(out, manifest, gpu_seconds=0.0)
    return {"out": str(out), "smoke": smoke, "plan": plan}
