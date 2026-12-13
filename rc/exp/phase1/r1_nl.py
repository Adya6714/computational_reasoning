"""R1 NL arm scoring (N2): same models/k as R1 on NL proactive / non-taking-effect items."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rc.common.manifest import DirtyTreeError, write_manifest
from rc.exp.phase1 import common as c
from rc.exp.phase1 import r1 as r1_mod
from rc.gen import r1_nl as gen

QWEN_MODELS = r1_mod.QWEN_MODELS
OLMO_MODELS = r1_mod.OLMO_MODELS


def plan_cells(*, models: Sequence[str], n_per_cell: int = c.R1_PAIRS_PER_CELL) -> list[c.Cell]:
    cells = list(gen.plan_cells(n_per_cell=n_per_cell))
    for model in models:
        cells.append(
            c.Cell(
                "R1nl",
                "score",
                model,
                len(c.R1_TIERS) * len(gen.NL_ARMS) * len(c.R1_K_VALUES) * n_per_cell * 2,
                {"metric": "dead_follow", "primary": "slope_in_k", "nl": True},
            )
        )
    return cells


def estimate(
    *,
    n_models: int = 4,
    n_per_cell: int = c.R1_PAIRS_PER_CELL,
    model_family_name: str = "qwen",
) -> c.CostEstimate:
    n_pairs = len(c.R1_TIERS) * len(gen.NL_ARMS) * len(c.R1_K_VALUES) * n_per_cell
    forwards = n_models * n_pairs * 2
    return c.cost_from_forwards(
        forwards,
        model_family_name=model_family_name,
        disk_gb=0.5,
        notes=[
            f"primary contrast: {c.PRIMARY_CONTRASTS['R1nl']}",
            f"family={model_family_name}",
            f"forwards≈{forwards}",
            f"calibrated from G1 {c.MEASURED_G1_MINUTES_A100:.0f} min / {c.MEASURED_G1_FORWARDS} fwd",
        ],
    )


def estimate_by_family(*, n_per_cell: int = c.R1_PAIRS_PER_CELL) -> dict[str, Any]:
    qwen = estimate(n_models=len(QWEN_MODELS), n_per_cell=n_per_cell, model_family_name="qwen")
    olmo = estimate(n_models=len(OLMO_MODELS), n_per_cell=n_per_cell, model_family_name="olmo")
    return {
        "qwen_sizes": {**c.estimate_dict(qwen), "models": list(QWEN_MODELS)},
        "olmo_stages": {**c.estimate_dict(olmo), "models": list(OLMO_MODELS)},
    }


def dry_run(*, models: Sequence[str] = QWEN_MODELS, n_per_cell: int = c.R1_PAIRS_PER_CELL) -> dict[str, Any]:
    cells = plan_cells(models=models, n_per_cell=n_per_cell)
    base = gen.dry_run(n_per_cell=n_per_cell)
    family = c.model_family(models[0] if models else "qwen")
    est = estimate(n_models=len(models), n_per_cell=n_per_cell, model_family_name=family)
    return {
        **base,
        "n_cells": len(cells),
        "cells": c.cells_as_dicts(cells),
        "models": list(models),
        "model_family": family,
        "estimate": c.estimate_dict(est),
        "estimate_by_family": estimate_by_family(n_per_cell=n_per_cell),
    }


def run_cpu_smoke(out: Path, *, n_per_cell: int = 1) -> dict[str, Any]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plan = dry_run(models=("qwen3-4b",), n_per_cell=n_per_cell)
    c.write_json(out / "dry_run.json", plan)
    result = gen.generate_r1_nl(
        out=out / "items",
        n_per_cell=n_per_cell,
        seed=11,
        tiers=("T0",),
        arms=("proactive_interference",),
        k_values=(0, 1),
    )
    rows = [
        {"arm": "proactive_interference", "k": k, "pair_role": "dead", "dead_follow": 0.05 * k}
        for k in (0, 1, 2, 4)
    ]
    slope = c.slope_in_k(
        [int(r["k"]) for r in rows],
        [float(r["dead_follow"]) for r in rows],
    )
    payload = {"n_records": len(result.records), "slope": slope, "report": result.report}
    c.write_json(out / "smoke.json", payload)
    c.write_rows_parquet(out, [{"model": "smoke", "k": 0, "arm": "proactive_interference", "followed": 0.0}])
    return payload


def run_r1nl(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    dry_run_only: bool = False,
    resume: bool = False,
    device: str | None = None,
    models: Sequence[str] | None = None,
    loaded_by_model: Mapping[str, Any] | None = None,
    records: Sequence[Any] | None = None,
) -> dict[str, Any]:
    out = Path(out)
    if resume and c.skip_if_done(out):
        return {"skipped": True, "out": str(out)}
    model_list = list(models or QWEN_MODELS)
    n_per_cell = int(cfg.get("n_per_cell") or c.R1_PAIRS_PER_CELL)
    plan = dry_run(models=model_list, n_per_cell=n_per_cell)
    if dry_run_only:
        return plan
    out.mkdir(parents=True, exist_ok=True)
    device_s = device or str(cfg.get("device") or "cpu")
    run_cfg = {
        **dict(cfg),
        "stage": "R1nl",
        "device": device_s,
        "models": model_list,
        "arms": list(gen.NL_ARMS),
        **c.primary_contrast_block("R1nl"),
    }
    try:
        manifest = write_manifest(out, run_cfg)
    except DirtyTreeError:
        raise
    c.write_json(out / "plan.json", plan)
    items_dir = Path(str(cfg.get("items") or out / "items"))
    if records is None:
        if not (items_dir / "items.jsonl.zst").is_file() and not list(items_dir.glob("*.jsonl*")):
            gen.generate_r1_nl(out=items_dir, n_per_cell=n_per_cell, seed=int(cfg.get("seed") or gen.DEFAULT_SEED))
        from rc.exp import exec_status as mech

        records = mech.load_exec_records(items_dir)
    result = r1_mod.run_r1_compute(
        cfg, out, models=model_list, device=device_s, loaded_by_model=loaded_by_model, records=records,
    )
    # rewrite summary primary contrast for NL
    summary_path = out / "summary.json"
    if summary_path.is_file():
        import json

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["primary_contrast"] = c.PRIMARY_CONTRASTS["R1nl"]
        summary["nl_arms"] = list(gen.NL_ARMS)
        c.write_json(summary_path, summary)
    fam = c.model_family(model_list[0] if model_list else "qwen")
    c.finish_step(
        out,
        manifest,
        experiment="R1nl",
        gpu_seconds=float(result.get("gpu_seconds") or 0.0),
        forwards=int(result.get("n_rows") or 0),
        forwards_basis="n_rows_eq_graded_continuations",
        model=str(model_list[0]) if model_list else None,
        model_family_name=fam,
    )
    return {"out": str(out), "plan": plan, "result": result}
