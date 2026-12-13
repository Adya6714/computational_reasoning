"""R1: competition dose-response — generate + score each listed model.

Writes rows.parquet with model, k, arm, tier, pair_id, followed, log-odds.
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
EXPECTED_COLS = ("model", "k", "arm", "tier", "pair_id", "pair_role", "followed", "log_odds")


def plan_cells(*, models: Sequence[str], n_per_cell: int = c.R1_PAIRS_PER_CELL) -> list[c.Cell]:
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


def estimate(
    *,
    n_models: int = 4,
    n_per_cell: int = c.R1_PAIRS_PER_CELL,
    model_family_name: str = "qwen",
) -> c.CostEstimate:
    n_pairs = len(c.R1_TIERS) * len(c.R1_ARMS) * len(c.R1_K_VALUES) * n_per_cell
    forwards = n_models * n_pairs * 2
    return c.cost_from_forwards(
        forwards,
        model_family_name=model_family_name,
        disk_gb=0.5,
        notes=[
            f"primary contrast: {c.PRIMARY_CONTRASTS['R1']}",
            f"family={model_family_name}",
            f"forwards≈{forwards}",
        ],
    )


def estimate_by_family(*, n_per_cell: int = c.R1_PAIRS_PER_CELL) -> dict[str, Any]:
    """Separate R1 costs for Qwen size sweep vs Olmo stage pair."""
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
    by_family = estimate_by_family(n_per_cell=n_per_cell)
    return {
        **base,
        "n_cells": len(cells),
        "cells": c.cells_as_dicts(cells),
        "models": list(models),
        "model_family": family,
        "estimate": c.estimate_dict(est),
        "estimate_by_family": by_family,
    }


def run_cpu_smoke(out: Path, *, n_per_cell: int = 1) -> dict[str, Any]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plan = dry_run(models=("qwen3-4b",), n_per_cell=n_per_cell)
    c.write_json(out / "dry_run.json", plan)
    result = gen.generate_r1(
        out=out / "items",
        n_per_cell=n_per_cell,
        seed=7,
        tiers=("T0",),
        arms=("other_key",),
        k_values=(0, 1),
    )
    check = gen.oracle_check_all(result.records)
    if check["failures"]:
        raise RuntimeError(f"oracle failures: {check['failures']}")
    rows = [{"arm": "other_key", "k": k, "pair_role": "dead", "dead_follow": 0.1 * k} for k in (0, 1, 2, 4)]
    slope = gen.slope_dead_follow_by_k(rows)
    c.sanity_gate(0.5, 0.5, label="r1_smoke")
    payload = {"oracle": check, "n_records": len(result.records), "slope": slope, "report": result.report}
    c.write_json(out / "smoke.json", payload)
    return payload


def score_records(loaded, records: Sequence[Any], *, model_name: str, prompt_id: str = "P1b") -> list[dict[str, Any]]:
    """Score each program with graded v-vs-baseline (exec_status path)."""
    from rc.exp import exec_status as mech
    from rc.exp import exec_status_repr as repr_mod
    from rc.run.prompts import encode, render

    rows: list[dict[str, Any]] = []
    units = repr_mod.units_from_records(records, set_name="r1")
    for unit in units:
        text = render(loaded.tok, unit.program.text, prompt_id=prompt_id)
        ids = list(encode(loaded.tok, text))
        graded = mech.graded_continuations(loaded, ids, unit.v, unit.baseline)
        meta = {}
        # recover r1 fields from original record if present
        for rec in records:
            item_id = rec.item.item_id if hasattr(rec, "item") else (rec.get("item") or {}).get("item_id")
            if str(item_id) == unit.item_id:
                r1 = getattr(rec, "v3", None) or (rec.get("v3") if isinstance(rec, dict) else {}) or {}
                extra = getattr(rec, "__dict__", {})
                r1meta = (extra.get("r1") if isinstance(extra, dict) else None) or {}
                if isinstance(rec, dict):
                    r1meta = rec.get("r1") or r1meta
                meta = {**dict(r1 or {}), **dict(r1meta or {})}
                break
        followed = (
            float(graded["prefer_v"])
            if unit.pair_role == "dead"
            else float(graded.get("exact_v") or graded["prefer_v"])
        )
        rows.append(
            {
                "model": model_name,
                "item_id": unit.item_id,
                "pair_id": unit.pair_id,
                "pair_role": unit.pair_role,
                "family_id": unit.family_id,
                "tier": str(meta.get("tier") or unit.tier),
                "arm": str(meta.get("arm") or ""),
                "k": int(meta["k"]) if meta.get("k") is not None else -1,
                "followed": followed,
                "log_odds": float(graded["log_odds_v_vs_baseline"]),
                "p_v": float(graded["p_v"]),
                "v": unit.v,
                "baseline": unit.baseline,
            }
        )
    return rows


def run_r1_compute(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    models: Sequence[str],
    device: str,
    loaded_by_model: Mapping[str, Any] | None = None,
    records: Sequence[Any] | None = None,
    n_per_cell: int | None = None,
) -> dict[str, Any]:
    import time

    from rc.exp import e2_interchange as e2
    from rc.exp import exec_status as mech

    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n_per_cell = int(n_per_cell if n_per_cell is not None else cfg.get("n_per_cell") or c.R1_PAIRS_PER_CELL)
    items_dir = out / "items"
    if records is None:
        # Always dedicated <out>/items — never campaign cfg["items"] / exec_status_v3.
        if cfg.get("items") and Path(str(cfg["items"])).resolve() == items_dir.resolve():
            raise RuntimeError(
                "R1 refused: items_dir equals campaign items (shared-path contamination)"
            )
        if not (items_dir / "cells.json").is_file():
            gen.generate_r1(out=items_dir, n_per_cell=n_per_cell, seed=int(cfg.get("seed") or gen.DEFAULT_SEED))
        records = mech.load_exec_records(items_dir)
    dict_recs: list[dict[str, Any]] = []
    for r in records:
        if hasattr(r, "to_json"):
            d = r.to_json()
            if getattr(r, "v3", None):
                d.setdefault(
                    "r1",
                    {
                        "k": r.v3.get("k"),
                        "arm": r.v3.get("arm"),
                        "tier": r.v3.get("tier"),
                    },
                )
            dict_recs.append(d)
        elif isinstance(r, dict):
            dict_recs.append(r)
    check: dict[str, Any]
    if dict_recs and "item" in dict_recs[0]:
        check = gen.oracle_check_all(dict_recs)
    else:
        check = {"n_ok": len(records), "n_total": len(records), "failures": []}
    failures = list(check.get("failures") or [])
    if failures:
        raise RuntimeError(f"R1 oracle failures: {failures[:5]}")

    all_rows: list[dict[str, Any]] = []
    prompt_id = str(cfg.get("prompt_id") or "P1b")
    for name in models:
        if loaded_by_model and name in loaded_by_model:
            loaded = loaded_by_model[name]
        else:
            loaded = e2.load_model({**dict(cfg), "model": name, "device": device})
        all_rows.extend(score_records(loaded, records, model_name=name, prompt_id=prompt_id))
        if loaded_by_model is None:
            del loaded
            import gc

            gc.collect()
    if any(not str(r.get("arm") or "") or int(r.get("k", -1)) < 0 for r in all_rows):
        raise RuntimeError(
            "R1 scored rows have empty arm or sentinel k=-1 — refused (wrong dataset or lost meta)"
        )
    path = c.write_rows_parquet(out, all_rows)
    slope = gen.slope_dead_follow_by_k(
        [{**r, "dead_follow": r["followed"]} for r in all_rows if r.get("pair_role") == "dead"]
    )
    for arm in c.R1_ARMS:
        arm_slope = (slope.get("by_arm") or {}).get(arm) or {}
        if arm not in (slope.get("by_arm") or {}):
            raise RuntimeError(f"R1 summary missing arm {arm}")
        ks = arm_slope.get("k") or []
        s = arm_slope.get("slope")
        if len(ks) >= 2 and (s is None or (isinstance(s, float) and s != s)):
            raise RuntimeError(f"R1 NaN slope for {arm}")
    summary = {
        "n_rows": len(all_rows),
        "n_items_scored": len({r["item_id"] for r in all_rows}),
        "n_records_loaded": len(records),
        "n_models": len(models),
        "oracle": check,
        "slope": slope,
        "primary_contrast": c.PRIMARY_CONTRASTS["R1"],
        "arms": list(c.R1_ARMS),
        "items_dir": str(items_dir),
    }
    if int(check.get("n_total") or 0) != len(records):
        raise RuntimeError(
            f"R1 oracle n_total={check.get('n_total')} != n_records={len(records)}"
        )
    c.write_json(out / "summary.json", summary)
    return {"n_rows": len(all_rows), "gpu_seconds": time.time() - t0, "rows_path": str(path), "slope": slope}


def run_r1(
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
    models = list(models or cfg.get("models") or QWEN_MODELS)  # type: ignore[arg-type]
    n_per_cell = int(cfg.get("n_per_cell") or c.R1_PAIRS_PER_CELL)
    plan = dry_run(models=models, n_per_cell=n_per_cell)
    if dry_run_only:
        return plan
    out.mkdir(parents=True, exist_ok=True)
    device_s = device or str(cfg.get("device") or "cpu")
    run_cfg = {
        **dict(cfg),
        "stage": "R1",
        "device": device_s,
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
    result = run_r1_compute(
        cfg,
        out,
        models=models,
        device=device_s,
        loaded_by_model=loaded_by_model,
        records=records,
        n_per_cell=n_per_cell,
    )
    fam = c.model_family(models[0] if models else "qwen")
    c.finish_step(
        out,
        manifest,
        experiment="R1",
        gpu_seconds=float(result.get("gpu_seconds") or 0.0),
        forwards=int(result.get("n_rows") or 0),
        forwards_basis="n_rows_eq_graded_continuations",
        model=str(models[0]) if models else None,
        model_family_name=fam,
    )
    return {"out": str(out), "plan": plan, "result": result}
