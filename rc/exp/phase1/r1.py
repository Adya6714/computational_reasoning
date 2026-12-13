"""R1: competition dose-response — generate + score each listed model.

Writes rows.parquet with model, k, arm, tier, pair_id, followed, log-odds.
Must not import torch at module top level; must never import rc.grading.
"""

from __future__ import annotations

import math
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rc.common.manifest import DirtyTreeError, write_manifest
from rc.exp.phase1 import common as c
from rc.gen import r1_competition as gen

QWEN_MODELS = ("qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "qwen3-8b")
OLMO_MODELS = ("olmo3-7b-think-dpo", "olmo3-7b-think")
EXPECTED_COLS = ("model", "k", "arm", "tier", "pair_id", "pair_role", "followed", "log_odds")


class R1ScoringError(RuntimeError):
    """Invalid graded scores (nonfinite preference / log-odds / p_v)."""


def require_finite(name: str, value: Any, *, context: str = "") -> float:
    """Cast to float and reject nonfinite values. Never treat NaN as falsy for fallbacks."""
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise R1ScoringError(f"non-numeric {name}{context}: {value!r}") from exc
    if not math.isfinite(out):
        raise R1ScoringError(f"non-finite {name}{context}: {value!r}")
    return out


def prefer_v_from_log_odds(log_odds: float) -> float:
    """Canonical teacher-forced preference: ``float(log_odds > 0.0)``."""
    lo = require_finite("log_odds", log_odds)
    return float(lo > 0.0)


def extract_preference_scores(
    graded: Mapping[str, Any],
    *,
    item_id: str = "",
    pair_role: str = "",
) -> dict[str, Any]:
    """Extract teacher-forced preference scores; never use numeric truthiness fallbacks.

    ``followed`` is always ``prefer_v`` (both live and dead). ``exact_v`` is reported
    separately and may be NaN when generation is disabled — it is never used as a
    silent fallback for preference.
    """
    ctx = f" item={item_id} role={pair_role}"
    log_odds = require_finite("log_odds_v_vs_baseline", graded["log_odds_v_vs_baseline"], context=ctx)
    p_v = require_finite("p_v", graded["p_v"], context=ctx)
    prefer_raw = graded.get("prefer_v")
    if prefer_raw is None:
        prefer = prefer_v_from_log_odds(log_odds)
    else:
        prefer = require_finite("prefer_v", prefer_raw, context=ctx)
        # Consistency with definition (allow only 0/1).
        expected = prefer_v_from_log_odds(log_odds)
        if prefer not in (0.0, 1.0):
            raise R1ScoringError(f"prefer_v not in {{0,1}}{ctx}: {prefer}")
        if prefer != expected:
            raise R1ScoringError(
                f"prefer_v={prefer} != float(log_odds>0)={expected}{ctx} log_odds={log_odds}"
            )
    exact_raw = graded.get("exact_v", float("nan"))
    try:
        exact = float(exact_raw)
    except (TypeError, ValueError):
        exact = float("nan")
    exact_available = math.isfinite(exact)
    return {
        "followed": prefer,  # teacher-forced preference for both roles
        "prefer_v": prefer,
        "exact_v": exact,
        "exact_v_available": exact_available,
        "log_odds": log_odds,
        "p_v": p_v,
        "followed_metric": "prefer_v",
        "exact_metric_note": (
            "exact_v available" if exact_available else "exact_v unavailable (gen_value=None); not used for followed"
        ),
    }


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
    """Score each program with graded v-vs-baseline (exec_status path).

    ``followed`` is always teacher-forced ``prefer_v`` for both live and dead rows.
    ``exact_v`` is stored separately and may be NaN when generation is disabled.
    """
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
        scores = extract_preference_scores(
            graded, item_id=str(unit.item_id), pair_role=str(unit.pair_role)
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
                "followed": scores["followed"],
                "prefer_v": scores["prefer_v"],
                "exact_v": scores["exact_v"],
                "exact_v_available": scores["exact_v_available"],
                "followed_metric": scores["followed_metric"],
                "log_odds": scores["log_odds"],
                "p_v": scores["p_v"],
                "v": unit.v,
                "baseline": unit.baseline,
            }
        )
    return rows


def recover_followed_from_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    verify_dead: bool = True,
    atol: float = 0.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Offline reconstruction: ``followed = float(log_odds > 0)``; verify dead rows match.

    Does **not** claim exact generation accuracy. Rejects nonfinite log_odds / p_v.
    """
    recovered: list[dict[str, Any]] = []
    n_dead_checked = 0
    n_live_fixed = 0
    n_dead_mismatch = 0
    for row in rows:
        r = dict(row)
        lo = require_finite("log_odds", r.get("log_odds"), context=f" item={r.get('item_id')}")
        if "p_v" in r and r["p_v"] is not None:
            require_finite("p_v", r["p_v"], context=f" item={r.get('item_id')}")
        new_followed = prefer_v_from_log_odds(lo)
        old = r.get("followed")
        role = str(r.get("pair_role") or "")
        if role == "dead" and verify_dead and old is not None:
            try:
                old_f = float(old)
            except (TypeError, ValueError):
                old_f = float("nan")
            if math.isfinite(old_f):
                n_dead_checked += 1
                if abs(old_f - new_followed) > atol:
                    n_dead_mismatch += 1
                    raise R1ScoringError(
                        f"dead-row recovery mismatch item={r.get('item_id')}: "
                        f"stored_followed={old_f} reconstructed={new_followed} log_odds={lo}"
                    )
            else:
                n_live_fixed += 1  # treat nonfinite dead as needing fix (should be rare)
        elif role == "live":
            try:
                old_f = float(old) if old is not None else float("nan")
            except (TypeError, ValueError):
                old_f = float("nan")
            if not math.isfinite(old_f) or abs(old_f - new_followed) > atol:
                n_live_fixed += 1
        r["followed_original"] = old
        r["followed"] = new_followed
        r["prefer_v"] = new_followed
        r["followed_metric"] = "prefer_v_from_log_odds"
        r["exact_v_available"] = False
        r["recovery_note"] = (
            "followed reconstructed as float(log_odds>0); not exact generation accuracy"
        )
        recovered.append(r)
    audit = {
        "n_rows": len(recovered),
        "n_dead_checked": n_dead_checked,
        "n_dead_mismatch": n_dead_mismatch,
        "n_live_or_nonfinite_fixed": n_live_fixed,
        "followed_metric": "prefer_v_from_log_odds",
        "exact_generation_claimed": False,
    }
    return recovered, audit


def recover_r1_parquet(
    src: Path,
    out: Path,
    *,
    verify_dead: bool = True,
) -> dict[str, Any]:
    """CPU-only recovery: read existing R1 rows.parquet into a NEW out dir.

    Preserves the source tree untouched. Regenerates summary, provenance, checksums.
    """
    import pandas as pd

    src = Path(src)
    out = Path(out)
    if src.resolve() == out.resolve():
        raise R1ScoringError("refuse to recover in-place; pass a distinct --out directory")
    src_rows = src / "rows.parquet" if src.is_dir() else src
    if not src_rows.is_file():
        raise R1ScoringError(f"missing source rows.parquet: {src_rows}")
    if out.exists() and any(out.iterdir()):
        raise R1ScoringError(f"refuse to overwrite non-empty out={out}")
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.read_parquet(src_rows)
    raw_rows = frame.to_dict("records")
    recovered, audit = recover_followed_from_rows(raw_rows, verify_dead=verify_dead)
    path = c.write_rows_parquet(out, recovered)
    # Copy useful provenance from source when present (read-only).
    for name in ("plan.json", "items"):
        src_p = (src if src.is_dir() else src.parent) / name
        if src_p.is_file():
            shutil.copy2(src_p, out / name)
        elif src_p.is_dir():
            shutil.copytree(src_p, out / "items", dirs_exist_ok=True)
    slope = gen.slope_dead_follow_by_k(
        [{**r, "dead_follow": r["followed"]} for r in recovered if r.get("pair_role") == "dead"]
    )
    summary = {
        "n_rows": len(recovered),
        "n_items_scored": len({str(r["item_id"]) for r in recovered}),
        "n_models": len({str(r.get("model") or "") for r in recovered}),
        "slope": slope,
        "primary_contrast": c.PRIMARY_CONTRASTS["R1"],
        "arms": list(c.R1_ARMS),
        "recovery": audit,
        "source_rows": str(src_rows),
        "followed_metric": "prefer_v_from_log_odds",
        "exact_generation_claimed": False,
        "note": "CPU recovery of teacher-forced prefer_v from log_odds; originals preserved at source",
    }
    c.write_json(out / "summary.json", summary)
    c.write_json(out / "recovery_audit.json", audit)
    run_cfg = {
        "stage": "R1_recover",
        "device": "cpu",
        "source_rows": str(src_rows),
        "followed_metric": "prefer_v_from_log_odds",
        "exact_generation_claimed": False,
    }
    manifest = write_manifest(out, run_cfg)
    c.finish_step(
        out,
        manifest,
        experiment="R1",
        gpu_seconds=0.0,
        forwards=0,
        forwards_basis="offline_recovery_no_forwards",
        model_family_name="qwen",
    )
    return {"out": str(out), "rows_path": str(path), "audit": audit, "summary": summary}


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
    for r in all_rows:
        require_finite("followed", r["followed"], context=f" item={r.get('item_id')}")
        require_finite("log_odds", r["log_odds"], context=f" item={r.get('item_id')}")
        require_finite("p_v", r["p_v"], context=f" item={r.get('item_id')}")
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
