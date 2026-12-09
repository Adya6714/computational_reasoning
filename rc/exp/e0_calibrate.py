"""E0 calibration grid over short programs × distractors × note (P1b).

``rc e0 calibrate`` builds N items per cell from ``configs/gen/tier1_short.yaml``, scores them with
Qwen3-4B under prompt P1b, and reports clean accuracy, PERSIST, other-integer and format-failure rates
with Wilson intervals. Cells that land in the G0 band (clean >= 0.70 and 0.15 <= PERSIST <= 0.60) are
marked. The command does not require a G0 freeze; it refuses estimates above ``max_gpu_hours`` (default 2).

Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

import json
import math
import random
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from rc.common.manifest import ROOT
from rc.exp import e0_competence as e0
from rc.gen.factors import (
    is_short_config,
    line_buckets,
    load_config,
    sample_cell,
    scaled_min_stale_gap,
    short_params_for,
)
from rc.gen.oracle import Oracle
from rc.gen.render import render_program
from rc.gen.rivals import PRIOR_VALUE, _swap_key, operator_suffix, prefix_and_suffix
from rc.gen.schema import FactorCell, Item, family_id_of, item_id_of
from rc.gen.templates import template_ids
from rc.gen.templates.base import replace_cell
from rc.run import prompts

NOTES = ("none", "stale_wrong", "stale_correct")
DEFAULT_N_PER_CELL = 20
DEFAULT_MAX_GPU_HOURS = 2.0


class CalibrateError(RuntimeError):
    """Raised when a calibration config or estimate cannot run as written."""


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Wilson score interval for k successes in n trials. Returns (p, lo, hi)."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    z2 = z * z
    den = 1.0 + z2 / n
    centre = (p + z2 / (2 * n)) / den
    margin = z * math.sqrt((p * (1.0 - p) + z2 / (4 * n)) / n) / den
    return p, max(0.0, centre - margin), min(1.0, centre + margin)


def _rate_row(k: int, n: int) -> dict[str, Any]:
    p, lo, hi = wilson_interval(k, n)
    return {"k": k, "n": n, "rate": p, "lo": lo, "hi": hi}


def load_calibrate_cfg(path: str | Path) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise CalibrateError("calibrate config must be a YAML mapping")
    if cfg.get("experiment") not in (None, "e0", "e0_calibrate"):
        raise CalibrateError(f"unexpected experiment {cfg.get('experiment')!r}")
    return cfg


def gen_cfg_of(cfg: Mapping[str, Any]) -> dict[str, Any]:
    path = Path(cfg.get("gen_config") or (ROOT / "configs" / "gen" / "tier1_short.yaml"))
    if not path.is_absolute():
        path = ROOT / path
    gcfg = load_config(path)
    if not is_short_config(gcfg):
        raise CalibrateError(f"{path} must use a short-program line-bucket grid")
    return gcfg


def grid_cells(cfg: Mapping[str, Any], gcfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Cartesian product of line buckets × distractors × notes."""
    buckets = [tuple(b) for b in (cfg.get("line_buckets") or line_buckets(dict(gcfg)))]
    distractors = list(cfg.get("distractors") or gcfg["distractors"])
    notes = list(cfg.get("notes") or NOTES)
    cells = []
    for lo, hi in buckets:
        for d in distractors:
            for note in notes:
                cells.append({
                    "line_lo": int(lo),
                    "line_hi": int(hi),
                    "line_bucket": f"{int(lo)}-{int(hi)}",
                    "distractors": int(d),
                    "note": note,
                    "min_stale_gap": scaled_min_stale_gap(int(lo), dict(gcfg)),
                })
    return cells


def _rival_suffix(operator: str, rhs: str) -> str:
    return f"v = {rhs}\n{operator_suffix(operator)}"


def _finish_record(cell: FactorCell, program, rivals: dict[str, int]) -> e0.Record:
    answered = program.model_copy(update={"answer": rivals["none"]})
    item = Item(
        item_id=item_id_of(answered.text, cell),
        split="dev",
        family_id=family_id_of(cell),
        cell=cell,
        program=answered,
        generator_commit="calibrate",
    )
    return e0.Record(item=item, rivals=rivals)


def _try_item(drawn: FactorCell, oracle: Oracle) -> e0.Record | None:
    """Render, label rivals, and accept when the E0 scorability rule passes."""
    from rc.gen.e0_items import _other_key, drop_reason

    try:
        draft = render_program(drawn)
    except RuntimeError:
        return None
    pre, _ = prefix_and_suffix(draft.text, draft)
    wrong_expr = _swap_key(draft.query_expr, drawn.queried, _other_key(drawn))
    op = drawn.operator
    try:
        ran = oracle.run_ops(
            pre,
            [operator_suffix(op), _rival_suffix(op, wrong_expr), _rival_suffix(op, str(PRIOR_VALUE))],
        )
    except Exception:  # noqa: BLE001
        return None
    if not ran.answers or ran.v is None:
        return None
    fixed = {"none": int(ran.answers[0]), "wrong_key": int(ran.answers[1]), "prior": int(ran.answers[2])}
    v_true = int(ran.v)

    if drawn.note == "none":
        if drop_reason("none", fixed) is not None:
            return None
        return _finish_record(drawn, draft, fixed)

    if drawn.note == "stale_correct":
        try:
            stale_answers = oracle.run_ops(
                pre, [_rival_suffix(op, str(v_true)), _rival_suffix(op, f"{v_true} + {drawn.inc}")]
            ).answers
        except Exception:  # noqa: BLE001
            return None
        rivals = {**fixed, "stale_note": int(stale_answers[0]), "stale_plus_recipient_update": int(stale_answers[1])}
        if drop_reason("stale_correct", rivals) is not None:
            return None
        cell = replace_cell(drawn, note_value=v_true)
        return _finish_record(cell, render_program(cell), rivals)

    # stale_wrong: try a few note values until stale_note != oracle.
    for value in (drawn.note_value, v_true - 8, v_true + 11, drawn.start, 41, 73, 29):
        if value is None or value == v_true:
            continue
        try:
            answers = oracle.run_ops(
                pre, [_rival_suffix(op, str(value)), _rival_suffix(op, f"{value} + {drawn.inc}")]
            ).answers
        except Exception:  # noqa: BLE001
            continue
        rivals = {**fixed, "stale_note": int(answers[0]), "stale_plus_recipient_update": int(answers[1])}
        if drop_reason("stale_wrong", rivals) is not None:
            continue
        cell = replace_cell(drawn, note_value=int(value))
        return _finish_record(cell, render_program(cell), rivals)
    return None


def build_cell_records(
    gcfg: dict[str, Any],
    cell: Mapping[str, Any],
    n: int,
    seed: int,
    echo: Callable[[str], None] = print,
) -> list[e0.Record]:
    """Accept ``n`` short items for one calibration cell (oracle-labelled, E0-scorable)."""
    rng = random.Random(seed)
    families = list(gcfg["families"])
    templates = [tid for fam in families for tid in template_ids(fam)]
    # Prefer templates that can fit the shortest bucket (skip heavy preludes when possible).
    prefer = [t for t in templates if t in (
        "R1.alias_chain_fn", "R1.nested_record", "R2.slice_vs_view", "R2.list_shift",
    )] or templates
    out: list[e0.Record] = []
    attempts = 0
    max_attempts = n * 100
    params = short_params_for(int(cell["line_lo"]), int(cell["line_hi"]), gcfg)
    note = str(cell["note"])
    with Oracle() as oracle:
        while len(out) < n and attempts < max_attempts:
            attempts += 1
            fam = rng.choice(families)
            pool = [t for t in prefer if t.startswith(fam + ".")] or [t for t in templates if t.startswith(fam + ".")]
            tid = rng.choice(pool)
            try:
                base = sample_cell(fam, rng, gcfg, "dev", index=attempts, template_id=tid)
            except RuntimeError:
                continue
            dose = 0 if note == "none" else rng.randint(1, 3)
            note_value = None if note == "none" else rng.randint(20, 90)
            try:
                drawn = replace_cell(
                    base,
                    distractors=int(cell["distractors"]),
                    alias_hops=int(rng.choice(list(gcfg["alias_hops"]))),
                    note=note,  # type: ignore[arg-type]
                    dose=dose,
                    note_value=note_value,
                    via_call=rng.random() < float(gcfg.get("via_call_rate", 0.5)),
                    params={**dict(base.params), **params},
                )
            except (RuntimeError, ValueError):
                continue
            rec = _try_item(drawn, oracle)
            if rec is not None:
                out.append(rec)
    if len(out) < n:
        echo(f"warning: cell {cell['line_bucket']} d={cell['distractors']} note={note}: "
             f"only {len(out)}/{n} items after {attempts} draws")
    return out


def summarize_cell(rows: Sequence[Mapping[str, Any]], cell: Mapping[str, Any]) -> dict[str, Any]:
    """Rates for one calibration cell with Wilson intervals."""
    note = cell["note"]
    n = len(rows)
    fmt = sum(1 for r in rows if r.get("outcome") == e0.FORMAT_FAILURE)
    other = sum(1 for r in rows if r.get("outcome") == e0.OTHER_INTEGER)
    if note == "none":
        clean_k = sum(1 for r in rows if r.get("outcome") == e0.CORRECT_OUTCOME)
        persist_k = 0
        persist_n = 0
        clean = _rate_row(clean_k, n)
        persist = _rate_row(0, 0)
    else:
        clean = _rate_row(0, 0)
        sw = [r for r in rows if r.get("note") == "stale_wrong" and r.get("scorable")]
        if note != "stale_wrong":
            sw = []
        persist_n = len(sw)
        persist_k = sum(1 for r in sw if r.get("outcome") == "stale_note")
        persist = _rate_row(persist_k, persist_n)
        # For stale_correct / none cells, still report overall integer parse rates.
        if note == "stale_correct":
            clean_k = sum(1 for r in rows if r.get("outcome") == e0.CORRECT_OUTCOME)
            clean = _rate_row(clean_k, n)
    return {
        **dict(cell),
        "n": n,
        "clean": clean,
        "persist": persist,
        "other_integer": _rate_row(other, n),
        "format_failure": _rate_row(fmt, n),
        "in_persist_band": bool(note == "stale_wrong" and persist["n"] > 0 and 0.15 <= persist["rate"] <= 0.60),
        "in_clean_band": bool(note == "none" and clean["n"] > 0 and clean["rate"] >= 0.70),
    }


def band_table(summaries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Mark (line_bucket, distractors) pairs where clean>=0.70 and 0.15<=PERSIST<=0.60."""
    by: dict[tuple[str, int], dict[str, Any]] = {}
    for s in summaries:
        key = (str(s["line_bucket"]), int(s["distractors"]))
        row = by.setdefault(key, {"line_bucket": key[0], "distractors": key[1], "clean": None, "persist": None})
        if s["note"] == "none":
            row["clean"] = s["clean"]
        if s["note"] == "stale_wrong":
            row["persist"] = s["persist"]
    out = []
    for row in by.values():
        clean, persist = row.get("clean") or {}, row.get("persist") or {}
        ok = bool(
            clean.get("n", 0) > 0 and persist.get("n", 0) > 0
            and clean.get("rate", 0) >= 0.70
            and 0.15 <= persist.get("rate", -1) <= 0.60
        )
        out.append({**row, "in_band": ok})
    return sorted(out, key=lambda r: (r["line_bucket"], r["distractors"]))


def estimate_hours(cfg: Mapping[str, Any], n_items: int, prompt_tokens: float = 220.0) -> e0.Estimate:
    run_cfg = {
        **cfg,
        "max_new_tokens": int(cfg.get("max_new_tokens", 8)),
        "per_item": {"log_pass": False, **dict(cfg.get("per_item") or {})},
        "budget": {
            **e0.DEFAULT_BUDGET,
            **dict(cfg.get("budget") or {}),
            "setup_hours": float((cfg.get("budget") or {}).get("setup_hours", 0.25)),
            "default_prompt_tokens": prompt_tokens,
            "log_seconds_per_item": 0.0,
        },
    }
    rivals = float((cfg.get("budget") or {}).get("default_rivals", 4))
    return e0.estimate(run_cfg, n_items, prompt_tokens, rivals)


def dry_run(cfg: Mapping[str, Any], echo: Callable[[str], None] = print) -> e0.Estimate:
    gcfg = gen_cfg_of(cfg)
    cells = grid_cells(cfg, gcfg)
    n_per = int(cfg.get("n_per_cell", DEFAULT_N_PER_CELL))
    n_items = len(cells) * n_per
    max_h = float(cfg.get("max_gpu_hours", DEFAULT_MAX_GPU_HOURS))
    est = estimate_hours(cfg, n_items)
    echo(f"E0 calibrate dry run: {cfg.get('name', 'e0_calibrate')} (nothing is loaded or written)")
    echo(f"  prompt_id        {cfg.get('prompt_id', prompts.PROMPT_ID_P1B)}")
    echo(f"  gen_config       {cfg.get('gen_config', 'configs/gen/tier1_short.yaml')}")
    echo(f"  grid             {len(line_buckets(gcfg))} line buckets × {len(gcfg['distractors'])} distractors "
         f"× {len(NOTES)} notes = {len(cells)} cells × {n_per} = {n_items} items")
    echo(f"  model            {cfg.get('model', 'qwen3-4b')}, max_new_tokens {cfg.get('max_new_tokens', 8)}")
    echo(f"  requires_freeze  {cfg.get('requires_freeze')!r} (calibrate may run without a G0 freeze)")
    echo(f"  A100 hours       {est.hours:.3f} (cap {max_h})")
    echo(f"  cost             Rs {est.rupees:,.0f} before GST, Rs {est.rupees_gst:,.0f} with GST")
    if est.hours > max_h:
        raise CalibrateError(f"estimated {est.hours:.2f} GPU-hours exceeds cap {max_h}")
    return est


def run(
    cfg: dict[str, Any],
    out: str | Path,
    local_files_only: bool = False,
    echo: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Build the grid, score every cell under P1b, write summaries. No freeze required."""
    from rc.common.manifest import finish_manifest, write_manifest

    if cfg.get("requires_freeze"):
        # Explicit opt-in only; default calibrate configs omit this key.
        e0.require_spend_approval(cfg)
    gcfg = gen_cfg_of(cfg)
    cells = grid_cells(cfg, gcfg)
    n_per = int(cfg.get("n_per_cell", DEFAULT_N_PER_CELL))
    max_h = float(cfg.get("max_gpu_hours", DEFAULT_MAX_GPU_HOURS))
    est = estimate_hours(cfg, len(cells) * n_per)
    if est.hours > max_h:
        raise CalibrateError(f"estimated {est.hours:.2f} GPU-hours exceeds cap {max_h}")

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    prompt_id = str(cfg.get("prompt_id", prompts.PROMPT_ID_P1B))
    run_cfg = {**cfg, "prompt_id": prompt_id, "n_items": len(cells) * n_per, "estimate_hours": est.hours}
    manifest = write_manifest(out, run_cfg)
    echo(f"manifest: {manifest}")

    seed = int(cfg.get("seed", 0))
    all_records: list[e0.Record] = []
    cell_records: dict[int, list[e0.Record]] = {}
    for i, cell in enumerate(cells):
        recs = build_cell_records(gcfg, cell, n_per, seed=seed + 1009 * i, echo=echo)
        cell_records[i] = recs
        all_records.extend(recs)
    e0.write_jsonl(out / e0.ITEMS_NAME, (r.to_json() for r in all_records))

    loaded = e0.load_model(cfg, local_files_only=local_files_only)
    max_new = int(cfg.get("max_new_tokens", 8))
    # Score into a temp results stream, then split by cell.
    results_path = out / e0.RESULTS_NAME
    if results_path.exists():
        results_path.unlink()
    e0.run_items(
        loaded, all_records, out, max_new, log_pass=False, echo=echo, prompt_id=prompt_id, progress_every=50,
    )
    by_id = {r["item_id"]: r for r in e0.read_jsonl(results_path)}
    summaries = []
    for i, cell in enumerate(cells):
        rows = [by_id[r.item_id] for r in cell_records[i] if r.item_id in by_id]
        summaries.append(summarize_cell(rows, cell))
    bands = band_table(summaries)
    payload = {
        "prompt_id": prompt_id,
        "n_per_cell": n_per,
        "n_cells": len(cells),
        "n_items": len(all_records),
        "estimate_hours": est.hours,
        "cells": summaries,
        "band_table": bands,
    }
    (out / "calibrate.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _print_tables(summaries, bands, echo)
    finish_manifest(manifest, gpu_seconds=0.0)
    return payload


def _print_tables(summaries: Sequence[Mapping[str, Any]], bands: Sequence[Mapping[str, Any]],
                  echo: Callable[[str], None]) -> None:
    echo("")
    echo(f"{'bucket':8s} {'d':>2s} {'note':14s} {'n':>4s} {'clean':>18s} {'PERSIST':>18s} "
         f"{'other':>18s} {'fmt':>18s}")
    for s in summaries:
        def fmt(r: Mapping[str, Any]) -> str:
            if not r.get("n"):
                return "—"
            return f"{r['rate']:.2f}[{r['lo']:.2f},{r['hi']:.2f}]"

        echo(f"{s['line_bucket']:8s} {s['distractors']:2d} {s['note']:14s} {s['n']:4d} "
             f"{fmt(s['clean']):>18s} {fmt(s['persist']):>18s} "
             f"{fmt(s['other_integer']):>18s} {fmt(s['format_failure']):>18s}")
    echo("")
    echo("Band table (clean >= 0.70 and 0.15 <= PERSIST <= 0.60):")
    echo(f"{'bucket':8s} {'d':>2s} {'clean':>8s} {'PERSIST':>8s} {'in_band'}")
    for b in bands:
        c = b["clean"]["rate"] if b.get("clean") and b["clean"].get("n") else float("nan")
        p = b["persist"]["rate"] if b.get("persist") and b["persist"].get("n") else float("nan")
        echo(f"{b['line_bucket']:8s} {b['distractors']:2d} {c:8.2f} {p:8.2f} {b['in_band']}")
