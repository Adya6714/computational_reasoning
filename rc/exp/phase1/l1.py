"""L1: Olmo fetch-head readout (D5-style) + cross-checkpoint patching.

Stages: SFT, DPO, RLVR step_0825, RLVR final (same tokenizer). First find Olmo's fetch
heads (attention from answer to assigned literal, followed vs ignored). Then patch
(a) assignment-line residual and (b) top fetch-head outputs across DPO↔RLVR and SFT↔DPO
on exec v3 T0–T3 (320 pairs).

Primary contrast: direction of restoration under cross-checkpoint patches.
Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rc.common.manifest import DirtyTreeError, write_manifest
from rc.exp.phase1 import common as c

STAGES = (
    "olmo3-7b-think-sft",
    "olmo3-7b-think-dpo",
    "olmo3-7b-think-rlvr-step_0825",
    "olmo3-7b-think",  # RLVR final
)
PATCH_PAIRS = (
    ("olmo3-7b-think-dpo", "olmo3-7b-think-rlvr-step_0825"),
    ("olmo3-7b-think-dpo", "olmo3-7b-think"),
    ("olmo3-7b-think-sft", "olmo3-7b-think-dpo"),
)
N_PAIRS = 320
TOP_K_HEADS = 6


def plan_cells(*, n_pairs: int = N_PAIRS, n_layers: int = 32, top_k: int = TOP_K_HEADS) -> list[c.Cell]:
    cells = [
        c.Cell("L1", "d5_readout", stage, n_pairs, {"layers": f"0-{n_layers - 1}", "metric": "attn_to_literal"})
        for stage in STAGES
    ]
    for src, dst in PATCH_PAIRS:
        cells.append(
            c.Cell("L1", "patch_assign_resid", f"{src}→{dst}", n_pairs, {
                "site": "resid", "locus": "assign", "primary": "restoration_direction",
            })
        )
        cells.append(
            c.Cell("L1", "patch_fetch_heads", f"{src}→{dst}", n_pairs, {
                "site": "attn", "top_k": top_k, "primary": "restoration_direction",
            })
        )
        # reverse direction
        cells.append(
            c.Cell("L1", "patch_assign_resid", f"{dst}→{src}", n_pairs, {"site": "resid", "locus": "assign"})
        )
        cells.append(
            c.Cell("L1", "patch_fetch_heads", f"{dst}→{src}", n_pairs, {"site": "attn", "top_k": top_k})
        )
    return cells


def estimate(*, n_pairs: int = N_PAIRS) -> c.CostEstimate:
    n_readout = len(STAGES) * n_pairs
    n_patch = len(PATCH_PAIRS) * 2 * 2 * n_pairs  # pairs × directions × (resid+heads)
    forwards = n_readout * 2 + n_patch * 2  # clean + intervened
    return c.cost_from_forwards(
        forwards,
        sec_per_forward_a100=0.45,
        disk_gb=4 * 15.0,  # ~15 GB per Olmo checkpoint if not cached
        notes=[
            f"primary contrast: {c.PRIMARY_CONTRASTS['L1']}",
            "Olmo checkpoints ~15 GB each (SFT/DPO/RLVR-0825/final); reuse HF cache on /home/cr_a",
        ],
    )


def restoration_direction(clean_src: float, patched: float, clean_dst: float) -> str:
    """Whether patching src→dst moves the metric toward the destination checkpoint.

    Compare distance of ``patched`` to each clean endpoint.
    """
    d_src = abs(float(patched) - float(clean_src))
    d_dst = abs(float(patched) - float(clean_dst))
    if d_dst < d_src - 1e-12:
        return "toward_dst"
    if d_src < d_dst - 1e-12:
        return "toward_src"
    return "tie"


def rank_fetch_heads(rows: Sequence[Mapping[str, Any]], *, top_k: int = TOP_K_HEADS) -> list[dict[str, Any]]:
    """Rank heads by followed−ignored attention mass to the assigned literal."""
    from collections import defaultdict

    acc: dict[tuple[int, int], list[float]] = defaultdict(list)
    for row in rows:
        key = (int(row["layer"]), int(row["head"]))
        followed = float(row.get("attn_followed") or 0.0)
        ignored = float(row.get("attn_ignored") or 0.0)
        acc[key].append(followed - ignored)
    ranked: list[dict[str, Any]] = []
    for (L, H), v in acc.items():
        if not v:
            continue
        ranked.append({
            "layer": L,
            "head": H,
            "delta": sum(v) / len(v),
            "label": c.head_label(L, H),
        })
    ranked.sort(key=lambda r: -abs(float(r["delta"])))
    return ranked[:top_k]


def dry_run(*, n_pairs: int = N_PAIRS) -> dict[str, Any]:
    cells = plan_cells(n_pairs=n_pairs)
    est = estimate(n_pairs=n_pairs)
    return {
        "n_cells": len(cells),
        "cells": c.cells_as_dicts(cells),
        "stages": list(STAGES),
        "patch_pairs": [f"{a}↔{b}" for a, b in PATCH_PAIRS],
        "n_pairs": n_pairs,
        "token_positions": {
            "answer": "final prompt token",
            "literal": "assigned value span on assign line",
            "assign": "assignment-line residual for cross-ckpt patch",
        },
        "primary_contrast": c.PRIMARY_CONTRASTS["L1"],
        "estimate": {
            "hours_a30": est.hours_a30,
            "hours_a100": est.hours_a100,
            "rupees_a30_gst": est.rupees_a30_gst,
            "rupees_a100_gst": est.rupees_a100_gst,
            "disk_gb": est.disk_gb,
        },
    }


def run_cpu_smoke(out: Path) -> dict[str, Any]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plan = dry_run(n_pairs=8)
    c.write_json(out / "dry_run.json", plan)
    rows = []
    for layer in range(20, 26):
        for head in range(4):
            rows.append({
                "layer": layer,
                "head": head,
                "attn_followed": 0.4 + 0.05 * head,
                "attn_ignored": 0.1,
            })
    tops = rank_fetch_heads(rows, top_k=6)
    direction = restoration_direction(0.7, 0.4, 0.3)
    c.sanity_gate(0.55, 0.55, label="l1_noop")
    payload = {
        "top_heads": tops,
        "restoration_direction": direction,
        "sanity_ok": True,
        "primary_contrast": c.PRIMARY_CONTRASTS["L1"],
    }
    c.write_json(out / "smoke.json", payload)
    c.write_json(out / "fetch_heads.json", {"heads": tops})
    return payload


def run_l1(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    dry_run_only: bool = False,
    resume: bool = False,
    device: str | None = None,
) -> dict[str, Any]:
    out = Path(out)
    if resume and c.skip_if_done(out):
        return {"skipped": True, "out": str(out)}
    n_pairs = int(cfg.get("n_pairs") or N_PAIRS)
    plan = dry_run(n_pairs=n_pairs)
    if dry_run_only:
        return plan
    out.mkdir(parents=True, exist_ok=True)
    run_cfg = {
        **dict(cfg),
        "stage": "L1",
        "device": device or cfg.get("device") or "cpu",
        "stages": list(STAGES),
        "patch_pairs": list(PATCH_PAIRS),
        "n_pairs": n_pairs,
        "template": cfg.get("prompt_id") or "P1b",
        **c.primary_contrast_block("L1", {"restoration_direction": "toward_dst|toward_src|tie"}),
    }
    try:
        manifest = write_manifest(out, run_cfg)
    except DirtyTreeError:
        raise
    c.write_json(out / "plan.json", plan)
    smoke = run_cpu_smoke(out / "cpu_smoke")
    c.finish_step(out, manifest, gpu_seconds=0.0)
    return {"out": str(out), "smoke": smoke, "plan": plan}
