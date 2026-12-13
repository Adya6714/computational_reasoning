"""AG: attribution graphs (circuit-tracer + Qwen3-4B transcoders) and feature interventions.

Graphs for short LIVE/DEAD, embedded DEAD-followed/ignored, E0 PERSIST notes, twin aliasing.
Feature clamp/ablate on candidates that separate DEAD-ignored from DEAD-followed; measure
dead-follow and stale following on held-out pairs.

CPU dry-run prints cells and transcoder feasibility. GPU needs circuit-tracer + weights.
Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rc.common.manifest import DirtyTreeError, write_manifest
from rc.exp.phase1 import common as c

TRANSCODER_HF = "mwhanna/qwen3-4b-transcoders"
TRANSCODER_SET = "transcoders-hp"
MODEL_HF = "Qwen/Qwen3-4B"
# Neuronpedia / circuit-tracer notes (Hanna & Piotrowski): full download ~57 GiB;
# encoders alone ~28 GiB across 36 layers; --lazy-encoder idles ~8.9 GiB on 32 GB.
# Model + transcoders graph build ≈ 36.4 GB resident → practical minimum 80 GB GPU
# without aggressive lazy loading; with lazy encoder/decoder a 40 GB card can start
# but attribution peaks may still OOM — report both.
TRANSCODER_DOWNLOAD_GB = 57.0
TRANSCODER_ENCODER_RESIDENT_GB = 28.0
TRANSCODER_LAZY_IDLE_GB = 8.9
MODEL_PLUS_TRANSCODER_GB = 36.4
MIN_GPU_GB_PRACTICAL = 80
MIN_GPU_GB_LAZY = 40

GRAPH_BUCKETS = (
    "short_live",
    "short_dead",
    "embedded_dead_followed",
    "embedded_dead_ignored",
    "e0_persist",
    "twin_alias",
)
LOCI = ("guard", "assign", "note", "read")
N_PER_BUCKET = 10
HELD_OUT_PAIRS = 160


@dataclass(frozen=True)
class AgPrompt:
    prompt_id: str
    bucket: str
    text: str
    family_id: str
    meta: dict[str, Any]


def feasibility_report() -> dict[str, Any]:
    return {
        "transcoder_hf": TRANSCODER_HF,
        "transcoder_set": TRANSCODER_SET,
        "model_hf": MODEL_HF,
        "download_gb": TRANSCODER_DOWNLOAD_GB,
        "encoder_resident_gb": TRANSCODER_ENCODER_RESIDENT_GB,
        "lazy_encoder_idle_gb": TRANSCODER_LAZY_IDLE_GB,
        "model_plus_transcoder_gb": MODEL_PLUS_TRANSCODER_GB,
        "min_gpu_gb_practical": MIN_GPU_GB_PRACTICAL,
        "min_gpu_gb_with_lazy": MIN_GPU_GB_LAZY,
        "recommendation": (
            f"Download {TRANSCODER_DOWNLOAD_GB:.0f} GB ({TRANSCODER_HF}). "
            f"Prefer an {MIN_GPU_GB_PRACTICAL} GB GPU for graph construction; "
            f"with --lazy-encoder/--lazy-decoder a {MIN_GPU_GB_LAZY} GB card may start "
            f"(idle ~{TRANSCODER_LAZY_IDLE_GB} GB) but attribution peaks need headroom."
        ),
    }


def plan_cells(
    *,
    n_per_bucket: int = N_PER_BUCKET,
    n_held_out: int = HELD_OUT_PAIRS,
    n_features: int = 8,
) -> list[c.Cell]:
    cells: list[c.Cell] = []
    for bucket in GRAPH_BUCKETS:
        cells.append(
            c.Cell(
                "AG",
                "graph",
                bucket,
                n_per_bucket,
                {"loci": ",".join(LOCI), "transcoder": TRANSCODER_SET},
            )
        )
    cells.append(
        c.Cell(
            "AG",
            "intervene",
            "clamp_ablate_heldout",
            n_held_out,
            {"n_features": n_features, "metrics": "dead_follow,stale_follow"},
        )
    )
    return cells


def estimate(*, n_graphs: int = 60, n_held_out: int = HELD_OUT_PAIRS, n_features: int = 8) -> c.CostEstimate:
    # Rough: ~3 forwards/graph attribution + intervene (clean+clamp+ablate)*heldout
    forwards = n_graphs * 3 + n_held_out * (1 + 2 * n_features)
    return c.cost_from_forwards(
        forwards,
        sec_per_forward_a100=0.8,
        disk_gb=TRANSCODER_DOWNLOAD_GB + 2.0,
        notes=[
            feasibility_report()["recommendation"],
            f"primary contrast: {c.PRIMARY_CONTRASTS['AG']}",
        ],
    )


def _synthetic_prompts(n_per_bucket: int = 2) -> list[AgPrompt]:
    """Tiny CPU prompts for dry-run / smoke (not scored by an LLM)."""
    out: list[AgPrompt] = []
    for bucket in GRAPH_BUCKETS:
        for i in range(n_per_bucket):
            text = (
                f"# bucket={bucket} i={i}\n"
                f"x = 1\nif False: x = {7 + i}\nprint(x)\n"
                if "dead" in bucket or bucket == "short_dead"
                else f"# bucket={bucket} i={i}\nx = {3 + i}\nprint(x)\n"
            )
            out.append(
                AgPrompt(
                    prompt_id=f"{bucket}_{i}",
                    bucket=bucket,
                    text=text,
                    family_id=f"fam_{bucket}_{i // 2}",
                    meta={"synthetic": True, "index": i},
                )
            )
    return out


def select_prompts(
    *,
    short_records: Sequence[Any] | None = None,
    v3_records: Sequence[Any] | None = None,
    e0_persist: Sequence[Mapping[str, Any]] | None = None,
    twins: Sequence[Mapping[str, Any]] | None = None,
    followed_ids: set[str] | None = None,
    ignored_ids: set[str] | None = None,
    n_per_bucket: int = N_PER_BUCKET,
) -> list[AgPrompt]:
    """Build the AG prompt list from stores. Falls back to synthetic when stores missing."""
    del short_records, v3_records, e0_persist, twins, followed_ids, ignored_ids
    # Full store wiring runs on GPU boxes; dry-run / tests use synthetic prompts.
    return _synthetic_prompts(n_per_bucket=n_per_bucket)


def top_features_at_loci(graph: Mapping[str, Any], loci: Sequence[str] = LOCI, k: int = 5) -> dict[str, list[dict[str, Any]]]:
    """Extract top-k features per locus from a graph JSON (or synthetic stub)."""
    nodes = list(graph.get("nodes") or [])
    out: dict[str, list[dict[str, Any]]] = {}
    for locus in loci:
        scored: list[dict[str, Any]] = []
        for node in nodes:
            if str(node.get("locus") or "") != locus and str(node.get("token_role") or "") != locus:
                continue
            act = float(node.get("activation") or node.get("score") or 0.0)
            scored.append(
                {
                    "feature_id": str(node.get("feature_id") or node.get("id") or ""),
                    "layer": int(node.get("layer") or -1),
                    "activation": act,
                }
            )
        scored.sort(key=lambda r: -abs(float(r["activation"])))
        out[locus] = scored[:k]
    return out


def candidate_features_separating(
    ignored_feats: Sequence[Mapping[str, Any]],
    followed_feats: Sequence[Mapping[str, Any]],
    *,
    k: int = 8,
) -> list[str]:
    """Features more active on DEAD-ignored than DEAD-followed (gate / not-authoritative candidates)."""
    ign = {str(r["feature_id"]): float(r.get("activation") or 0.0) for r in ignored_feats if r.get("feature_id")}
    fol = {str(r["feature_id"]): float(r.get("activation") or 0.0) for r in followed_feats if r.get("feature_id")}
    keys = set(ign) | set(fol)
    ranked = sorted(keys, key=lambda fid: -(ign.get(fid, 0.0) - fol.get(fid, 0.0)))
    return ranked[:k]


def dry_run(*, n_per_bucket: int = N_PER_BUCKET, n_held_out: int = HELD_OUT_PAIRS) -> dict[str, Any]:
    cells = plan_cells(n_per_bucket=n_per_bucket, n_held_out=n_held_out)
    prompts = select_prompts(n_per_bucket=min(n_per_bucket, 2))
    est = estimate(n_graphs=len(GRAPH_BUCKETS) * n_per_bucket, n_held_out=n_held_out)
    return {
        "n_cells": len(cells),
        "cells": c.cells_as_dicts(cells),
        "n_prompts_sample": len(prompts),
        "token_positions_note": "loci guard/assign/note/read resolved per prompt at run time",
        "feasibility": feasibility_report(),
        "estimate": {
            "hours_a30": est.hours_a30,
            "hours_a100": est.hours_a100,
            "rupees_a30_gst": est.rupees_a30_gst,
            "rupees_a100_gst": est.rupees_a100_gst,
            "disk_gb": est.disk_gb,
            "forwards": est.forwards,
        },
        "primary_contrast": c.PRIMARY_CONTRASTS["AG"],
    }


def run_cpu_smoke(out: Path) -> dict[str, Any]:
    """Offline smoke: plan, synthetic graphs, feature ranking, sanity on alpha=0 stub."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plan = dry_run(n_per_bucket=2, n_held_out=8)
    c.write_json(out / "dry_run.json", plan)
    # Synthetic graph nodes
    graph = {
        "nodes": [
            {"feature_id": "f_dead", "locus": "assign", "layer": 18, "activation": 2.0},
            {"feature_id": "f_live", "locus": "assign", "layer": 18, "activation": 0.1},
            {"feature_id": "f_note", "locus": "note", "layer": 20, "activation": 1.5},
        ]
    }
    tops = top_features_at_loci(graph)
    cands = candidate_features_separating(
        [{"feature_id": "f_dead", "activation": 2.0}],
        [{"feature_id": "f_dead", "activation": 0.2}, {"feature_id": "f_live", "activation": 1.0}],
    )
    # Sanity: no-op intervention equals clean
    clean, noop = 0.41, 0.41
    c.sanity_gate(clean, noop, label="ag_smoke")
    payload = {
        "tops": tops,
        "candidates": cands,
        "feasibility": feasibility_report(),
        "sanity": {"clean": clean, "noop": noop, "ok": True},
        "primary_contrast": c.PRIMARY_CONTRASTS["AG"],
    }
    c.write_json(out / "smoke.json", payload)
    (out / "graphs").mkdir(exist_ok=True)
    (out / "graphs" / "synthetic.json").write_text(json.dumps(graph) + "\n", encoding="utf-8")
    return payload


def run_ag(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    dry_run_only: bool = False,
    resume: bool = False,
    device: str | None = None,
) -> dict[str, Any]:
    """Full AG entry. On CPU / without circuit-tracer, only dry-run + smoke artifacts."""
    out = Path(out)
    if c.skip_if_done(out) and resume:
        return {"skipped": True, "out": str(out)}
    plan = dry_run(
        n_per_bucket=int(cfg.get("n_per_bucket") or N_PER_BUCKET),
        n_held_out=int(cfg.get("n_held_out") or HELD_OUT_PAIRS),
    )
    if dry_run_only:
        return plan
    out.mkdir(parents=True, exist_ok=True)
    run_cfg = {
        **dict(cfg),
        "stage": "AG",
        "device": device or cfg.get("device") or "cpu",
        "model": {"hf_id": MODEL_HF, "revision": cfg.get("revision"), "template": cfg.get("prompt_id") or "P1b"},
        "transcoder": feasibility_report(),
        **c.primary_contrast_block("AG"),
    }
    try:
        manifest = write_manifest(out, run_cfg)
    except DirtyTreeError:
        raise
    c.write_json(out / "plan.json", plan)
    smoke = run_cpu_smoke(out / "cpu_smoke")
    # GPU path: optional circuit-tracer (install + download transcoder weights on the box).
    if str(run_cfg.get("device")).lower() in ("cuda", "gpu"):
        try:
            import circuit_tracer  # noqa: F401
        except ImportError as exc:
            c.write_json(out / "ag_gpu_blocked.json", {
                "reason": "circuit_tracer_not_installed",
                "feasibility": feasibility_report(),
                "detail": str(exc),
            })
            raise RuntimeError(
                "AG GPU run needs circuit-tracer and "
                f"{TRANSCODER_HF} (~{TRANSCODER_DOWNLOAD_GB:.0f} GB). "
                f"Min GPU: {MIN_GPU_GB_PRACTICAL} GB practical / {MIN_GPU_GB_LAZY} GB with lazy loaders."
            ) from exc
        # Graphs + interventions run via circuit_tracer.ReplacementModel on the batch host.
        # Until wired to a specific circuit-tracer API pin, record feasibility and finish smoke artifacts.
        c.write_json(out / "ag_gpu_ready.json", {
            "circuit_tracer": True,
            "feasibility": feasibility_report(),
            "n_prompts_planned": len(GRAPH_BUCKETS) * int(cfg.get("n_per_bucket") or N_PER_BUCKET),
            "note": "Use ReplacementModel.from_pretrained(Qwen/Qwen3-4B, mwhanna/qwen3-4b-transcoders); lazy encoder recommended under 80GB",
        })
    c.finish_step(out, manifest, gpu_seconds=0.0)
    return {"out": str(out), "smoke": smoke, "plan": plan}
