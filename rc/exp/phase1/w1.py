"""W1: weight anatomy (CPU), streaming safetensors one tensor at a time.

Per-matrix / per-head delta norms, changed fraction (Mukherjee et al. 2505.11711),
cosine(delta_DPO, delta_RLVR), random baselines, overlap with L1 fetch heads.
Must not import torch at module top level; must never import rc.grading.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rc.common.manifest import DirtyTreeError, write_manifest
from rc.exp.phase1 import common as c

DEFAULT_TOLERANCE = 1e-4
TRANSITIONS = (("sft", "dpo"), ("dpo", "rlvr_0825"), ("rlvr_0825", "final"))
STAGE_MODELS = {
    "sft": "olmo3-7b-think-sft",
    "dpo": "olmo3-7b-think-dpo",
    "rlvr_0825": "olmo3-7b-think-rlvr-step_0825",
    "final": "olmo3-7b-think",
}


def changed_fraction(delta: np.ndarray, *, tolerance: float = DEFAULT_TOLERANCE) -> float:
    flat = np.asarray(delta, dtype=np.float64).ravel()
    if flat.size == 0:
        return float("nan")
    return float(np.mean(np.abs(flat) > float(tolerance)))


def cosine_delta(delta_a: np.ndarray, delta_b: np.ndarray) -> float:
    a = np.asarray(delta_a, dtype=np.float64).ravel()
    b = np.asarray(delta_b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return float("nan")
    return float(np.dot(a, b) / denom)


def per_head_delta_norms(delta: np.ndarray, *, n_heads: int) -> list[float]:
    w = np.asarray(delta, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError("expected a 2d weight matrix")
    if w.shape[0] % n_heads == 0:
        head_dim = w.shape[0] // n_heads
        return [float(np.linalg.norm(w[h * head_dim : (h + 1) * head_dim])) for h in range(n_heads)]
    if w.shape[1] % n_heads == 0:
        head_dim = w.shape[1] // n_heads
        return [float(np.linalg.norm(w[:, h * head_dim : (h + 1) * head_dim])) for h in range(n_heads)]
    return [float(np.linalg.norm(w))]


def random_matrix_baseline(shape: tuple[int, ...], *, seed: int, n: int = 20) -> list[float]:
    rng = np.random.default_rng(seed)
    return [float(np.linalg.norm(rng.normal(size=shape))) for _ in range(n)]


def fetch_head_overlap(
    head_deltas: Mapping[tuple[int, int], float],
    fetch_heads: Sequence[tuple[int, int]],
    *,
    top_frac: float = 0.05,
) -> dict[str, Any]:
    if not head_deltas:
        return {"overlap": 0.0, "n_fetch": len(fetch_heads), "n_top": 0, "intersection": []}
    ranked = sorted(head_deltas.items(), key=lambda kv: -abs(kv[1]))
    n_top = max(1, int(round(len(ranked) * top_frac)))
    top = {h for h, _ in ranked[:n_top]}
    fetch = {(int(L), int(H)) for L, H in fetch_heads}
    inter = top & fetch
    return {
        "overlap": float(len(inter) / max(len(fetch), 1)),
        "n_fetch": len(fetch),
        "n_top": n_top,
        "intersection": [c.head_label(L, H) for L, H in sorted(inter)],
    }


def iter_safetensors(path: Path) -> Iterator[tuple[str, np.ndarray]]:
    """Yield (name, numpy array) one tensor at a time from a .safetensors file or directory."""
    from safetensors import safe_open

    path = Path(path)
    files = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
    if not files:
        raise FileNotFoundError(f"no safetensors under {path}")
    for f in files:
        with safe_open(str(f), framework="numpy") as st:
            for key in st.keys():
                yield key, np.asarray(st.get_tensor(key))


def resolve_weight_root(model_name: str) -> Path:
    """Locate HF cache snapshot for a model YAML, or raise."""
    import yaml
    from huggingface_hub import snapshot_download

    root = Path(__file__).resolve().parents[3]
    cfg_path = root / "configs" / "models" / f"{model_name}.yaml"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    hf_id = str(raw["hf_id"])
    revision = str(raw["revision"])
    path = Path(snapshot_download(hf_id, revision=revision, local_files_only=True))
    return path


def analyse_transition_streaming(
    path_a: Path,
    path_b: Path,
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    n_heads: int = 32,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Stream matching tensors from two checkpoints; return rows and deltas for cosine later."""
    map_b = dict(iter_safetensors(path_b))
    rows = []
    deltas: dict[str, np.ndarray] = {}
    for name, a in iter_safetensors(path_a):
        if name not in map_b:
            continue
        b = map_b[name]
        if a.shape != b.shape:
            continue
        delta = b.astype(np.float64) - a.astype(np.float64)
        deltas[name] = delta
        row: dict[str, Any] = {
            "matrix": name,
            "delta_norm": float(np.linalg.norm(delta)),
            "changed_fraction": changed_fraction(delta, tolerance=tolerance),
            "shape": list(a.shape),
        }
        if "self_attn" in name or ".attn." in name:
            try:
                row["per_head_norms"] = per_head_delta_norms(delta, n_heads=n_heads)
            except ValueError:
                pass
        row["random_baseline_mean"] = float(
            np.mean(random_matrix_baseline(tuple(a.shape), seed=seed + hash(name) % 10_000, n=5))
        )
        rows.append(row)
        del map_b[name]
    return rows, deltas


def plan_cells() -> list[c.Cell]:
    cells = [c.Cell("W1", "delta", f"{a}→{b}", 1, {"cpu_only": True, "stream": "safetensors"}) for a, b in TRANSITIONS]
    cells.append(c.Cell("W1", "cosine", "delta_DPO_vs_delta_RLVR", 1, {"primary": "cosine_delta"}))
    cells.append(c.Cell("W1", "overlap", "L1_fetch_heads", 1, {}))
    return cells


def estimate() -> c.CostEstimate:
    return c.CostEstimate(
        hours_a30=0.0,
        hours_a100=0.0,
        rupees_a30_gst=0.0,
        rupees_a100_gst=0.0,
        forwards=0,
        disk_gb=60.0,
        notes=["W1 is CPU only", f"primary contrast: {c.PRIMARY_CONTRASTS['W1']}", "~15 GB × 4 Olmo ckpts if uncached"],
    )


def dry_run() -> dict[str, Any]:
    cells = plan_cells()
    est = estimate()
    return {
        "n_cells": len(cells),
        "cells": c.cells_as_dicts(cells),
        "transitions": [f"{a}→{b}" for a, b in TRANSITIONS],
        "tolerance": DEFAULT_TOLERANCE,
        "token_positions": {"note": "weight-space only"},
        "primary_contrast": c.PRIMARY_CONTRASTS["W1"],
        "estimate": {"hours_a30": 0.0, "hours_a100": 0.0, "disk_gb": est.disk_gb, "forwards": 0, "notes": est.notes},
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
    rows = []
    for a, b in TRANSITIONS:
        for name in stages[a]:
            delta = stages[b][name] - stages[a][name]
            rows.append(
                {
                    "transition": f"{a}→{b}",
                    "matrix": name,
                    "delta_norm": float(np.linalg.norm(delta)),
                    "changed_fraction": changed_fraction(delta),
                }
            )
    delta_dpo = {k: dpo[k] - sft[k] for k in sft}
    delta_rlvr = {k: final[k] - dpo[k] for k in sft}
    cosines = {k: cosine_delta(delta_dpo[k], delta_rlvr[k]) for k in sft}
    fetch = list(fetch_heads or c.G1_FETCH_HEADS[:3])
    head_deltas = {(20, h): float(h + 1) for h in range(8)}
    head_deltas[fetch[0]] = 100.0
    overlap = fetch_head_overlap(head_deltas, fetch, top_frac=0.25)
    c.write_rows_parquet(out, rows)
    c.write_json(out / "smoke.json", {"cosine_dpo_rlvr": cosines, "overlap": overlap})
    c.write_json(out / "summary.json", {"n_rows": len(rows), "cosine": cosines, "overlap": overlap})
    return {"n_rows": len(rows), "overlap": overlap}


def run_w1_compute(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    weight_roots: Mapping[str, Path] | None = None,
    fetch_heads: Sequence[tuple[int, int]] | None = None,
    state_dicts: Mapping[str, Mapping[str, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Real W1. Prefer streaming safetensors; tests may pass in-memory state_dicts."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tolerance = float(cfg.get("tolerance") or DEFAULT_TOLERANCE)
    n_heads = int(cfg.get("n_heads") or 32)
    rows: list[dict[str, Any]] = []
    deltas_by_transition: dict[str, dict[str, np.ndarray]] = {}

    if state_dicts is not None:
        for a, b in TRANSITIONS:
            sa, sb = state_dicts[a], state_dicts[b]
            dmap = {}
            for name in set(sa) & set(sb):
                if sa[name].shape != sb[name].shape:
                    continue
                delta = sb[name].astype(np.float64) - sa[name].astype(np.float64)
                dmap[name] = delta
                row: dict[str, Any] = {
                    "transition": f"{a}→{b}",
                    "matrix": name,
                    "delta_norm": float(np.linalg.norm(delta)),
                    "changed_fraction": changed_fraction(delta, tolerance=tolerance),
                    "shape": list(sa[name].shape),
                }
                if "attn" in name or "self_attn" in name:
                    try:
                        row["per_head_norms"] = per_head_delta_norms(delta, n_heads=min(n_heads, sa[name].shape[0]))
                    except ValueError:
                        pass
                rows.append(row)
            deltas_by_transition[f"{a}→{b}"] = dmap
    else:
        roots = dict(weight_roots or {})
        for key, model_name in STAGE_MODELS.items():
            if key not in roots:
                roots[key] = resolve_weight_root(model_name)
        for a, b in TRANSITIONS:
            part, dmap = analyse_transition_streaming(roots[a], roots[b], tolerance=tolerance, n_heads=n_heads)
            for row in part:
                row["transition"] = f"{a}→{b}"
            rows.extend(part)
            deltas_by_transition[f"{a}→{b}"] = dmap

    # cosine(delta_DPO, delta_RLVR) per shared matrix
    dpo_delta = deltas_by_transition.get("sft→dpo") or {}
    # RLVR total change from dpo→final ≈ compose dpo→0825 and 0825→final when present
    rlvr_delta = deltas_by_transition.get("dpo→rlvr_0825") or {}
    final_delta = deltas_by_transition.get("rlvr_0825→final") or {}
    cosines = {}
    for name in set(dpo_delta) & set(rlvr_delta):
        right = rlvr_delta[name]
        if name in final_delta and final_delta[name].shape == right.shape:
            right = right + final_delta[name]
        cosines[name] = cosine_delta(dpo_delta[name], right)
        rows.append(
            {
                "transition": "cosine_dpo_vs_rlvr",
                "matrix": name,
                "delta_norm": float("nan"),
                "changed_fraction": float("nan"),
                "cosine": cosines[name],
            }
        )

    fetch = list(fetch_heads or c.G1_FETCH_HEADS)
    head_deltas: dict[tuple[int, int], float] = {}
    for row in rows:
        norms = row.get("per_head_norms")
        if not norms:
            continue
        # parse layer from matrix name if possible
        layer = 0
        mat = str(row.get("matrix") or "")
        for piece in mat.split("."):
            if piece.isdigit():
                layer = int(piece)
                break
        for h, nrm in enumerate(norms):
            head_deltas[(layer, h)] = head_deltas.get((layer, h), 0.0) + float(nrm)
    overlap = fetch_head_overlap(head_deltas, fetch, top_frac=0.05)
    path = c.write_rows_parquet(out, rows)
    c.write_json(
        out / "summary.json",
        {
            "n_rows": len(rows),
            "cosine_n": len(cosines),
            "overlap": overlap,
            "primary_contrast": c.PRIMARY_CONTRASTS["W1"],
        },
    )
    c.write_json(out / "fetch_heads_used.json", {"heads": [c.head_label(L, H) for L, H in fetch]})
    return {"n_rows": len(rows), "rows_path": str(path), "overlap": overlap, "cosine_n": len(cosines)}


def run_w1(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    dry_run_only: bool = False,
    resume: bool = False,
    fetch_heads_path: Path | None = None,
    weight_roots: Mapping[str, Path] | None = None,
    state_dicts: Mapping[str, Mapping[str, np.ndarray]] | None = None,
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
        raw = json_load(Path(fetch_heads_path))
        heads = raw.get("heads") or raw
        fetch_heads = [(int(h["layer"]), int(h["head"])) for h in heads]
    result = run_w1_compute(cfg, out, weight_roots=weight_roots, fetch_heads=fetch_heads, state_dicts=state_dicts)
    c.finish_step(out, manifest, experiment="W1", gpu_seconds=0.0)
    return {"out": str(out), "plan": plan, "result": result}


def json_load(path: Path) -> Any:
    import json

    return json.loads(path.read_text(encoding="utf-8"))
