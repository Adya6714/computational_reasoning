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
from rc.exp.phase1.g2_split import stable_int_seed

DEFAULT_TOLERANCE = 1e-4


def matrix_baseline_seed(run_seed: int, matrix_name: str, *, kind: str) -> int:
    """Process-independent seed for W1 random / sparse baselines (not Python hash())."""
    return stable_int_seed(int(run_seed), str(matrix_name), str(kind))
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


# How each Olmo3 parameter class is used. Global stats = delta_norm / changed_fraction /
# cosine_delta / random_matrix_baseline / sparse_aware_random_baseline (all ravel; any rank).
PARAMETER_HANDLING: dict[str, dict[str, Any]] = {
    "attn_proj": {
        "per_head_norms": True,
        "flag_fetch_qkvo": True,
        "w1b_revert": True,
        "global_stats": True,
        "rank": 2,
        "examples": ("self_attn.q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight"),
    },
    "attn_norm": {
        "per_head_norms": False,
        "flag_fetch_qkvo": False,
        "w1b_revert": False,
        "global_stats": True,
        "rank": 1,
        "examples": ("self_attn.q_norm.weight", "self_attn.k_norm.weight"),
    },
    "mlp_gate": {
        "per_head_norms": False,
        "flag_gate_L16_20": True,
        "w1b_revert": True,
        "global_stats": True,
        "rank": 2,
        "examples": ("mlp.gate_proj.weight",),
    },
    "mlp_proj": {
        "per_head_norms": False,
        "flag_fetch_qkvo": False,
        "w1b_revert": False,
        "global_stats": True,
        "rank": 2,
        "examples": ("mlp.up_proj.weight", "mlp.down_proj.weight"),
    },
    "layernorm": {
        "per_head_norms": False,
        "flag_fetch_qkvo": False,
        "w1b_revert": False,
        "global_stats": True,
        "rank": 1,
        "examples": ("post_attention_layernorm.weight", "post_feedforward_layernorm.weight", "model.norm.weight"),
    },
    "embedding": {
        "per_head_norms": False,
        "w1b_revert": False,
        "global_stats": True,
        "examples": ("model.embed_tokens.weight",),
    },
    "lm_head": {
        "per_head_norms": False,
        "w1b_revert": False,
        "global_stats": True,
        "examples": ("lm_head.weight",),
    },
    "bias": {
        "per_head_norms": False,
        "flag_fetch_qkvo": False,
        "w1b_revert": False,
        "global_stats": True,
        "rank": 1,
        "examples": ("*.bias",),
    },
    "rotary_buffer": {
        "per_head_norms": False,
        "w1b_revert": False,
        "global_stats": True,
        "examples": ("rotary_emb.*inv_freq",),
    },
    "other": {
        "per_head_norms": False,
        "w1b_revert": False,
        "global_stats": True,
        "examples": (),
    },
}

_ATTN_PROJ_PARENTS = {"q_proj": "q", "k_proj": "k", "v_proj": "v", "o_proj": "o", "out_proj": "o"}
_ATTN_NORM_PARENTS = {"q_norm", "k_norm", "v_norm"}
_MLP_PROJ_PARENTS = {"up_proj", "down_proj"}


def classify_parameter(name: str) -> dict[str, Any]:
    """Classify a checkpoint tensor by module path (not by substring 'attn')."""
    parts = [p for p in str(name).split(".") if p]
    leaf = parts[-1] if parts else str(name)
    parent = parts[-2] if len(parts) >= 2 else ""
    low = str(name).lower()
    handling = PARAMETER_HANDLING
    if "inv_freq" in low or "rotary" in low:
        cat = "rotary_buffer"
    elif leaf == "bias":
        cat = "bias"
    elif parent in _ATTN_NORM_PARENTS:
        cat = "attn_norm"
    elif parent in _ATTN_PROJ_PARENTS and leaf == "weight":
        cat = "attn_proj"
    elif parent == "gate_proj" and leaf == "weight":
        cat = "mlp_gate"
    elif parent in _MLP_PROJ_PARENTS and leaf == "weight":
        cat = "mlp_proj"
    elif "embed_tokens" in low:
        cat = "embedding"
    elif "lm_head" in low:
        cat = "lm_head"
    elif "layernorm" in low or parent == "norm" or low.endswith(".norm.weight"):
        cat = "layernorm"
    else:
        cat = "other"
    spec = dict(handling[cat])
    kind = _ATTN_PROJ_PARENTS.get(parent) if cat == "attn_proj" else None
    return {
        "name": str(name),
        "category": cat,
        "kind": kind,
        "per_head_norms": bool(spec.get("per_head_norms")),
        "flag_fetch_qkvo": bool(spec.get("flag_fetch_qkvo")),
        "flag_gate": bool(spec.get("flag_gate_L16_20")),
        "w1b_revert": bool(spec.get("w1b_revert")),
        "global_stats": bool(spec.get("global_stats", True)),
        "expected_rank": spec.get("rank"),
    }


def attn_proj_kind(name: str) -> str | None:
    """Return q/k/v/o only for 2D projection *weights*, never norms or biases."""
    spec = classify_parameter(name)
    if spec["category"] != "attn_proj":
        return None
    return spec["kind"]


def per_head_delta_norms(
    delta: np.ndarray,
    *,
    n_heads: int,
    n_kv_heads: int | None = None,
    matrix_name: str = "",
) -> list[float]:
    """Split a q/k/v/o (or unknown 2d) weight along the head axis.

    Olmo/Qwen: q and o use ``n_heads``; k and v use ``n_kv_heads`` (GQA).
    """
    w = np.asarray(delta, dtype=np.float64)
    kind = attn_proj_kind(matrix_name)
    if kind is None:
        raise ValueError(
            f"per-head norms only for q/k/v/o projection weights; "
            f"got {matrix_name!r} shape={tuple(w.shape)}"
        )
    if w.ndim != 2:
        raise ValueError(
            f"expected 2d q/k/v/o projection {matrix_name!r}, "
            f"got ndim={w.ndim} shape={tuple(w.shape)}"
        )
    n_kv = int(n_kv_heads or n_heads)
    n_split = n_kv if kind in {"k", "v"} else int(n_heads)
    if n_split <= 0:
        raise ValueError(f"n_heads must be positive (matrix={matrix_name!r})")
    # q/k/v: (n_split * head_dim, hidden); o: (hidden, n_heads * head_dim)
    if kind == "o" and w.shape[1] % n_split == 0:
        head_dim = w.shape[1] // n_split
        return [float(np.linalg.norm(w[:, h * head_dim : (h + 1) * head_dim])) for h in range(n_split)]
    if w.shape[0] % n_split == 0:
        head_dim = w.shape[0] // n_split
        return [float(np.linalg.norm(w[h * head_dim : (h + 1) * head_dim])) for h in range(n_split)]
    if w.shape[1] % n_split == 0:
        head_dim = w.shape[1] // n_split
        return [float(np.linalg.norm(w[:, h * head_dim : (h + 1) * head_dim])) for h in range(n_split)]
    raise ValueError(
        f"cannot split {matrix_name or 'matrix'} shape {tuple(w.shape)} into {n_split} heads "
        f"(kind={kind})"
    )


def random_matrix_baseline(shape: tuple[int, ...], *, seed: int, n: int = 20) -> list[float]:
    rng = np.random.default_rng(seed)
    return [float(np.linalg.norm(rng.normal(size=shape))) for _ in range(n)]


def sparse_aware_random_baseline(
    delta_a: np.ndarray,
    delta_b: np.ndarray,
    *,
    seed: int,
    n: int = 20,
    tolerance: float = DEFAULT_TOLERANCE,
) -> dict[str, Any]:
    """Null cosine by permuting entries of delta_b within the union touched-entry mask."""
    a = np.asarray(delta_a, dtype=np.float64).ravel()
    b = np.asarray(delta_b, dtype=np.float64).ravel()
    if a.size != b.size or a.size == 0:
        return {"n": 0, "observed": float("nan"), "null_mean": float("nan"), "null_p95": float("nan"), "mask_frac": float("nan")}
    mask = (np.abs(a) > float(tolerance)) | (np.abs(b) > float(tolerance))
    idx = np.flatnonzero(mask)
    observed = cosine_delta(a, b)
    if idx.size < 2:
        return {
            "n": 0,
            "observed": observed,
            "null_mean": float("nan"),
            "null_p95": float("nan"),
            "mask_frac": float(mask.mean()),
        }
    rng = np.random.default_rng(seed)
    nulls = []
    for _ in range(n):
        perm = b.copy()
        shuffled = perm[idx].copy()
        rng.shuffle(shuffled)
        perm[idx] = shuffled
        nulls.append(cosine_delta(a, perm))
    return {
        "n": int(n),
        "observed": observed,
        "null_mean": float(np.mean(nulls)),
        "null_p95": float(np.percentile(nulls, 95)),
        "mask_frac": float(mask.mean()),
        "exceeds_null_p95": bool(observed > float(np.percentile(nulls, 95))),
    }


def parse_layer_from_matrix(name: str) -> int | None:
    for piece in str(name).split("."):
        if piece.isdigit():
            return int(piece)
    return None


def is_gate_matrix(name: str) -> bool:
    return classify_parameter(name)["category"] == "mlp_gate"


def is_attn_qkv_o(name: str) -> bool:
    return classify_parameter(name)["category"] == "attn_proj"


def flag_matrix(
    name: str,
    *,
    fetch_heads: Sequence[tuple[int, int]],
    gate_layers: Sequence[int] = range(16, 21),
) -> dict[str, Any]:
    """Flag L16–20 gate matrices and fetch-head q/k/v/o at matching layers."""
    layer = parse_layer_from_matrix(name)
    reasons: list[str] = []
    if layer is not None and layer in set(int(L) for L in gate_layers) and is_gate_matrix(name):
        reasons.append("gate_L16_20")
    fetch_layers = {int(L) for L, _ in fetch_heads}
    if layer is not None and layer in fetch_layers and is_attn_qkv_o(name):
        reasons.append("fetch_head_qkvo")
    return {"flagged": bool(reasons), "reasons": reasons, "layer": layer}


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


class W1CoverageError(RuntimeError):
    """Incomplete or mismatched checkpoint tensor coverage."""


def _safetensor_files(path: Path) -> list[Path]:
    path = Path(path)
    files = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
    if not files:
        raise FileNotFoundError(f"no safetensors under {path}")
    return files


def peek_safetensor_shapes(path: Path) -> dict[str, tuple[int, ...]]:
    """Tensor shapes from safetensors metadata (no value load)."""
    from safetensors import safe_open

    shapes: dict[str, tuple[int, ...]] = {}
    for f in _safetensor_files(path):
        with safe_open(str(f), framework="pt") as st:
            for key in st.keys():
                if key in shapes:
                    raise W1CoverageError(f"duplicate tensor key {key!r} in {f}")
                shapes[key] = tuple(st.get_slice(key).get_shape())
    return shapes


def validate_w1_tensor_schema(
    shapes: Mapping[str, Sequence[int]],
    *,
    n_heads: int,
    n_kv_heads: int | None = None,
) -> dict[str, Any]:
    """Fail closed on malformed q/k/v/o projections before delta work."""
    n_kv = int(n_kv_heads or n_heads)
    by_cat: dict[str, list[str]] = {}
    for name, shape in sorted(shapes.items(), key=lambda kv: kv[0]):
        spec = classify_parameter(name)
        cat = str(spec["category"])
        by_cat.setdefault(cat, []).append(str(name))
        rank = spec.get("expected_rank")
        ndim = len(tuple(shape))
        if cat == "attn_proj":
            if ndim != 2:
                raise W1CoverageError(
                    f"expected 2d q/k/v/o projection {name!r}, got shape={tuple(shape)}"
                )
            kind = spec["kind"]
            n_split = n_kv if kind in {"k", "v"} else int(n_heads)
            if int(shape[0]) % n_split != 0 and int(shape[1]) % n_split != 0:
                raise W1CoverageError(
                    f"q/k/v/o projection {name!r} shape {tuple(shape)} is not divisible "
                    f"by n_split={n_split} (kind={kind}, n_heads={n_heads}, n_kv_heads={n_kv})"
                )
        elif rank is not None and ndim != int(rank):
            raise W1CoverageError(
                f"tensor {name!r} category={cat} expected rank {rank}, got shape={tuple(shape)}"
            )
    return {
        "n_tensors": len(shapes),
        "by_category": {k: len(v) for k, v in sorted(by_cat.items())},
        "names_by_category": {k: v for k, v in sorted(by_cat.items())},
        "handling": {k: {kk: vv for kk, vv in spec.items() if kk != "examples"} for k, spec in PARAMETER_HANDLING.items()},
        "n_heads": int(n_heads),
        "n_kv_heads": n_kv,
    }


def index_safetensors(path: Path) -> dict[str, Path]:
    """Map tensor name → shard file without loading values (PyTorch dtype, including BF16)."""
    from safetensors import safe_open

    mapping: dict[str, Path] = {}
    for f in _safetensor_files(path):
        with safe_open(str(f), framework="pt") as st:
            for key in st.keys():
                if key in mapping:
                    raise W1CoverageError(f"duplicate tensor key {key!r} in {mapping[key]} and {f}")
                mapping[key] = f
    return mapping


def load_safetensor_pt(shard: Path, name: str):
    from safetensors import safe_open

    with safe_open(str(shard), framework="pt") as st:
        if name not in st.keys():
            raise W1CoverageError(f"tensor {name!r} missing from {shard}")
        return st.get_tensor(name)


def tensor_to_float64(t: Any) -> np.ndarray:
    """Convert a torch/numpy tensor (including bfloat16) to float64 numpy."""
    import torch

    if isinstance(t, np.ndarray):
        if t.dtype == np.dtype("O"):
            raise TypeError("object dtype cannot be converted")
        return np.asarray(t, dtype=np.float64)
    if not hasattr(t, "detach"):
        return np.asarray(t, dtype=np.float64)
    return t.detach().to(dtype=torch.float32).contiguous().cpu().numpy().astype(np.float64, copy=False)


def iter_safetensors(path: Path) -> Iterator[tuple[str, np.ndarray]]:
    """Yield (name, float64 array) one tensor at a time (PyTorch safetensors; BF16-safe)."""
    index = index_safetensors(path)
    for key in sorted(index):
        yield key, tensor_to_float64(load_safetensor_pt(index[key], key))


def resolve_weight_root(model_name: str, *, allow_download: bool = False) -> Path:
    """Locate HF cache snapshot for a model YAML (safetensors+tokenizer only)."""
    from rc.exp.phase1.snapshot_resolve import resolve_model_yaml_snapshot

    return resolve_model_yaml_snapshot(model_name, allow_download=allow_download)


def analyse_transition_streaming(
    path_a: Path,
    path_b: Path,
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    n_heads: int = 32,
    n_kv_heads: int | None = None,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], None]:
    """Stream matching tensors without retaining either checkpoint in RAM.

    Does **not** return a delta map (that is what blew host RAM). Cosine across
    transitions is computed tensor-wise in ``run_w1_compute``.
    """
    idx_a = index_safetensors(path_a)
    idx_b = index_safetensors(path_b)
    missing = sorted(set(idx_a) - set(idx_b))
    extra = sorted(set(idx_b) - set(idx_a))
    if missing or extra:
        raise W1CoverageError(
            f"incomplete tensor coverage a={path_a} b={path_b}: "
            f"missing_in_b={len(missing)} extra_in_b={len(extra)} "
            f"e.g. missing={missing[:3]} extra={extra[:3]}"
        )
    rows = []
    for name in sorted(idx_a):
        a = tensor_to_float64(load_safetensor_pt(idx_a[name], name))
        b = tensor_to_float64(load_safetensor_pt(idx_b[name], name))
        if a.shape != b.shape:
            raise W1CoverageError(f"shape mismatch {name}: {a.shape} vs {b.shape}")
        delta = b - a
        row: dict[str, Any] = {
            "matrix": name,
            "delta_norm": float(np.linalg.norm(delta)),
            "changed_fraction": changed_fraction(delta, tolerance=tolerance),
            "shape": list(a.shape),
        }
        spec = classify_parameter(name)
        row["category"] = spec["category"]
        if spec["per_head_norms"]:
            row["per_head_norms"] = per_head_delta_norms(
                delta, n_heads=n_heads, n_kv_heads=n_kv_heads, matrix_name=name
            )
        bseed = matrix_baseline_seed(seed, name, kind="w1-random-baseline")
        row["random_baseline_seed"] = bseed
        row["random_baseline_mean"] = float(
            np.mean(random_matrix_baseline(tuple(a.shape), seed=bseed, n=5))
        )
        rows.append(row)
        del a, b, delta
    return rows, None


def plan_cells() -> list[c.Cell]:
    cells = [c.Cell("W1", "delta", f"{a}→{b}", 1, {"cpu_only": True, "stream": "safetensors"}) for a, b in TRANSITIONS]
    cells.append(c.Cell("W1", "cosine", "delta_DPO_vs_delta_RLVR", 1, {"primary": "cosine_delta"}))
    cells.append(c.Cell("W1", "sparse_null", "permute_touched_mask", 1, {"baseline": "sparse_aware"}))
    cells.append(c.Cell("W1", "flag", "gate_L16_20_and_fetch_qkvo", 1, {}))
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
        "execution_order": "L1n3 (or L1) fetch_heads.json → W1 CPU → W1b GPU",
        "requires_fetch_heads": "behavioural_contrast from completed L1/L1n3",
        "attn_geometry": olmo_attn_geometry(),
        "qkvo_reversion_note": "W1b reverts full matrices; head-slice is a follow-up, not head causality",
        "parameter_handling": PARAMETER_HANDLING,
        "primary_contrast": c.PRIMARY_CONTRASTS["W1"],
        "estimate": {"hours_a30": 0.0, "hours_a100": 0.0, "disk_gb": est.disk_gb, "forwards": 0, "notes": est.notes},
    }


def olmo_attn_geometry(model_name: str = "olmo3-7b-think") -> dict[str, int]:
    """n_heads / n_kv_heads / hidden_size from the pinned model YAML (not guessed)."""
    import yaml

    from rc.run.model import ROOT

    path = ROOT / "configs" / "models" / f"{model_name}.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    n_heads = int(raw["n_heads"])
    n_kv = int(raw.get("n_kv_heads") or n_heads)
    hidden = int(raw["hidden_size"])
    n_layers = int(raw["n_layers"])
    return {
        "n_heads": n_heads,
        "n_kv_heads": n_kv,
        "hidden_size": hidden,
        "n_layers": n_layers,
        "gqa": int(n_kv != n_heads),
        "head_dim": hidden // n_heads,
    }


class MissingFetchHeadsError(RuntimeError):
    """W1 requires Olmo-ranked fetch heads from L1 or L1n3 — never Qwen G1 heads."""


def parse_fetch_heads_payload(raw: Any) -> list[tuple[int, int]]:
    heads = raw.get("heads") if isinstance(raw, Mapping) else raw
    if not heads:
        return []
    out: list[tuple[int, int]] = []
    for h in heads:
        if isinstance(h, Mapping):
            out.append((int(h["layer"]), int(h["head"])))
        elif isinstance(h, (list, tuple)) and len(h) >= 2:
            out.append((int(h[0]), int(h[1])))
        else:
            raise ValueError(f"unrecognised fetch-head entry {h!r}")
    return out


def resolve_olmo_fetch_heads(
    cfg: Mapping[str, Any] | None = None,
    *,
    fetch_heads_path: Path | None = None,
    fetch_heads: Sequence[tuple[int, int]] | None = None,
) -> tuple[list[tuple[int, int]], str]:
    """Resolve Olmo fetch heads: explicit → L1 → L1n3 → fail closed (never G1_FETCH_HEADS)."""
    if fetch_heads is not None:
        heads = [(int(L), int(H)) for L, H in fetch_heads]
        if heads:
            return heads, "explicit"
    cfg = dict(cfg or {})
    candidates: list[tuple[str, Path]] = []
    if fetch_heads_path is not None:
        candidates.append(("cli", Path(fetch_heads_path)))
    for key, label in (
        ("fetch_heads_path", "cfg.fetch_heads_path"),
        ("l1_fetch_heads", "cfg.l1_fetch_heads"),
        ("l1_out", "L1"),
        ("l1n3_out", "L1n3"),
    ):
        raw = cfg.get(key)
        if not raw:
            continue
        path = Path(str(raw))
        if key in ("l1_out", "l1n3_out"):
            path = path / "fetch_heads.json"
        candidates.append((label, path))
    # Default sibling run dirs only when cfg did not name L1/L1n3 outs (production runner).
    if not any(cfg.get(k) for k in ("l1_out", "l1n3_out", "fetch_heads_path", "l1_fetch_heads")) and fetch_heads_path is None:
        for label, rel in (
            ("L1", "store/runs/phase1_l1/fetch_heads.json"),
            ("L1n3", "store/runs/phase1_l1n3/fetch_heads.json"),
        ):
            candidates.append((label, Path(rel)))

    seen: set[str] = set()
    tried: list[str] = []
    for label, path in candidates:
        key = str(path.resolve()) if path.exists() else str(path)
        if key in seen:
            continue
        seen.add(key)
        tried.append(f"{label}:{path}")
        if not path.is_file():
            continue
        raw_payload = json_load(path)
        heads = parse_fetch_heads_payload(raw_payload)
        if heads:
            method = ""
            if isinstance(raw_payload, Mapping):
                method = str(raw_payload.get("ranking_method") or "")
            if method != "behavioural_contrast" and not bool(cfg.get("allow_exploratory_heads")):
                raise MissingFetchHeadsError(
                    f"{path} ranking_method={method!r} is not behavioural_contrast; "
                    "W1 requires verified Olmo behavioural fetch heads from a completed L1/L1n3 run "
                    "(set allow_exploratory_heads=true only for diagnostics)"
                )
            src = f"{label}:{path}"
            if method:
                src = f"{src} (ranking_method={method})"
            return heads, src
    raise MissingFetchHeadsError(
        "W1 needs Olmo fetch heads from L1 fetch_heads.json or L1n3 ranked heads; "
        "refusing Qwen G1_FETCH_HEADS fallback. Tried: " + "; ".join(tried)
    )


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
    # Smoke only: synthetic Olmo-shaped heads (not production G1 Qwen heads).
    fetch = list(fetch_heads or [(18, 0), (20, 1), (22, 2)])
    head_deltas = {(20, h): float(h + 1) for h in range(8)}
    head_deltas[fetch[0]] = 100.0
    overlap = fetch_head_overlap(head_deltas, fetch, top_frac=0.25)
    c.write_rows_parquet(out, rows)
    c.write_json(out / "smoke.json", {"cosine_dpo_rlvr": cosines, "overlap": overlap})
    c.write_json(out / "summary.json", {"n_rows": len(rows), "cosine": cosines, "overlap": overlap})
    return {"n_rows": len(rows), "overlap": overlap}


def _stage_tensors(
    *,
    state_dicts: Mapping[str, Mapping[str, Any]] | None,
    indexes: Mapping[str, dict[str, Path]] | None,
    name: str,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    if state_dicts is not None:
        for stage, sd in state_dicts.items():
            if name not in sd:
                raise W1CoverageError(f"stage {stage} missing tensor {name!r}")
            out[stage] = tensor_to_float64(sd[name])
        return out
    assert indexes is not None
    for stage, idx in indexes.items():
        if name not in idx:
            raise W1CoverageError(f"stage {stage} missing tensor {name!r}")
        out[stage] = tensor_to_float64(load_safetensor_pt(idx[name], name))
    return out


def run_w1_compute(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    weight_roots: Mapping[str, Path] | None = None,
    fetch_heads: Sequence[tuple[int, int]] | None = None,
    state_dicts: Mapping[str, Mapping[str, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Real W1. Tensor-wise across 4 checkpoints; never retains all deltas."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tolerance = float(cfg.get("tolerance") or DEFAULT_TOLERANCE)
    geom = olmo_attn_geometry(str(cfg.get("final_model") or "olmo3-7b-think"))
    n_heads = int(cfg.get("n_heads") or geom["n_heads"])
    n_kv_heads = int(cfg["n_kv_heads"]) if cfg.get("n_kv_heads") is not None else int(geom["n_kv_heads"])
    seed = int(cfg.get("seed") or 0)
    if fetch_heads is None:
        raise MissingFetchHeadsError(
            "run_w1_compute requires fetch_heads from L1/L1n3; refusing G1_FETCH_HEADS fallback"
        )
    fetch = [(int(L), int(H)) for L, H in fetch_heads]
    if not fetch:
        raise MissingFetchHeadsError("fetch_heads list is empty")

    indexes: dict[str, dict[str, Path]] | None = None
    names: list[str]
    if state_dicts is not None:
        missing_stages = [k for k in STAGE_MODELS if k not in state_dicts]
        if missing_stages:
            raise W1CoverageError(f"state_dicts missing stages {missing_stages}")
        name_sets = [set(state_dicts[k]) for k in STAGE_MODELS]
        common = set.intersection(*name_sets)
        union = set.union(*name_sets)
        if common != union:
            raise W1CoverageError(
                f"incomplete in-memory tensor coverage: missing={sorted(union - common)[:8]}"
            )
        names = sorted(common)
    else:
        roots = dict(weight_roots or {})
        for key, model_name in STAGE_MODELS.items():
            if key not in roots:
                roots[key] = resolve_weight_root(model_name)
        indexes = {k: index_safetensors(roots[k]) for k in STAGE_MODELS}
        name_sets = [set(indexes[k]) for k in STAGE_MODELS]
        common = set.intersection(*name_sets)
        union = set.union(*name_sets)
        if common != union:
            raise W1CoverageError(
                f"incomplete checkpoint tensor coverage: missing={sorted(union - common)[:8]} "
                f"(n_missing={len(union - common)})"
            )
        names = sorted(common)

    if state_dicts is not None:
        schema_shapes = {n: tuple(np.asarray(state_dicts["final"][n]).shape) for n in names}
    else:
        assert indexes is not None
        schema_shapes = {}
        for shard in sorted(set(indexes["final"].values())):
            schema_shapes.update(peek_safetensor_shapes(shard))
        missing_schema = [n for n in names if n not in schema_shapes]
        if missing_schema:
            raise W1CoverageError(f"schema peek missing tensors: {missing_schema[:8]}")
    schema = validate_w1_tensor_schema(schema_shapes, n_heads=n_heads, n_kv_heads=n_kv_heads)
    c.write_json(out / "tensor_schema.json", schema)

    rows: list[dict[str, Any]] = []
    cosines: dict[str, float] = {}
    flagged_matrices: list[str] = []
    head_deltas: dict[tuple[int, int], float] = {}

    for name in names:
        tensors = _stage_tensors(state_dicts=state_dicts, indexes=indexes, name=name)
        shapes = {st: tensors[st].shape for st in STAGE_MODELS}
        if len(set(shapes.values())) != 1:
            raise W1CoverageError(f"shape mismatch for {name}: {shapes}")
        deltas = {
            f"{a}→{b}": tensors[b] - tensors[a]
            for a, b in TRANSITIONS
        }
        for trans, delta in deltas.items():
            row: dict[str, Any] = {
                "transition": trans,
                "matrix": name,
                "delta_norm": float(np.linalg.norm(delta)),
                "changed_fraction": changed_fraction(delta, tolerance=tolerance),
                "shape": list(delta.shape),
            }
            spec = classify_parameter(name)
            row["category"] = spec["category"]
            if spec["per_head_norms"]:
                row["per_head_norms"] = per_head_delta_norms(
                    delta, n_heads=n_heads, n_kv_heads=n_kv_heads, matrix_name=name
                )
                layer = parse_layer_from_matrix(name) or 0
                for h, nrm in enumerate(row["per_head_norms"]):
                    head_deltas[(layer, h)] = head_deltas.get((layer, h), 0.0) + float(nrm)
            bseed = matrix_baseline_seed(seed, name, kind="w1-random-baseline")
            row["random_baseline_seed"] = bseed
            row["random_baseline_mean"] = float(
                np.mean(random_matrix_baseline(tuple(delta.shape), seed=bseed, n=5))
            )
            rows.append(row)
        dpo_delta = deltas["sft→dpo"]
        rlvr_plus = deltas["dpo→rlvr_0825"] + deltas["rlvr_0825→final"]
        cos = cosine_delta(dpo_delta, rlvr_plus)
        cosines[name] = cos
        sseed = matrix_baseline_seed(seed, name, kind="w1-sparse-null")
        sparse = sparse_aware_random_baseline(
            dpo_delta, rlvr_plus, seed=sseed, n=int(cfg.get("sparse_n") or 20), tolerance=tolerance
        )
        flag = flag_matrix(name, fetch_heads=fetch)
        if flag["flagged"]:
            flagged_matrices.append(name)
        rows.append(
            {
                "transition": "cosine_dpo_vs_rlvr",
                "matrix": name,
                "delta_norm": float("nan"),
                "changed_fraction": float("nan"),
                "cosine": cos,
                "sparse_null_seed": sseed,
                "sparse_null_mean": sparse["null_mean"],
                "sparse_null_p95": sparse["null_p95"],
                "sparse_mask_frac": sparse["mask_frac"],
                "exceeds_sparse_null": sparse.get("exceeds_null_p95"),
                "flagged": flag["flagged"],
                "flag_reasons": ",".join(flag["reasons"]),
                "layer": flag["layer"],
            }
        )
        del tensors, deltas, dpo_delta, rlvr_plus

    overlap = fetch_head_overlap(head_deltas, fetch, top_frac=0.05)
    path = c.write_rows_parquet(out, rows)
    baseline_seeds = [
        {
            "matrix": r.get("matrix"),
            "random_baseline_seed": r.get("random_baseline_seed"),
            "sparse_null_seed": r.get("sparse_null_seed"),
        }
        for r in rows
        if r.get("random_baseline_seed") is not None or r.get("sparse_null_seed") is not None
    ]
    c.write_json(
        out / "summary.json",
        {
            "n_rows": len(rows),
            "cosine_n": len(cosines),
            "n_tensors": len(names),
            "overlap": overlap,
            "n_flagged": len(flagged_matrices),
            "flagged_matrices": flagged_matrices,
            "primary_contrast": c.PRIMARY_CONTRASTS["W1"],
            "sparse_baseline": "permute within touched-entry mask",
            "seed": seed,
            "baseline_seed_kind": "stable_int_seed(run_seed, matrix, kind)",
            "baseline_seeds": baseline_seeds,
            "memory": "tensor-wise four-checkpoint; deltas not retained",
            "tensor_schema": schema,
        },
    )
    c.write_json(out / "baseline_seeds.json", {"seed": seed, "baselines": baseline_seeds})
    c.write_json(out / "fetch_heads_used.json", {"heads": [c.head_label(L, H) for L, H in fetch]})
    c.write_json(out / "flagged.json", {"flagged_matrices": flagged_matrices, "fetch_heads": [list(h) for h in fetch]})
    return {
        "n_rows": len(rows),
        "rows_path": str(path),
        "overlap": overlap,
        "cosine_n": len(cosines),
        "flagged_matrices": flagged_matrices,
    }


def run_w1(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    dry_run_only: bool = False,
    resume: bool = False,
    fetch_heads_path: Path | None = None,
    fetch_heads: Sequence[tuple[int, int]] | None = None,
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
    heads, source = resolve_olmo_fetch_heads(cfg, fetch_heads_path=fetch_heads_path, fetch_heads=fetch_heads)
    result = run_w1_compute(cfg, out, weight_roots=weight_roots, fetch_heads=heads, state_dicts=state_dicts)
    summary_path = out / "summary.json"
    if summary_path.is_file():
        summary = json_load(summary_path)
        summary["fetch_heads_source"] = source
        c.write_json(summary_path, summary)
    c.finish_step(out, manifest, experiment="W1", gpu_seconds=0.0, forwards=0, model_family_name="olmo")
    return {"out": str(out), "plan": plan, "result": result, "fetch_heads_source": source}


def json_load(path: Path) -> Any:
    import json

    return json.loads(path.read_text(encoding="utf-8"))
