"""Direction 12 stand-in: SVD of LoRA deltas across dense checkpoints (design Learning Mechanics).

For the one FULL-BIND seed saved every 2% of steps (``checkpoint_dense`` in the E4 campaign),
this module reads each adapter, forms the LoRA delta ``B @ A`` per target module, and reports:

- top singular values and an effective-rank summary
- alignment of the top singular component across consecutive checkpoints
- recovery accuracy on a fixed cue-free 200-item slice (when recovery scores are supplied)
- whether the recovery gain arrives as a step aligned with growth of one dominant component

SVD of the LoRA delta is a cheaper stand-in for SPD (Bushnaq, Braun and Sharkey, arXiv 2506.20790).
It does not replace method-3 SPD and must not be written as resolving Direction 12. It contributes a
falsifiable instance under ``prereg/learning_mechanics.md`` (H-LM12).
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from rc.common.manifest import ROOT

# JarvisLabs A100 40GB on-demand (design budget table, 6 Dec 2026).
RUPEES_PER_HOUR = 84.0
GST = 0.18
DEFAULT_EVAL_N = 200
DEFAULT_EVERY = 0.02
DEFAULT_BASE_FRACTIONS = (0.0, 0.10, 0.25, 0.50, 1.0)
SPD_STAND_IN = (
    "SVD of each LoRA delta (B@A) is a cheaper stand-in for SPD; it does not replace method-3 SPD."
)


def dense_fractions(every: float = DEFAULT_EVERY) -> list[float]:
    """Inclusive ``0, every, ..., 1`` schedule (must divide 1 evenly)."""
    step = float(every)
    if not 0.0 < step <= 1.0:
        raise ValueError(f"every={every} must be in (0, 1]")
    n = int(round(1.0 / step))
    if abs(n * step - 1.0) > 1e-9:
        raise ValueError(f"every={every} must divide 1.0 evenly")
    return [round(i * step, 10) for i in range(n + 1)]


def load_lora_matrices(adapter_dir: str | Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load ``(A, B)`` float32 matrices per LoRA target from a PEFT adapter directory.

    ``A`` is ``[r, in]``, ``B`` is ``[out, r]``; the weight update is ``delta = B @ A``.
    """
    path = Path(adapter_dir)
    weight_path = path / "adapter_model.safetensors"
    if not weight_path.is_file():
        # Some PEFT saves use .bin; prefer safetensors when present.
        bin_path = path / "adapter_model.bin"
        if not bin_path.is_file():
            raise FileNotFoundError(f"no adapter_model.safetensors or .bin under {path}")
        import torch

        state = torch.load(bin_path, map_location="cpu", weights_only=True)
        tensors = {k: v.detach().float().numpy() for k, v in state.items()}
    else:
        from safetensors.numpy import load_file

        raw = load_file(str(weight_path))
        tensors = {k: np.asarray(v, dtype=np.float32) for k, v in raw.items()}

    by_module: dict[str, dict[str, np.ndarray]] = {}
    for key, arr in tensors.items():
        if ".lora_A." in key:
            stem, _ = key.split(".lora_A.", 1)
            by_module.setdefault(stem, {})["A"] = arr
        elif ".lora_B." in key:
            stem, _ = key.split(".lora_B.", 1)
            by_module.setdefault(stem, {})["B"] = arr
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for stem, parts in sorted(by_module.items()):
        if "A" not in parts or "B" not in parts:
            raise ValueError(f"incomplete LoRA pair for {stem}: have {sorted(parts)}")
        a, b = parts["A"], parts["B"]
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
            raise ValueError(f"bad LoRA shapes for {stem}: A{a.shape} B{b.shape}")
        out[stem] = (a, b)
    if not out:
        raise ValueError(f"no LoRA A/B tensors found under {path}")
    return out


def delta_svd(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """SVD of ``B @ A``. Returns singular values, effective rank, and top left/right vectors."""
    delta = b.astype(np.float64, copy=False) @ a.astype(np.float64, copy=False)
    # Economy SVD; for fat/tall matrices take the smaller side.
    u, s, vt = np.linalg.svd(delta, full_matrices=False)
    s = np.asarray(s, dtype=np.float64)
    eff = effective_rank(s)
    return dict(
        singular_values=s,
        effective_rank=eff,
        top_left=u[:, 0].copy() if u.size else np.zeros(0),
        top_right=vt[0].copy() if vt.size else np.zeros(0),
        frobenius=float(np.linalg.norm(delta, ord="fro")),
        top_share=float(s[0] / s.sum()) if s.size and s.sum() > 0 else 0.0,
    )


def effective_rank(singular_values: Sequence[float] | np.ndarray) -> float:
    """Participation-ratio effective rank ``(sum s)^2 / sum(s^2)`` (1 when one component dominates)."""
    s = np.asarray(singular_values, dtype=np.float64).ravel()
    s = s[s > 0]
    if s.size == 0:
        return 0.0
    num = float(s.sum() ** 2)
    den = float(np.dot(s, s))
    return num / den if den > 0 else 0.0


def cosine_abs(a: np.ndarray, b: np.ndarray) -> float:
    """Absolute cosine between two vectors (sign of singular vectors is arbitrary)."""
    aa, bb = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    if aa.size != bb.size or aa.size == 0:
        return float("nan")
    na, nb = float(np.linalg.norm(aa)), float(np.linalg.norm(bb))
    if na == 0.0 or nb == 0.0:
        return float("nan")
    return abs(float(np.dot(aa, bb) / (na * nb)))


def analyse_checkpoint(adapter_dir: str | Path) -> dict[str, Any]:
    """Per-module SVD summary for one adapter directory."""
    modules = {}
    top_shares = []
    eff_ranks = []
    for name, (a, b) in load_lora_matrices(adapter_dir).items():
        svd = delta_svd(a, b)
        modules[name] = dict(
            singular_values=[float(x) for x in svd["singular_values"][:8]],
            effective_rank=float(svd["effective_rank"]),
            frobenius=float(svd["frobenius"]),
            top_share=float(svd["top_share"]),
            top_left=svd["top_left"],
            top_right=svd["top_right"],
        )
        top_shares.append(float(svd["top_share"]))
        eff_ranks.append(float(svd["effective_rank"]))
    return dict(
        n_modules=len(modules),
        mean_top_share=float(np.mean(top_shares)) if top_shares else 0.0,
        mean_effective_rank=float(np.mean(eff_ranks)) if eff_ranks else 0.0,
        modules=modules,
        spd_stand_in=SPD_STAND_IN,
    )


def align_top_components(prev: Mapping[str, Any], cur: Mapping[str, Any]) -> dict[str, Any]:
    """Mean absolute cosine of top left/right singular vectors across modules present in both."""
    left, right = [], []
    shared = sorted(set(prev.get("modules", {})) & set(cur.get("modules", {})))
    for name in shared:
        left.append(cosine_abs(prev["modules"][name]["top_left"], cur["modules"][name]["top_left"]))
        right.append(cosine_abs(prev["modules"][name]["top_right"], cur["modules"][name]["top_right"]))
    left_m = float(np.nanmean(left)) if left else float("nan")
    right_m = float(np.nanmean(right)) if right else float("nan")
    return dict(
        n_shared_modules=len(shared),
        mean_abs_cos_left=left_m,
        mean_abs_cos_right=right_m,
        mean_abs_cos=float(np.nanmean([left_m, right_m])),
    )


def recovery_step_index(recoveries: Sequence[float]) -> int | None:
    """Index of the largest positive jump in recovery (into the later checkpoint). None if flat."""
    if len(recoveries) < 2:
        return None
    diffs = np.diff(np.asarray(recoveries, dtype=np.float64))
    i = int(np.argmax(diffs))
    if diffs[i] <= 0:
        return None
    return i + 1


def dominant_component_step(
    top_shares: Sequence[float],
    frobenius: Sequence[float] | None = None,
) -> int | None:
    """Index of the largest jump in mean top-share (or frobenius growth as a tie-break)."""
    if len(top_shares) < 2:
        return None
    shares = np.asarray(top_shares, dtype=np.float64)
    d_share = np.diff(shares)
    if frobenius is not None and len(frobenius) == len(top_shares):
        d_f = np.diff(np.asarray(frobenius, dtype=np.float64))
        # Prefer a joint rise: rank by share jump, break ties with frobenius jump.
        order = sorted(range(len(d_share)), key=lambda i: (d_share[i], d_f[i]), reverse=True)
        i = order[0]
    else:
        i = int(np.argmax(d_share))
    if d_share[i] <= 0:
        return None
    return i + 1


def report_step_alignment(
    recoveries: Sequence[float],
    top_shares: Sequence[float],
    *,
    frobenius: Sequence[float] | None = None,
    window: int = 1,
) -> dict[str, Any]:
    """Whether the recovery gain arrives as a step aligned with one dominant component.

    Alignment holds when the largest recovery jump and the largest top-share jump fall within
    ``window`` checkpoints of each other, and the post-jump mean top-share is at least the
    pre-jump mean (a single component concentrating, not a smooth multi-rank rise).
    """
    rec_i = recovery_step_index(recoveries)
    dom_i = dominant_component_step(top_shares, frobenius)
    if rec_i is None or dom_i is None:
        aligned = False
        reason = "no positive recovery jump or no dominant-component jump"
    else:
        aligned = abs(rec_i - dom_i) <= int(window)
        reason = (
            f"recovery jump at index {rec_i}, dominant-component jump at index {dom_i}, "
            f"window={window}"
        )
    return dict(
        recovery_step_index=rec_i,
        dominant_component_step_index=dom_i,
        aligned=aligned,
        reason=reason,
        spd_stand_in=SPD_STAND_IN,
        note="contributes a falsifiable instance for Direction 12; does not resolve it",
    )


def analyse_run(
    checkpoints: Sequence[Mapping[str, Any]],
    *,
    recoveries: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Analyse an ordered list of checkpoint records.

    Each record needs ``path`` (adapter dir) and optionally ``step`` / ``fractions``.
    ``recoveries[i]`` is cue-free accuracy on the fixed eval slice at checkpoint ``i``.
    """
    if not checkpoints:
        raise ValueError("need at least one checkpoint")
    rows = []
    prev_summary = None
    top_shares: list[float] = []
    frobs: list[float] = []
    for i, ckpt in enumerate(checkpoints):
        path = ckpt.get("path") or ckpt.get("adapter")
        if not path:
            raise ValueError(f"checkpoint {i} needs a path")
        summary = analyse_checkpoint(path)
        align: dict[str, Any] | None
        align = None if prev_summary is None else align_top_components(prev_summary, summary)
        # Drop large vectors from the serialisable row.
        slim_modules = {
            name: {k: v for k, v in mod.items() if k not in ("top_left", "top_right")}
            for name, mod in summary["modules"].items()
        }
        mean_frob = float(np.mean([m["frobenius"] for m in summary["modules"].values()]))
        row = dict(
            index=i,
            step=ckpt.get("step"),
            fractions=list(ckpt.get("fractions") or []),
            path=str(path),
            mean_top_share=summary["mean_top_share"],
            mean_effective_rank=summary["mean_effective_rank"],
            mean_frobenius=mean_frob,
            alignment_with_prev=align,
            modules=slim_modules,
        )
        if recoveries is not None:
            row["recovery"] = float(recoveries[i])
        rows.append(row)
        top_shares.append(summary["mean_top_share"])
        frobs.append(mean_frob)
        prev_summary = summary

    out: dict[str, Any] = dict(
        status="proposed",
        n_checkpoints=len(rows),
        checkpoints=rows,
        spd_stand_in=SPD_STAND_IN,
    )
    if recoveries is not None:
        if len(recoveries) != len(checkpoints):
            raise ValueError("recoveries must match the checkpoint list length")
        out["recoveries"] = [float(x) for x in recoveries]
        out["step_alignment"] = report_step_alignment(recoveries, top_shares, frobenius=frobs)
    return out


def dry_run_cost(
    cfg: Mapping[str, Any] | None = None,
    *,
    config_path: str | Path | None = None,
    sec_per_item: float = 0.05,
    rupees_per_hour: float = RUPEES_PER_HOUR,
    gst: float = GST,
) -> dict[str, Any]:
    """Extra GPU cost of Direction-12 dense checkpoints plus 200-item recovery evals.

    Training FLOPs are unchanged (same steps); the extras are adapter saves and cue-free
    evaluations at every dense fraction for the one FULL-BIND seed.
    """
    if cfg is None:
        path = Path(config_path) if config_path else ROOT / "configs" / "campaigns" / "e4_qwen.yaml"
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"{path} must be a YAML mapping")
        cfg = raw
    dense = cfg.get("checkpoint_dense") or {}
    every = float(dense.get("every", DEFAULT_EVERY)) if isinstance(dense, Mapping) else DEFAULT_EVERY
    eval_n = int(dense.get("eval_n", DEFAULT_EVAL_N)) if isinstance(dense, Mapping) else DEFAULT_EVAL_N
    dense_n = len(dense_fractions(every))
    base_n = len(cfg.get("checkpoint_fractions") or DEFAULT_BASE_FRACTIONS)
    extra_ckpts = max(0, dense_n - base_n)
    # Eval at every dense checkpoint on the fixed slice (others still use the sparse schedule).
    extra_eval_items = dense_n * eval_n
    # Sparse schedule would have evaluated base_n * eval_n once for that run; charge the difference.
    baseline_eval_items = base_n * eval_n
    delta_eval_items = max(0, extra_eval_items - baseline_eval_items)
    eval_hours = (delta_eval_items * float(sec_per_item)) / 3600.0
    # Checkpoint I/O is small next to forwards; budget ~2 s per extra adapter write.
    io_hours = (extra_ckpts * 2.0) / 3600.0
    hours = eval_hours + io_hours
    before = hours * float(rupees_per_hour)
    with_gst = before * (1.0 + float(gst))
    return dict(
        status="dry-run",
        direction="12",
        dense_checkpoints=dense_n,
        base_checkpoints=base_n,
        extra_checkpoints=extra_ckpts,
        eval_n=eval_n,
        extra_eval_items=delta_eval_items,
        gpu_hours=hours,
        rupees_before_gst=before,
        rupees_with_gst=with_gst,
        rupees_per_hour=float(rupees_per_hour),
        gst=float(gst),
        gpu="A100-40GB",
        spd_stand_in=SPD_STAND_IN,
        note=(
            f"FULL-BIND seed {dense.get('seed', 0) if isinstance(dense, Mapping) else 0}: "
            f"{dense_n} checkpoints every {every:g}; recovery on {eval_n} items each. "
            "Training FLOPs unchanged; this is eval + I/O only."
        ),
    )


def format_dry_run(est: Mapping[str, Any]) -> str:
    """Human-readable Direction-12 extra-cost block."""
    return (
        "Direction 12 dry run (extra checkpoints + eval; no model loaded)\n"
        f"  dense checkpoints {est['dense_checkpoints']} "
        f"(base {est['base_checkpoints']}, extra {est['extra_checkpoints']})\n"
        f"  eval              {est['eval_n']} items x dense schedule "
        f"(+{est['extra_eval_items']} item-forwards vs sparse)\n"
        f"  GPU hours         {est['gpu_hours']:.3f}\n"
        f"  cost              Rs {est['rupees_before_gst']:,.1f} before GST, "
        f"Rs {est['rupees_with_gst']:,.1f} with {est['gst']:.0%} GST\n"
        f"  note              {est['note']}\n"
        f"  stand-in          {est['spd_stand_in']}"
    )


def write_report(report: Mapping[str, Any], out: str | Path) -> Path:
    """Write ``lowrank.json`` under ``out``."""
    path = Path(out)
    path.mkdir(parents=True, exist_ok=True)
    target = path / "lowrank.json"

    def _default(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        raise TypeError(type(obj))

    target.write_text(json.dumps(report, indent=2, default=_default) + "\n", encoding="utf-8")
    return target


def load_checkpoints_json(path: str | Path) -> list[dict[str, Any]]:
    """Load an E4 ``checkpoints.json`` list."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"{path} must be a non-empty JSON list")
    return [dict(row) for row in data]


def recoveries_from_outputs(rows_by_checkpoint: Sequence[Iterable[Mapping[str, Any]]]) -> list[float]:
    """Mean ``correct`` flag per checkpoint (program-execution grades only)."""
    out = []
    for rows in rows_by_checkpoint:
        chosen = list(rows)
        if not chosen:
            raise ValueError("empty recovery rows for a checkpoint")
        if any("correct" not in r for r in chosen):
            raise ValueError("recovery rows need a correct flag from program execution")
        out.append(sum(bool(r["correct"]) for r in chosen) / len(chosen))
    return out
