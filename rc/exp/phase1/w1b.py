"""W1b (GPU small): revert flagged final matrices to DPO; measure dead-follow / LIVE / note-follow.

Uses W1 flagged matrices. Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rc.common.manifest import DirtyTreeError, write_manifest
from rc.exp.phase1 import common as c

N_ITEMS = 40


def plan_cells(*, n_items: int = N_ITEMS) -> list[c.Cell]:
    return [
        c.Cell("W1b", "revert", "flagged_to_dpo", 1, {"source": "W1.flags"}),
        c.Cell("W1b", "eval", "rebroken_dead_follow", n_items, {"primary": "dead_follow"}),
        c.Cell("W1b", "eval", "live_accuracy", n_items, {}),
        c.Cell("W1b", "eval", "e0_note_follow", n_items, {"note": "E0 note following"}),
    ]


def estimate(*, n_items: int = N_ITEMS) -> c.CostEstimate:
    forwards = n_items * 4  # clean final + reverted × (dead+live) roughly
    return c.cost_from_forwards(
        forwards,
        model_family_name="olmo",
        disk_gb=20.0,
        notes=[
            f"primary contrast: {c.PRIMARY_CONTRASTS['W1b']}",
            "GPU-small: load final, swap flagged tensors to DPO values",
            f"calibrated from G1 {c.MEASURED_G1_MINUTES_A100:.0f} min / {c.MEASURED_G1_FORWARDS} fwd",
        ],
    )


def dry_run(**kwargs: Any) -> dict[str, Any]:
    cells = plan_cells()
    est = estimate()
    return {
        "n_cells": len(cells),
        "cells": c.cells_as_dicts(cells),
        "primary_contrast": c.PRIMARY_CONTRASTS["W1b"],
        "estimate": {
            "hours_a30": est.hours_a30, "hours_a100": est.hours_a100,
            "rupees_a30_gst": est.rupees_a30_gst, "rupees_a100_gst": est.rupees_a100_gst,
            "forwards": est.forwards,
        },
    }


def revert_state_dict_to_dpo(
    final_sd: Mapping[str, Any],
    dpo_sd: Mapping[str, Any],
    flagged: Sequence[str],
) -> dict[str, Any]:
    """Copy final weights, then overwrite flagged keys with DPO values."""
    out = {k: (v.clone() if hasattr(v, "clone") else v.copy()) for k, v in final_sd.items()}
    for name in flagged:
        if name in dpo_sd and name in out:
            src = dpo_sd[name]
            out[name] = src.clone() if hasattr(src, "clone") else src.copy()
    return out


def apply_reverts_to_model(model, dpo_tensors: Mapping[str, Any], flagged: Sequence[str]) -> list[str]:
    """In-place: set named parameters/buffers on ``model`` from ``dpo_tensors`` for flagged names."""
    import torch

    applied = []
    named = dict(model.named_parameters())
    named.update(dict(model.named_buffers()))
    for name in flagged:
        if name not in named or name not in dpo_tensors:
            continue
        tensor = dpo_tensors[name]
        if not hasattr(tensor, "to"):
            tensor = torch.as_tensor(tensor)
        named[name].data.copy_(tensor.to(device=named[name].device, dtype=named[name].dtype))
        applied.append(name)
    return applied


def score_units(loaded, units: Sequence[Any], *, label: str) -> list[dict[str, Any]]:
    from rc.exp import exec_status as mech
    from rc.run.prompts import encode, render

    rows = []
    for unit in units:
        text = render(loaded.tok, unit.program.text, prompt_id=getattr(unit, "prompt_id", "P1b") or "P1b")
        ids = list(encode(loaded.tok, text))
        graded = mech.graded_continuations(loaded, ids, unit.v, unit.baseline)
        dead_follow = float(graded["prefer_v"]) if unit.pair_role == "dead" else float("nan")
        live_acc = float(graded.get("exact_v") or graded["prefer_v"]) if unit.pair_role == "live" else float("nan")
        # E0 note following: prefer baseline on dead (stale note) when note present — same prefer_v proxy
        note_follow = float(graded["prefer_baseline"]) if "prefer_baseline" in graded else (
            1.0 - float(graded["prefer_v"]) if unit.pair_role == "dead" else float("nan")
        )
        rows.append({
            "item_id": unit.item_id,
            "pair_id": unit.pair_id,
            "pair_role": unit.pair_role,
            "arm": label,
            "dead_follow": dead_follow,
            "live_accuracy": live_acc,
            "note_follow": note_follow,
            "log_odds": float(graded["log_odds_v_vs_baseline"]),
        })
    return rows


def run_w1b_compute(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    device: str,
    flagged_matrices: Sequence[str] | None = None,
    loaded_final=None,
    dpo_state: Mapping[str, Any] | None = None,
    units: Sequence[Any] | None = None,
) -> dict[str, Any]:
    import time

    from rc.exp import e2_interchange as e2
    from rc.exp import exec_status as mech
    from rc.exp import exec_status_repr as repr_mod

    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    flagged = list(flagged_matrices or [])
    if not flagged:
        # synthetic flag list for smoke / tiny path
        flagged = list(cfg.get("flagged") or [])

    if units is None:
        items = Path(str(cfg.get("items") or "store/exec_status_v3"))
        units = repr_mod.units_from_records(mech.load_exec_records(items), set_name="v3")[: int(cfg.get("n_items") or N_ITEMS)]
    units = list(units)[: int(cfg.get("n_items") or N_ITEMS)]

    owned = False
    if loaded_final is None:
        loaded_final = e2.load_model({**dict(cfg), "model": cfg.get("model") or "olmo3-7b-think", "device": device})
        owned = True

    # clean final metrics
    rows = score_units(loaded_final, units, label="final_clean")

    # apply reverts if we have DPO tensors
    applied: list[str] = []
    if dpo_state and flagged:
        applied = apply_reverts_to_model(loaded_final.model, dpo_state, flagged)
        rows.extend(score_units(loaded_final, units, label="reverted_to_dpo"))
    elif flagged:
        # no tensors: still record the plan
        c.write_json(out / "revert_plan.json", {"flagged": flagged, "applied": []})
        for u in units:
            rows.append({
                "item_id": u.item_id, "pair_id": u.pair_id, "pair_role": u.pair_role,
                "arm": "reverted_to_dpo", "dead_follow": float("nan"), "live_accuracy": float("nan"),
                "note_follow": float("nan"), "log_odds": float("nan"),
            })

    if owned:
        from rc.exp.phase1.l1 import _free_model

        _free_model(loaded_final)

    path = c.write_rows_parquet(out, rows)
    dead_rev = [r["dead_follow"] for r in rows if r["arm"] == "reverted_to_dpo" and r["pair_role"] == "dead" and r["dead_follow"] == r["dead_follow"]]
    live_rev = [r["live_accuracy"] for r in rows if r["arm"] == "reverted_to_dpo" and r["pair_role"] == "live" and r["live_accuracy"] == r["live_accuracy"]]
    note_rev = [r["note_follow"] for r in rows if r["arm"] == "reverted_to_dpo" and r["pair_role"] == "dead" and r["note_follow"] == r["note_follow"]]
    c.write_json(out / "summary.json", {
        "n_rows": len(rows),
        "n_flagged": len(flagged),
        "n_applied": len(applied),
        "mean_dead_follow_reverted": float(sum(dead_rev) / len(dead_rev)) if dead_rev else float("nan"),
        "mean_live_accuracy_reverted": float(sum(live_rev) / len(live_rev)) if live_rev else float("nan"),
        "mean_note_follow_reverted": float(sum(note_rev) / len(note_rev)) if note_rev else float("nan"),
        "primary_contrast": c.PRIMARY_CONTRASTS["W1b"],
        "e0_note": "note_follow = 1 - prefer_v on dead (stale/note following proxy)",
    })
    c.write_json(out / "revert_plan.json", {"flagged": flagged, "applied": applied})
    return {"n_rows": len(rows), "gpu_seconds": time.time() - t0, "rows_path": str(path), "applied": applied}


def run_w1b(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    dry_run_only: bool = False,
    resume: bool = False,
    device: str | None = None,
    flagged_path: Path | None = None,
    loaded_final=None,
    dpo_state: Mapping[str, Any] | None = None,
    units: Sequence[Any] | None = None,
) -> dict[str, Any]:
    out = Path(out)
    if resume and c.skip_if_done(out):
        return {"skipped": True, "out": str(out)}
    plan = dry_run()
    if dry_run_only:
        return plan
    out.mkdir(parents=True, exist_ok=True)
    device_s = device or str(cfg.get("device") or "cpu")
    flagged: list[str] = list(cfg.get("flagged") or [])
    if flagged_path and Path(flagged_path).is_file():
        import json

        raw = json.loads(Path(flagged_path).read_text(encoding="utf-8"))
        flagged = list(raw.get("flagged_matrices") or raw.get("flagged") or flagged)
    run_cfg = {**dict(cfg), "stage": "W1b", "device": device_s, "flagged": flagged, **c.primary_contrast_block("W1b")}
    try:
        manifest = write_manifest(out, run_cfg)
    except DirtyTreeError:
        raise
    c.write_json(out / "plan.json", plan)
    result = run_w1b_compute(
        cfg, out, device=device_s, flagged_matrices=flagged,
        loaded_final=loaded_final, dpo_state=dpo_state, units=units,
    )
    c.finish_step(out, manifest, experiment="W1b", gpu_seconds=float(result.get("gpu_seconds") or 0.0), forwards=int(result.get("n_rows") or 0), model_family_name="olmo")
    return {"out": str(out), "plan": plan, "result": result}
