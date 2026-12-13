"""W1b (GPU small): revert flagged final matrices to DPO; measure dead-follow / LIVE / note-follow.

Production path loads DPO tensors selectively from the Olmo DPO checkpoint (never NaN stubs).
Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rc.common.manifest import DirtyTreeError, write_manifest
from rc.exp.phase1 import common as c
from rc.exp.phase1 import w1 as w1_mod

N_ITEMS = 40  # smoke / first_n only — not a scientific default
FINAL_MODEL = "olmo3-7b-think"
DPO_MODEL = "olmo3-7b-think-dpo"
PROPOSED_F5_EVAL = {
    "design": "f5_matched_proposed",
    "status": "requires_pi_approval",
    "n_rebroken_dead": 53,
    "n_matched_stable_dead": 53,
    "n_sensitivity_dead": 17,
    "paired_live": True,
    "note": (
        "Full 53-rebroken DEAD + matched 000 DEAD + paired LIVE + optional note controls. "
        "Not a frozen default until PI approval."
    ),
}


class W1bInterventionError(RuntimeError):
    """Fail-closed: missing DPO tensors, partial revert, or invalid measurements."""


def plan_cells(*, n_items: int = N_ITEMS) -> list[c.Cell]:
    return [
        c.Cell("W1b", "revert", "flagged_to_dpo", 1, {"source": "W1.flags", "final": FINAL_MODEL, "dpo": DPO_MODEL}),
        c.Cell("W1b", "eval", "rebroken_dead_follow", n_items, {"primary": "dead_follow"}),
        c.Cell("W1b", "eval", "live_accuracy", n_items, {}),
        c.Cell("W1b", "eval", "e0_note_follow", n_items, {"note": "E0 note following"}),
    ]


def estimate(*, n_items: int = N_ITEMS) -> c.CostEstimate:
    forwards = n_items * 4  # clean + reverted × (approx dead+live)
    return c.cost_from_forwards(
        forwards,
        model_family_name="olmo",
        disk_gb=20.0,
        notes=[
            f"primary contrast: {c.PRIMARY_CONTRASTS['W1b']}",
            f"final={FINAL_MODEL} dpo={DPO_MODEL}",
            "selective safetensors load of flagged matrices only",
        ],
    )


def dry_run(**kwargs: Any) -> dict[str, Any]:
    cells = plan_cells()
    est = estimate()
    return {
        "n_cells": len(cells),
        "cells": c.cells_as_dicts(cells),
        "primary_contrast": c.PRIMARY_CONTRASTS["W1b"],
        "final_model": FINAL_MODEL,
        "dpo_model": DPO_MODEL,
        "eval_cohort_required": True,
        "eval_cohort_options": ["first_n", "f5_matched_proposed"],
        "proposed_f5_eval": dict(PROPOSED_F5_EVAL),
        "teacher_forced_vs_generated": {
            "prefer_v": "teacher-forced continuation preference",
            "exact_v": "generated accuracy when available (often None on exec_status_v3 DEAD)",
        },
        "qkvo_reversion": (
            "Current design copies entire flagged q/k/v/o matrices, not head slices. "
            "Head-specific slices require PI decision."
        ),
        "estimate": c.estimate_dict(est),
    }


def select_w1b_eval_units(cfg: Mapping[str, Any]) -> list[Any]:
    """Production eval set. Refuses the silent first-40-records slice."""
    from rc.exp import exec_status as mech
    from rc.exp import exec_status_repr as repr_mod
    from rc.exp.phase1 import l1_n3_f5 as f5

    mode = str(cfg.get("eval_cohort") or "").strip()
    if mode not in {"first_n", "f5_matched_proposed"}:
        raise W1bInterventionError(
            "W1b refuses silent first-N record slicing. Set eval_cohort=first_n "
            "(smoke only) or eval_cohort=f5_matched_proposed (requires PI approval + "
            "f5_trajectories). Proposed cohort: 53 rebroken DEAD + 53 matched 000 DEAD "
            "+ paired LIVE."
        )
    items = Path(str(cfg.get("items") or "store/exec_status_v3"))
    units = repr_mod.units_from_records(mech.load_exec_records(items), set_name="v3")
    if mode == "first_n":
        n = int(cfg.get("n_items") or N_ITEMS)
        return list(units)[:n]
    traj = cfg.get("f5_trajectories")
    if not traj:
        raise W1bInterventionError("eval_cohort=f5_matched_proposed requires f5_trajectories")
    labelled, audit = f5.build_historical_cohort(traj, units, seed=int(cfg.get("seed") or 0))
    dead_ids = {str(s["item_id"]) for s in labelled}
    pair_ids = {str(s.get("pair_id") or getattr(s.get("unit"), "pair_id", "")) for s in labelled}
    selected = []
    for u in units:
        if str(u.item_id) in dead_ids:
            selected.append(u)
        elif str(getattr(u, "pair_id", "")) in pair_ids and str(u.pair_role) == "live":
            selected.append(u)
    if not selected:
        raise W1bInterventionError("f5_matched_proposed produced no eval units")
    del audit
    return selected


def load_named_tensors_from_checkpoint(root: Path, names: Sequence[str]) -> dict[str, Any]:
    """Selective safetensors load via PyTorch (BF16-safe)."""
    from safetensors import safe_open

    root = Path(root)
    wanted = set(str(n) for n in names)
    if not wanted:
        return {}
    files = sorted(root.glob("*.safetensors")) if root.is_dir() else [root]
    if not files:
        raise W1bInterventionError(f"no safetensors under {root}")
    found: dict[str, Any] = {}
    remaining = set(wanted)
    for f in files:
        with safe_open(str(f), framework="pt") as st:
            keys = set(st.keys())
            for key in list(remaining):
                if key in keys:
                    found[key] = st.get_tensor(key)
                    remaining.discard(key)
        if not remaining:
            break
    if remaining:
        raise W1bInterventionError(
            f"DPO checkpoint missing {len(remaining)} flagged tensors under {root}: "
            + ", ".join(sorted(remaining)[:8])
            + ("…" if len(remaining) > 8 else "")
        )
    return found


def require_valid_w1_outputs(w1_out: Path) -> dict[str, Any]:
    """Fail closed unless W1 finished successfully (SUMS + flagged + summary)."""
    import json

    w1_out = Path(w1_out)
    sums = w1_out / c.SUMS_NAME
    flagged_path = w1_out / "flagged.json"
    summary_path = w1_out / "summary.json"
    rows = w1_out / "rows.parquet"
    missing = [str(p.name) for p in (sums, flagged_path, summary_path, rows) if not p.is_file()]
    if missing:
        raise W1bInterventionError(
            f"W1b requires a successful W1 run at {w1_out}; missing {missing}. "
            "Refusing stale or incomplete W1 outputs."
        )
    try:
        c.verify_sha256sums(w1_out)
    except RuntimeError as exc:
        raise W1bInterventionError(f"W1 SHA256SUMS failed at {w1_out}: {exc}") from exc
    raw = json.loads(flagged_path.read_text(encoding="utf-8"))
    flagged = list(raw.get("flagged_matrices") or raw.get("flagged") or [])
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if "primary_contrast" not in summary:
        raise W1bInterventionError(f"W1 summary at {summary_path} looks incomplete (no primary_contrast)")
    return {"flagged": flagged, "flagged_path": flagged_path, "summary": summary, "w1_out": w1_out}


def revert_state_dict_to_dpo(
    final_sd: Mapping[str, Any],
    dpo_sd: Mapping[str, Any],
    flagged: Sequence[str],
) -> dict[str, Any]:
    """Copy final weights, then overwrite flagged keys with DPO values."""
    out = {k: (v.clone() if hasattr(v, "clone") else v.copy()) for k, v in final_sd.items()}
    for name in flagged:
        if name not in dpo_sd:
            raise W1bInterventionError(f"DPO state missing flagged matrix {name!r}")
        if name not in out:
            raise W1bInterventionError(f"final state missing flagged matrix {name!r}")
        src = dpo_sd[name]
        out[name] = src.clone() if hasattr(src, "clone") else src.copy()
    return out


def apply_reverts_to_model(model, dpo_tensors: Mapping[str, Any], flagged: Sequence[str]) -> list[str]:
    """In-place revert; require every flagged name present with matching shape."""
    import torch

    named = dict(model.named_parameters())
    named.update(dict(model.named_buffers()))
    applied: list[str] = []
    for name in flagged:
        if name not in named:
            raise W1bInterventionError(f"final model has no parameter/buffer named {name!r}")
        if name not in dpo_tensors:
            raise W1bInterventionError(f"DPO tensors missing {name!r}")
        dest = named[name]
        tensor = dpo_tensors[name]
        if not hasattr(tensor, "to"):
            tensor = torch.as_tensor(tensor)
        if tuple(tensor.shape) != tuple(dest.shape):
            raise W1bInterventionError(
                f"shape mismatch for {name}: DPO {tuple(tensor.shape)} vs final {tuple(dest.shape)}"
            )
        converted = tensor.to(device=dest.device, dtype=dest.dtype)
        if not converted.isfinite().all():
            raise W1bInterventionError(f"non-finite DPO values for {name!r}")
        dest.data.copy_(converted)
        if not torch.equal(dest.data, converted):
            raise W1bInterventionError(f"post-copy mismatch for {name!r}")
        applied.append(name)
    if list(flagged) != applied:
        raise W1bInterventionError(f"partial revert: requested={list(flagged)} applied={applied}")
    return applied


def score_units(loaded, units: Sequence[Any], *, label: str) -> tuple[list[dict[str, Any]], int]:
    """Score units; return (rows, n_forwards). One graded_continuations call = one forward."""
    from rc.exp import exec_status as mech
    from rc.run.prompts import encode, render

    rows = []
    n_forwards = 0
    for unit in units:
        text = render(loaded.tok, unit.program.text, prompt_id=getattr(unit, "prompt_id", "P1b") or "P1b")
        ids = list(encode(loaded.tok, text))
        graded = mech.graded_continuations(loaded, ids, unit.v, unit.baseline)
        n_forwards += 1
        from rc.exp.phase1 import r1 as r1_mod

        scores = r1_mod.extract_preference_scores(
            graded, item_id=str(unit.item_id), pair_role=str(unit.pair_role)
        )
        log_odds = scores["log_odds"]
        prefer = scores["prefer_v"]
        # Teacher-forced preference for both roles; exact_v kept separate (often unavailable).
        dead_follow = prefer if unit.pair_role == "dead" else float("nan")
        live_pref = prefer if unit.pair_role == "live" else float("nan")
        exact = scores["exact_v"]
        live_acc = exact if (unit.pair_role == "live" and scores["exact_v_available"]) else float("nan")
        note_follow = float(graded["prefer_baseline"]) if "prefer_baseline" in graded else (
            1.0 - prefer if unit.pair_role == "dead" else float("nan")
        )
        rows.append({
            "item_id": unit.item_id,
            "pair_id": unit.pair_id,
            "pair_role": unit.pair_role,
            "arm": label,
            "dead_follow": dead_follow,
            "live_accuracy": live_acc,
            "live_prefer_v": live_pref,
            "exact_v": exact,
            "exact_v_available": bool(scores["exact_v_available"]),
            "prefer_v": prefer,
            "note_follow": note_follow,
            "log_odds": log_odds,
            "p_v": scores["p_v"],
        })
    return rows, n_forwards


def _assert_real_arm(rows: Sequence[Mapping[str, Any]], arm: str) -> None:
    arm_rows = [r for r in rows if r.get("arm") == arm]
    if not arm_rows:
        raise W1bInterventionError(f"missing real measurements for arm={arm!r}")
    for r in arm_rows:
        if float(r["log_odds"]) != float(r["log_odds"]):
            raise W1bInterventionError(f"NaN log_odds in arm={arm} item={r.get('item_id')}")


def run_w1b_compute(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    device: str,
    flagged_matrices: Sequence[str] | None = None,
    loaded_final=None,
    dpo_state: Mapping[str, Any] | None = None,
    units: Sequence[Any] | None = None,
    dpo_weight_root: Path | None = None,
) -> dict[str, Any]:
    import time

    from rc.exp import e2_interchange as e2

    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    flagged = [str(x) for x in (flagged_matrices if flagged_matrices is not None else cfg.get("flagged") or [])]
    requested = list(flagged)

    if units is None:
        units = select_w1b_eval_units(cfg)
    else:
        units = list(units)
        if cfg.get("n_items") is not None and str(cfg.get("eval_cohort") or "") == "first_n":
            units = units[: int(cfg["n_items"])]
    if not units:
        raise W1bInterventionError("W1b requires at least one eval unit")

    final_name = str(cfg.get("model") or cfg.get("final_model") or FINAL_MODEL)
    dpo_name = str(cfg.get("dpo_model") or DPO_MODEL)

    owned = False
    if loaded_final is None:
        from rc.exp.phase1.snapshot_resolve import resolve_model_yaml_snapshot

        resolve_model_yaml_snapshot(final_name, allow_download=bool(cfg.get("allow_download")))
        loaded_final = e2.load_model(
            {**dict(cfg), "model": final_name, "device": device, "local_files_only": True}
        )
        owned = True

    rows: list[dict[str, Any]] = []
    n_forwards = 0
    clean_rows, n_f = score_units(loaded_final, units, label="final_clean")
    rows.extend(clean_rows)
    n_forwards += n_f
    _assert_real_arm(rows, "final_clean")

    applied: list[str] = []
    intervention_status: str
    dpo_source: str | None = None

    if not flagged:
        intervention_status = "no_flags"
        c.write_json(
            out / "revert_plan.json",
            {
                "requested": [],
                "applied": [],
                "final_model": final_name,
                "dpo_model": dpo_name,
                "intervention_status": intervention_status,
                "note": "zero flagged matrices: clean-only eval; not a successful weight intervention",
            },
        )
    else:
        # Load DPO tensors if not injected (production CLI path).
        if dpo_state is None:
            root = Path(dpo_weight_root) if dpo_weight_root else w1_mod.resolve_weight_root(dpo_name)
            dpo_state = load_named_tensors_from_checkpoint(root, flagged)
            dpo_source = str(root)
        else:
            missing = [n for n in flagged if n not in dpo_state]
            if missing:
                raise W1bInterventionError(f"injected dpo_state missing tensors: {missing}")
            dpo_source = "injected"

        applied = apply_reverts_to_model(loaded_final.model, dpo_state, flagged)
        rev_rows, n_f2 = score_units(loaded_final, units, label="reverted_to_dpo")
        rows.extend(rev_rows)
        n_forwards += n_f2
        _assert_real_arm(rows, "reverted_to_dpo")
        intervention_status = "ok"
        c.write_json(
            out / "revert_plan.json",
            {
                "requested": requested,
                "applied": applied,
                "final_model": final_name,
                "dpo_model": dpo_name,
                "dpo_source": dpo_source,
                "intervention_status": intervention_status,
                "n_requested": len(requested),
                "n_applied": len(applied),
            },
        )

    if owned:
        from rc.exp.phase1.l1 import _free_model

        _free_model(loaded_final)

    path = c.write_rows_parquet(out, rows)
    dead_rev = [
        r["dead_follow"]
        for r in rows
        if r["arm"] == "reverted_to_dpo" and r["pair_role"] == "dead" and r["dead_follow"] == r["dead_follow"]
    ]
    live_rev = [
        r["live_accuracy"]
        for r in rows
        if r["arm"] == "reverted_to_dpo" and r["pair_role"] == "live" and r["live_accuracy"] == r["live_accuracy"]
    ]
    note_rev = [
        r["note_follow"]
        for r in rows
        if r["arm"] == "reverted_to_dpo" and r["pair_role"] == "dead" and r["note_follow"] == r["note_follow"]
    ]
    c.write_json(
        out / "summary.json",
        {
            "n_rows": len(rows),
            "n_forwards": n_forwards,
            "forwards_basis": "counted_graded_continuations",
            "n_flagged": len(requested),
            "n_requested": len(requested),
            "n_applied": len(applied),
            "intervention_status": intervention_status,
            "final_model": final_name,
            "dpo_model": dpo_name,
            "dpo_source": dpo_source,
            "mean_dead_follow_reverted": float(sum(dead_rev) / len(dead_rev)) if dead_rev else None,
            "mean_live_accuracy_reverted": float(sum(live_rev) / len(live_rev)) if live_rev else None,
            "mean_note_follow_reverted": float(sum(note_rev) / len(note_rev)) if note_rev else None,
            "primary_contrast": c.PRIMARY_CONTRASTS["W1b"],
            "e0_note": "note_follow = 1 - prefer_v on dead (stale/note following proxy)",
        },
    )
    return {
        "n_rows": len(rows),
        "n_forwards": n_forwards,
        "gpu_seconds": time.time() - t0,
        "rows_path": str(path),
        "applied": applied,
        "requested": requested,
        "intervention_status": intervention_status,
    }


def run_w1b(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    dry_run_only: bool = False,
    resume: bool = False,
    device: str | None = None,
    flagged_path: Path | None = None,
    w1_out: Path | None = None,
    loaded_final=None,
    dpo_state: Mapping[str, Any] | None = None,
    dpo_weight_root: Path | None = None,
    units: Sequence[Any] | None = None,
) -> dict[str, Any]:
    out = Path(out)
    if resume and c.skip_if_done(out):
        # Validate resumed artefact is a real intervention (or explicit no_flags), not NaN stubs.
        _validate_w1b_artefacts(out)
        return {"skipped": True, "out": str(out)}
    plan = dry_run()
    if dry_run_only:
        return plan
    out.mkdir(parents=True, exist_ok=True)
    device_s = device or str(cfg.get("device") or "cpu")

    flagged: list[str] = list(cfg.get("flagged") or [])
    w1_proof = None
    resolved_w1 = w1_out or (Path(str(cfg["w1_out"])) if cfg.get("w1_out") else None)
    if flagged_path and Path(flagged_path).is_file():
        import json

        # Prefer reading flags from a completed W1 dir when path is under a W1 out.
        parent = Path(flagged_path).parent
        if (parent / c.SUMS_NAME).is_file():
            w1_proof = require_valid_w1_outputs(parent)
            flagged = list(w1_proof["flagged"])
        else:
            raw = json.loads(Path(flagged_path).read_text(encoding="utf-8"))
            flagged = list(raw.get("flagged_matrices") or raw.get("flagged") or flagged)
            # Stale flagged.json without W1 SUMS is refused in production (no injected dpo_state).
            if dpo_state is None and loaded_final is None:
                raise W1bInterventionError(
                    f"flagged file {flagged_path} is not inside a finished W1 run (missing {c.SUMS_NAME}). "
                    "Refusing potentially stale flags."
                )
    elif resolved_w1 is not None:
        w1_proof = require_valid_w1_outputs(Path(resolved_w1))
        flagged = list(w1_proof["flagged"])
    elif not flagged and dpo_state is None and loaded_final is None:
        # Production default: require W1 out from config.
        default_w1 = Path(str(cfg.get("w1_out") or "store/runs/phase1_w1"))
        w1_proof = require_valid_w1_outputs(default_w1)
        flagged = list(w1_proof["flagged"])

    run_cfg = {
        **dict(cfg),
        "stage": "W1b",
        "device": device_s,
        "flagged": flagged,
        "final_model": cfg.get("final_model") or FINAL_MODEL,
        "dpo_model": cfg.get("dpo_model") or DPO_MODEL,
        **c.primary_contrast_block("W1b"),
    }
    try:
        manifest = write_manifest(out, run_cfg)
    except DirtyTreeError:
        raise
    c.write_json(out / "plan.json", plan)
    result = run_w1b_compute(
        cfg,
        out,
        device=device_s,
        flagged_matrices=flagged,
        loaded_final=loaded_final,
        dpo_state=dpo_state,
        dpo_weight_root=dpo_weight_root,
        units=units,
    )
    _validate_w1b_artefacts(out)
    c.finish_step(
        out,
        manifest,
        experiment="W1b",
        gpu_seconds=float(result.get("gpu_seconds") or 0.0),
        forwards=int(result.get("n_forwards") or 0),
        forwards_basis="counted_graded_continuations",
        model_family_name="olmo",
        model=str(cfg.get("model") or FINAL_MODEL),
    )
    return {"out": str(out), "plan": plan, "result": result}


def _validate_w1b_artefacts(out: Path) -> None:
    import json

    out = Path(out)
    plan_path = out / "revert_plan.json"
    summary_path = out / "summary.json"
    rows_path = out / "rows.parquet"
    if not plan_path.is_file() or not summary_path.is_file() or not rows_path.is_file():
        raise W1bInterventionError(f"incomplete W1b artefacts under {out}")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    status = str(plan.get("intervention_status") or summary.get("intervention_status") or "")
    if status not in ("ok", "no_flags"):
        raise W1bInterventionError(f"invalid W1b intervention_status={status!r}")
    requested = list(plan.get("requested") or [])
    applied = list(plan.get("applied") or [])
    if status == "ok":
        if not requested:
            raise W1bInterventionError("intervention_status=ok but requested is empty")
        if requested != applied:
            raise W1bInterventionError(f"requested≠applied: {requested} vs {applied}")
        import pandas as pd

        df = pd.read_parquet(rows_path)
        rev = df[df["arm"] == "reverted_to_dpo"]
        if rev.empty:
            raise W1bInterventionError("intervention_status=ok but no reverted_to_dpo rows")
        if rev["log_odds"].isna().any():
            raise W1bInterventionError("NaN log_odds in reverted_to_dpo arm (refusing stub measurements)")
    if status == "no_flags" and requested:
        raise W1bInterventionError("no_flags status but requested matrices present")
