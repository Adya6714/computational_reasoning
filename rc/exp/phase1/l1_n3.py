"""L1 N3: gate vs payload — restore DPO behaviour into final on re-broken items.

Items: re-broken (SFT follows, DPO fixed, final follows) + never-followed controls,
labelled from measured checkpoint prefer_v on identical item IDs (not pair_role/tier heuristics).

Patch DPO→final at (a) assign residual every 2nd layer, (b) top fetch heads at answer,
(c) disjoint random resid layers and (d) disjoint random attention heads.
Primary = share of DPO behaviour restored (finite-only mean of defined shares).

Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rc.common.manifest import DirtyTreeError, write_manifest
from rc.exp.phase1 import common as c
from rc.exp.phase1 import l1 as l1_mod
from rc.exp.phase1 import l1_pipeline as pipe

N_ITEMS = 80


def dpo_restore_share(*, clean_final: float, clean_dpo: float, patched: float) -> float:
    """Fraction of (DPO - final) gap closed by the patch. 1 = full DPO restore. NaN if undefined."""
    return float(pipe.dpo_restore_share_detailed(
        clean_final=clean_final, clean_dpo=clean_dpo, patched=patched
    )["dpo_restore_share"])


def rule_label_rebroken(units: Sequence[Any]) -> list[dict[str, Any]]:
    """REMOVED from production. Pair_role/tier heuristics are not scientific labels.

    Raise so callers cannot silently use the old API. Use ``label_units_from_checkpoints``.
    """
    raise pipe.L1PipelineError(
        "rule_label_rebroken(pair_role/tier) removed from production. "
        "Use label_units_from_checkpoints / classify_l1n3_tag with measured prefer_v "
        f"(transition table: {pipe.L1N3_TRANSITION_TABLE})"
    )


def plan_cells(*, n_items: int = N_ITEMS, n_layers: int = 16) -> list[c.Cell]:
    return [
        c.Cell("L1n3", "select", "rebroken_plus_controls", n_items, {
            "rebroken": "SFT follows, DPO fixed, final follows (measured prefer_v)",
        }),
        c.Cell("L1n3", "patch_a", "assign_resid_every2", n_items * n_layers, {"primary": "dpo_restore_share"}),
        c.Cell("L1n3", "patch_b", "fetch_heads_answer", n_items, {"site": "attn_z"}),
        c.Cell("L1n3", "patch_c_resid", "random_resid_layers", n_items * n_layers, {"matched": "layer_count", "disjoint": True}),
        c.Cell("L1n3", "patch_c_heads", "random_attn_heads", n_items, {"matched": "cardinality", "disjoint": True}),
    ]


def estimate(*, n_items: int = N_ITEMS, n_layers: int = 16) -> c.CostEstimate:
    # SFT+DPO+final prefer_v labeling + donor cache + recipient patches (4 arms)
    forwards = n_items * (3 + 1 + n_layers + 1 + n_layers + 1)
    return c.cost_from_forwards(
        forwards,
        model_family_name="olmo",
        disk_gb=30.0,
        notes=[
            f"primary contrast: {c.PRIMARY_CONTRASTS['L1n3']}",
            f"forwards≈{forwards}",
            "requires SFT+DPO+final loaded for checkpoint labeling",
            "random resid and attn controls counted separately",
        ],
    )


def dry_run(**kwargs: Any) -> dict[str, Any]:
    cells = plan_cells()
    est = estimate()
    return {
        "n_cells": len(cells),
        "cells": c.cells_as_dicts(cells),
        "primary_contrast": c.PRIMARY_CONTRASTS["L1n3"],
        "transition_table": list(pipe.L1N3_TRANSITION_TABLE),
        "checkpoint_stages": list(pipe.L1N3_CHECKPOINT_STAGES),
        "estimate": {
            "hours_a30": est.hours_a30,
            "hours_a100": est.hours_a100,
            "rupees_a30_gst": est.rupees_a30_gst,
            "rupees_a100_gst": est.rupees_a100_gst,
            "forwards": est.forwards,
            "notes": est.notes,
        },
    }


def run_l1n3_compute(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    device: str,
    loaded_by_stage: Mapping[str, Any] | None = None,
    units: Sequence[Any] | None = None,
    n_items: int = N_ITEMS,
    prefer_v_override: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, Any]:
    import time

    from rc.exp import e2_interchange as e2
    from rc.exp import exec_status as mech
    from rc.exp import exec_status_repr as repr_mod
    from rc.run.prompts import encode, render

    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if units is None:
        items = Path(str(cfg.get("items") or "store/exec_status_v3"))
        units = repr_mod.units_from_records(mech.load_exec_records(items), set_name="v3")
    units = list(units)

    def load(name: str):
        if loaded_by_stage and name in loaded_by_stage:
            return loaded_by_stage[name], False
        from rc.exp.phase1.snapshot_resolve import resolve_model_yaml_snapshot

        resolve_model_yaml_snapshot(name, allow_download=bool(cfg.get("allow_download")))
        return e2.load_model(
            {**dict(cfg), "model": name, "device": device, "local_files_only": True}
        ), True

    # --- Checkpoint-measured labels (fail closed if stages unavailable) ---
    owned_label: list[Any] = []
    stages_needed = list(pipe.L1N3_CHECKPOINT_STAGES)
    stage_models: dict[str, Any] = {}
    if prefer_v_override is None:
        for name in stages_needed:
            m, owned = load(name)
            stage_models[name] = m
            if owned:
                owned_label.append(m)
    else:
        # Tests may inject prefer_v; still need DPO+final for patching.
        for name in ("olmo3-7b-think-dpo", "olmo3-7b-think"):
            m, owned = load(name)
            stage_models[name] = m
            if owned:
                owned_label.append(m)
        for name in stages_needed:
            stage_models.setdefault(name, stage_models.get("olmo3-7b-think-dpo"))

    labelled, label_audit = pipe.label_units_from_checkpoints(
        stage_models,
        units,
        n_items=int(n_items),
        prompt_id=str(cfg.get("prompt_id") or "P1b"),
        prefer_v_override=prefer_v_override,
    )
    units_sel = [x["unit"] for x in labelled]
    c.write_json(out / "label_audit.json", label_audit)

    dpo = stage_models["olmo3-7b-think-dpo"]
    d5_rows = l1_mod.d5_readout(dpo, units_sel)
    tops = pipe.require_fetch_heads(
        l1_mod.rank_fetch_heads(d5_rows, top_k=int(cfg.get("top_k") or l1_mod.TOP_K_HEADS)),
        context="L1n3 DPO D5 ranking",
    )
    heads = [(int(h["layer"]), int(h["head"])) for h in tops]
    c.write_json(
        out / "fetch_heads.json",
        {"heads": tops, "stage": "olmo3-7b-think-dpo", "source": "L1n3", "n_d5_rows": len(d5_rows)},
    )
    patch_layers = l1_mod.resolve_patch_layers(cfg, dpo.n_layers)
    seed = int(cfg.get("seed") or 0)
    # Choose random controls before caching so donor activations cover both arms.
    r_layers_plan = [L for L in patch_layers if L < dpo.n_layers]
    b_heads_plan = c.scale_heads_to_model(heads, n_layers=dpo.n_layers, n_heads=dpo.n_heads)
    rand_layers = pipe.random_resid_layers(
        r_layers_plan, dpo.n_layers, seed=seed, count=len(r_layers_plan)
    )
    rand_heads = pipe.random_control_heads(
        b_heads_plan, dpo.n_layers, dpo.n_heads, seed=seed + 17
    )
    cache_layers = sorted(set(r_layers_plan) | set(rand_layers))
    cache_heads = sorted(set(b_heads_plan) | set(rand_heads))
    dpo_clean: dict[str, float] = {}
    for u in units_sel:
        text = render(dpo.tok, u.program.text, prompt_id=u.prompt_id)
        ids = list(encode(dpo.tok, text))
        dpo_clean[u.item_id] = float(
            mech.graded_continuations(dpo, ids, u.v, u.baseline)["log_odds_v_vs_baseline"]
        )
    cache = l1_mod.cache_donor_activations(
        dpo,
        units_sel,
        out / "donor_cache",
        layers=cache_layers,
        heads=cache_heads,
        stage="olmo3-7b-think-dpo",
    )
    for m in owned_label:
        if m is not dpo and m is not stage_models.get("olmo3-7b-think"):
            l1_mod._free_model(m)

    final = stage_models["olmo3-7b-think"]
    r_layers = [L for L in r_layers_plan if L < final.n_layers]
    b_heads = c.scale_heads_to_model(heads, n_layers=final.n_layers, n_heads=final.n_heads)
    rand_layers = [L for L in rand_layers if L < final.n_layers]
    rand_heads = c.scale_heads_to_model(rand_heads, n_layers=final.n_layers, n_heads=final.n_heads)
    control_doc = {
        "primary_assign_resid_layers": r_layers,
        "primary_fetch_heads": [[a, b] for a, b in b_heads],
        "random_resid_layers": rand_layers,
        "random_attn_heads": [[a, b] for a, b in rand_heads],
        "seed_resid": seed,
        "seed_heads": seed + 17,
        "cache_layers": cache_layers,
        "matching": {
            "resid": "same count as primary assign layers; layers disjoint from primary",
            "heads": "same cardinality + layer multiset as primary; (layer,head) disjoint",
        },
    }
    c.write_json(out / "random_controls.json", control_doc)

    rows: list[dict[str, Any]] = []

    def _annotate(arm_rows: list[dict[str, Any]], site: str) -> None:
        joined = pipe.join_tags_by_item_id(arm_rows, labelled)
        for row in joined:
            detail = pipe.dpo_restore_share_detailed(
                clean_final=float(row["clean"]),
                clean_dpo=float(row["donor_clean"]),
                patched=float(row["patched"]),
            )
            rows.append({
                **row,
                "site": site,
                "dpo_restore_share": detail["dpo_restore_share"],
                "dpo_restore_share_detail": detail,
            })

    a_rows = l1_mod.patch_from_cache(
        final, units_sel, cache, layers=r_layers, heads=[], donor_clean=dpo_clean, arm="assign_resid"
    )
    _annotate(a_rows, "assign_resid")

    b_rows = l1_mod.patch_from_cache(
        final, units_sel, cache, layers=[], heads=b_heads, donor_clean=dpo_clean, arm="fetch_heads_z"
    )
    _annotate(b_rows, "fetch_heads")

    c_resid = l1_mod.patch_from_cache(
        final,
        units_sel,
        cache,
        layers=rand_layers,
        heads=[],
        donor_clean=dpo_clean,
        arm="random_assign_resid",
    )
    _annotate(c_resid, "random_resid")

    c_heads = l1_mod.patch_from_cache(
        final,
        units_sel,
        cache,
        layers=[],
        heads=rand_heads,
        donor_clean=dpo_clean,
        arm="random_heads_z",
    )
    _annotate(c_heads, "random_heads")

    if final in owned_label:
        l1_mod._free_model(final)

    if not rows:
        raise pipe.L1PipelineError(
            "L1n3 produced zero intervention rows — refusing synthetic success fallback"
        )

    path = c.write_rows_parquet(out, rows)
    restore_rebroken = pipe.summarize_restore_shares(rows, tag="rebroken")
    summary: dict[str, Any] = {
        "n_rows": len(rows),
        "n_items": len(units_sel),
        "n_assign_layers": len(r_layers),
        "n_fetch_heads": len(b_heads),
        "restore_rebroken": restore_rebroken,
        "restore_never_followed": pipe.summarize_restore_shares(rows, tag="never_followed"),
        "restore_all_defined": pipe.summarize_restore_shares(rows),
        "primary_contrast": c.PRIMARY_CONTRASTS["L1n3"],
        "transition_table": list(pipe.L1N3_TRANSITION_TABLE),
        "random_controls": control_doc,
        "label_audit_path": "label_audit.json",
        # Finite-only mean on rebroken (undefined shares excluded from denominator).
        "mean_restore_rebroken_defined_only": restore_rebroken["mean_defined_only"],
    }
    c.write_json(out / "summary.json", summary)
    return {
        "n_rows": len(rows),
        "gpu_seconds": time.time() - t0,
        "rows_path": str(path),
        "summary": summary,
    }


def run_l1n3(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    dry_run_only: bool = False,
    resume: bool = False,
    device: str | None = None,
    loaded_by_stage: Mapping[str, Any] | None = None,
    units: Sequence[Any] | None = None,
    prefer_v_override: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, Any]:
    out = Path(out)
    if resume and c.skip_if_done(out):
        return {"skipped": True, "out": str(out)}
    plan = dry_run()
    if dry_run_only:
        return plan
    out.mkdir(parents=True, exist_ok=True)
    device_s = device or str(cfg.get("device") or "cpu")
    run_cfg = {
        **dict(cfg),
        "stage": "L1n3",
        "device": device_s,
        "transition_table": list(pipe.L1N3_TRANSITION_TABLE),
        **c.primary_contrast_block("L1n3"),
    }
    try:
        manifest = write_manifest(out, run_cfg)
    except DirtyTreeError:
        raise
    c.write_json(out / "plan.json", plan)
    result = run_l1n3_compute(
        cfg,
        out,
        device=device_s,
        loaded_by_stage=loaded_by_stage,
        units=units,
        n_items=int(cfg.get("n_items") or N_ITEMS),
        prefer_v_override=prefer_v_override,
    )
    c.finish_step(
        out,
        manifest,
        experiment="L1n3",
        gpu_seconds=float(result.get("gpu_seconds") or 0.0),
        forwards=None,
        forwards_basis="n_rows_not_equivalent",
        model_family_name="olmo",
    )
    return {"out": str(out), "plan": plan, "result": result}
