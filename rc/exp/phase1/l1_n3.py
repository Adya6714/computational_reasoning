"""L1 N3: gate vs payload — restore DPO behaviour into final on re-broken items.

Primary cohort: F5 *generation* follow transitions on T0–T3 DEAD
(rebroken = SFT=1, DPO=0, final=1), plus matched stable 000 controls.
Historical trajectories CSV is the production label source.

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
from rc.exp.phase1 import l1_d5_discovery as d5disc
from rc.exp.phase1 import l1_n3_f5 as f5
from rc.exp.phase1 import l1_pipeline as pipe

# Proposed design: 53 rebroken + 53 matched 000 (+ 17 sensitivity optional).
N_REBROKEN = f5.EXPECTED_REBROKEN
N_MATCHED_CONTROLS = f5.EXPECTED_REBROKEN
N_ITEMS_PRIMARY = N_REBROKEN + N_MATCHED_CONTROLS  # 106
N_ITEMS = N_ITEMS_PRIMARY  # dry-run / estimate default = proposed primary


def dpo_restore_share(*, clean_final: float, clean_dpo: float, patched: float) -> float:
    """Fraction of (DPO - final) gap closed by the patch. 1 = full DPO restore. NaN if undefined."""
    return float(pipe.dpo_restore_share_detailed(
        clean_final=clean_final, clean_dpo=clean_dpo, patched=patched
    )["dpo_restore_share"])


def rule_label_rebroken(units: Sequence[Any]) -> list[dict[str, Any]]:
    """REMOVED. Pair_role/tier heuristics and prefer_v primary labels are not scientific."""
    raise pipe.L1PipelineError(
        "rule_label_rebroken removed. Use F5 generation trajectories via "
        "l1_n3_f5.build_historical_cohort (follow 101 = rebroken)."
    )


def plan_cells(*, n_items: int = N_ITEMS, n_layers: int = 16) -> list[c.Cell]:
    return [
        c.Cell("L1n3", "select", "f5_rebroken_plus_matched_000", n_items, {
            "rebroken": "follow 101 (SFT=1,DPO=0,final=1) from F5 generation",
            "controls": "matched stable 000",
        }),
        c.Cell("L1n3", "patch_a", "assign_resid_every2", n_items * n_layers, {"primary": "dpo_restore_share"}),
        c.Cell("L1n3", "patch_b", "fetch_heads_answer", n_items, {"site": "attn_z"}),
        c.Cell("L1n3", "patch_c_resid", "random_resid_layers", n_items * n_layers, {"matched": "layer_count", "disjoint": True}),
        c.Cell("L1n3", "patch_c_heads", "random_attn_heads", n_items, {"matched": "cardinality", "disjoint": True}),
    ]


def estimate(
    *,
    n_items: int = N_ITEMS,
    n_layers: int = 16,
    label_source: str = "historical",
) -> c.CostEstimate:
    # Historical: no 3-stage labeling forwards. Fresh: +3 sequential gen/prefer passes.
    label_forwards = 0 if label_source == "historical" else n_items * 3
    discovery_forwards = 168
    # Actual patch_from_cache calls (4 arms): each does clean + sham, then interventions.
    cache_forwards = n_items * 2  # one multi-layer resid capture + one z capture
    donor_clean = n_items
    patch_forwards = n_items * (4 * 2 + n_layers + 1 + n_layers + 1)
    forwards = label_forwards + discovery_forwards + donor_clean + cache_forwards + patch_forwards
    notes = [
        f"primary contrast: {c.PRIMARY_CONTRASTS['L1n3']}",
        f"forwards≈{forwards} (discovery={discovery_forwards} donor_clean={donor_clean} "
        f"cache={cache_forwards} patch={patch_forwards}; 4×(clean+sham) because patch_from_cache "
        f"is invoked once per arm)",
        f"label_source={label_source}",
        "D5 discovery on family-disjoint pool (~168 items), not intervention cohort",
        "proposed cohort: 53 rebroken + 53 matched 000 (+ optional sensitivity 000)",
        "models sequential: DPO discovery+cache release, then final patch",
        "random resid/attn are site controls, not F5 behavioural controls",
    ]
    return c.cost_from_forwards(
        forwards,
        model_family_name="olmo",
        disk_gb=30.0,
        notes=notes,
    )


def dry_run(**kwargs: Any) -> dict[str, Any]:
    label_source = str(kwargs.get("label_source") or "historical")
    include_sens = bool(kwargs.get("include_sensitivity", True))
    n_items = N_ITEMS_PRIMARY + (f5.EXPECTED_STABLE_000 - N_MATCHED_CONTROLS if include_sens else 0)
    cells = plan_cells(n_items=n_items)
    est = estimate(n_items=n_items, label_source=label_source)
    return {
        "n_cells": len(cells),
        "cells": c.cells_as_dicts(cells),
        "primary_contrast": c.PRIMARY_CONTRASTS["L1n3"],
        "transition_table": list(pipe.L1N3_TRANSITION_TABLE),
        "checkpoint_stages_patching": ["olmo3-7b-think-dpo", "olmo3-7b-think"],
        "checkpoint_stages_fresh_label": list(pipe.L1N3_CHECKPOINT_STAGES),
        "proposed_cohort": {
            "n_rebroken": N_REBROKEN,
            "n_matched_stable_000": N_MATCHED_CONTROLS,
            "n_sensitivity_000": f5.EXPECTED_STABLE_000 - N_MATCHED_CONTROLS,
            "n_primary": N_ITEMS_PRIMARY,
            "n_with_sensitivity": N_ITEMS_PRIMARY + (f5.EXPECTED_STABLE_000 - N_MATCHED_CONTROLS),
            "include_sensitivity_default": include_sens,
        },
        "expected_f5_transition_counts": dict(f5.EXPECTED_T0T3_TRANSITION_COUNTS),
        "estimate": {
            "hours_a30": est.hours_a30,
            "hours_a100": est.hours_a100,
            "rupees_a30_gst": est.rupees_a30_gst,
            "rupees_a100_gst": est.rupees_a100_gst,
            "forwards": est.forwards,
            "notes": est.notes,
        },
    }


def _matching_exact_support(label_audit: Mapping[str, Any]) -> Any:
    block = label_audit.get("matching")
    if isinstance(block, Mapping):
        return block.get("common_support_exact_n")
    return None


def _resolve_trajectories_path(cfg: Mapping[str, Any]) -> Path | None:
    return f5.resolve_f5_trajectories_path(cfg)


def run_l1n3_compute(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    device: str,
    loaded_by_stage: Mapping[str, Any] | None = None,
    units: Sequence[Any] | None = None,
    n_items: int | None = None,
    prefer_v_override: Mapping[str, Mapping[str, float]] | None = None,
    follow_override: Mapping[str, Mapping[str, float]] | None = None,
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

    label_source = str(cfg.get("label_source") or "historical").lower()
    include_sensitivity = bool(cfg.get("include_sensitivity", True))
    seed = int(cfg.get("seed") or 0)
    holder: dict[str, Any] = {}

    def load(name: str):
        if loaded_by_stage and name in loaded_by_stage:
            return loaded_by_stage[name], False
        from rc.exp.phase1.snapshot_resolve import resolve_model_yaml_snapshot

        resolve_model_yaml_snapshot(name, allow_download=bool(cfg.get("allow_download")))
        return e2.load_model(
            {**dict(cfg), "model": name, "device": device, "local_files_only": True}
        ), True

    # --- Primary cohort: historical F5 generation follow (default) ---
    traj_path = _resolve_trajectories_path(cfg)
    if follow_override is not None:
        # Isolated test hook: inject follow bits keyed by item_id (not production).
        labelled = []
        for u in units:
            iid = str(u.item_id)
            if iid not in follow_override:
                continue
            fol = follow_override[iid]
            tag = pipe.classify_l1n3_tag_from_follow(fol)
            labelled.append(
                {
                    "unit": u,
                    "item_id": iid,
                    "tag": tag,
                    "cohort_role": tag,
                    "checkpoint_follow": dict(fol),
                    "follow_code": f5.follow_code(int(fol["sft"]), int(fol["dpo"]), int(fol["final"])),
                    "f5_grp": f5.f5_group(int(fol["sft"]), int(fol["dpo"])),
                }
            )
        if not any(x["tag"] == "rebroken" for x in labelled):
            raise pipe.L1PipelineError("follow_override produced no rebroken (101) items")
        label_audit = {"label_source": "follow_override", "n_selected": len(labelled)}
    elif label_source == "historical":
        if traj_path is None:
            raise pipe.L1PipelineError(
                "L1n3 label_source=historical requires cfg['f5_trajectories'] path to "
                "t_f5_item_trajectories.csv (not committed publicly)"
            )
        labelled, label_audit = f5.build_historical_cohort(
            traj_path,
            units,
            seed=seed,
            include_sensitivity=include_sensitivity,
        )
    elif label_source == "fresh":
        raise pipe.L1PipelineError(
            "label_source=fresh generation-follow scoring is not enabled in this build; "
            "provide historical F5 trajectories (validated Phase 0 labels)"
        )
    else:
        raise pipe.L1PipelineError(
            f"unknown label_source={label_source!r}; use historical (+ f5_trajectories)"
        )

    # Optional secondary prefer_v diagnostic (never used for selection).
    if prefer_v_override is not None or bool(cfg.get("measure_prefer_v_diagnostic")):
        if prefer_v_override is not None:
            pv = {str(k): dict(v) for k, v in prefer_v_override.items()}
        else:
            pv = pipe.measure_checkpoint_prefer_v_sequential(
                load,
                [x["unit"] for x in labelled],
                prompt_id=str(cfg.get("prompt_id") or "P1b"),
                persist_path=out / "prefer_v_diagnostic.json",
            )
        follow_by = {
            str(x["item_id"]): {
                "sft": float(x["checkpoint_follow"]["sft"]),
                "dpo": float(x["checkpoint_follow"]["dpo"]),
                "final": float(x["checkpoint_follow"]["final"]),
            }
            for x in labelled
            if "checkpoint_follow" in x
        }
        label_audit["prefer_v_disagreement"] = f5.prefer_v_vs_follow_disagreement(follow_by, pv)
        label_audit["prefer_v_note"] = "secondary diagnostic only; not used for cohort selection"

    units_sel = [x["unit"] for x in labelled]
    if n_items is not None and int(n_items) < len(units_sel):
        raise pipe.L1PipelineError(
            f"refusing to truncate cohort: n_items={n_items} < selected={len(units_sel)}. "
            f"Omit n_items or set include_sensitivity=false; never drop primary rebroken."
        )
    c.write_json(out / "label_audit.json", label_audit)

    gpu_log: list[dict[str, Any]] = []
    eval_families = {str(x.get("family_id") or x["unit"].family_id) for x in labelled}
    eval_items = {str(x["item_id"]) for x in labelled}
    traj_for_disc = traj_path if label_source == "historical" and traj_path else None
    inject_heads = cfg.get("inject_fetch_heads")

    pipe.log_stage_gpu("pre_dpo", gpu_log, event="start")
    dpo = None
    dpo, owned_dpo = load("olmo3-7b-think-dpo")
    holder["dpo"] = dpo
    pipe.log_stage_gpu("dpo_loaded", gpu_log, event="after_load")

    dpo_follow = d5disc.load_dpo_follow_by_pair_id(traj_for_disc) if traj_for_disc else {}
    discovery_audit: dict[str, Any] = {}
    ranking_audit: dict[str, Any] = {}
    strategy = d5disc.discovery_strategy_report({"n_dpo_followed": 0, "n_dpo_ignored": 0})

    if inject_heads:
        tops = [dict(h) for h in inject_heads]
        ranking_method = str(cfg.get("ranking_method") or "inject")
        discovery_audit = {"skipped": True, "reason": "inject_fetch_heads"}
    else:
        if traj_for_disc is None:
            raise pipe.L1PipelineError(
                "L1n3 D5 discovery requires f5_trajectories (family-disjoint discovery pool)"
            )
        disc_units, pool_audit = d5disc.build_discovery_pool(
            units,
            trajectories_csv=traj_for_disc,
            evaluation_family_ids=eval_families,
            evaluation_item_ids=eval_items,
        )
        strategy = d5disc.discovery_strategy_report(pool_audit)
        overlap_items = set(pool_audit["pool_item_ids"]) & eval_items
        pool_audit["evaluation_item_overlap"] = sorted(overlap_items)
        d5_disc_rows = l1_mod.d5_readout(
            dpo,
            disc_units,
            dpo_follow_by_pair=dpo_follow,
            context="L1n3_discovery",
            ranking_population="dead",
        )
        masses = l1_mod.d5_item_masses_from_readout_rows(d5_disc_rows)
        try:
            tops, ranking_audit = d5disc.rank_fetch_heads_conditional(
                masses,
                top_k=int(cfg.get("top_k") or l1_mod.TOP_K_HEADS),
                bootstrap_seed=seed,
            )
            ranking_method = "behavioural_contrast"
        except pipe.L1PipelineError as exc:
            tops, ranking_audit = d5disc.rank_fetch_heads_exploratory_mass(
                masses, top_k=int(cfg.get("top_k") or l1_mod.TOP_K_HEADS)
            )
            ranking_method = "exploratory_mass_only"
            ranking_audit["behavioural_contrast_error"] = str(exc)
        discovery_audit = {
            "pool": pool_audit,
            "strategy": strategy,
            "ranking": ranking_audit,
            "n_discovery_d5_rows": len(d5_disc_rows),
            "evaluation_item_overlap_count": len(overlap_items),
        }
        c.write_json(out / "discovery_audit.json", discovery_audit)

    tops = pipe.require_fetch_heads(tops, context="L1n3 D5 discovery ranking")
    heads = [(int(h["layer"]), int(h["head"])) for h in tops]
    c.write_json(
        out / "fetch_heads.json",
        {
            "heads": tops,
            "stage": "olmo3-7b-think-dpo",
            "source": "L1n3_discovery",
            "ranking_method": ranking_method,
            "discovery_fingerprint": discovery_audit.get("pool", {}).get("pool_fingerprint"),
            "ranking_fingerprint": ranking_audit.get("ranking_fingerprint"),
            "w1_provenance_note": "W1/W1b must record ranking_method from this file",
        },
    )
    dpo_n_layers = int(dpo.n_layers)
    dpo_n_heads = int(dpo.n_heads)
    patch_layers = l1_mod.resolve_patch_layers(cfg, dpo_n_layers)
    r_layers_plan = [L for L in patch_layers if L < dpo_n_layers]
    b_heads_plan = c.scale_heads_to_model(heads, n_layers=dpo_n_layers, n_heads=dpo_n_heads)
    rand_layers = pipe.random_resid_layers(
        r_layers_plan, dpo_n_layers, seed=seed, count=len(r_layers_plan)
    )
    rand_heads = pipe.random_control_heads(
        b_heads_plan, dpo_n_layers, dpo_n_heads, seed=seed + 17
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
    from rc.exp.phase1 import tokenizer_align as talign

    recip_tok = None
    if loaded_by_stage and "olmo3-7b-think" in loaded_by_stage:
        recip_tok = loaded_by_stage["olmo3-7b-think"].tok
    else:
        recip_tok = talign.load_tokenizer_only(
            "olmo3-7b-think", allow_download=bool(cfg.get("allow_download"))
        )
    cache = l1_mod.cache_donor_activations(
        dpo,
        units_sel,
        out / "donor_cache",
        layers=cache_layers,
        heads=cache_heads,
        stage="olmo3-7b-think-dpo",
        recip_tok=recip_tok,
    )
    recip_tok = None
    pipe.log_stage_gpu("dpo_pre_release", gpu_log, event="after_discovery_cache")
    pipe.release_owned_model(holder, "dpo", owned=owned_dpo)
    dpo = None
    pipe.log_stage_gpu("dpo_released", gpu_log, event="after_release")

    final = None
    final, owned_final = load("olmo3-7b-think")
    holder["final"] = final
    pipe.log_stage_gpu("final_loaded", gpu_log, event="after_load")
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
        "note": (
            "These are random *site* controls for the patch intervention. "
            "F5 behavioural controls are stable_control / stable_control_sensitivity tags."
        ),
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

    pipe.release_owned_model(holder, "final", owned=owned_final)
    final = None
    c.write_json(out / "gpu_stage_log.json", {"entries": gpu_log})

    if not rows:
        raise pipe.L1PipelineError(
            "L1n3 produced zero intervention rows — refusing synthetic success fallback"
        )

    path = c.write_rows_parquet(out, rows)
    restore_rebroken = pipe.summarize_restore_shares(rows, tag="rebroken")
    matching_restore: dict[str, Any] = {}
    for subset, desc in f5.matching_subset_definitions().items():
        iids = f5.item_ids_for_matching_subset(labelled, subset)
        sub_rows = [r for r in rows if str(r["item_id"]) in iids]
        matching_restore[subset] = {
            "description": desc,
            "n_items": len(iids),
            "restore_rebroken": pipe.summarize_restore_shares(sub_rows, tag="rebroken"),
            "restore_stable_control": pipe.summarize_restore_shares(sub_rows, tag="stable_control"),
            "restore_sensitivity": pipe.summarize_restore_shares(sub_rows, tag="stable_control_sensitivity"),
        }
    summary: dict[str, Any] = {
        "n_rows": len(rows),
        "n_items": len(units_sel),
        "n_assign_layers": len(r_layers),
        "n_fetch_heads": len(b_heads),
        "restore_rebroken": restore_rebroken,
        "restore_stable_control": pipe.summarize_restore_shares(rows, tag="stable_control"),
        "restore_sensitivity": pipe.summarize_restore_shares(rows, tag="stable_control_sensitivity"),
        "restore_all_defined": pipe.summarize_restore_shares(rows),
        "matching_sensitivity_subsets": matching_restore,
        "matching_common_support_exact_n": _matching_exact_support(label_audit),
        "matching_note": "Only common_support_exact_n pairs have full covariate matches; do not claim full matching for all 53.",
        "primary_contrast": c.PRIMARY_CONTRASTS["L1n3"],
        "transition_table": list(pipe.L1N3_TRANSITION_TABLE),
        "random_controls": control_doc,
        "label_audit_path": "label_audit.json",
        "discovery_audit_path": "discovery_audit.json",
        "cohort_fingerprint": label_audit.get("cohort_fingerprint"),
        "mean_restore_rebroken_defined_only": restore_rebroken["mean_defined_only"],
        "remaining_design_notes": [
            "Random resid/head arms are intervention-site controls, not F5 behavioural controls.",
            "F5 never-follow (SFT,DPO)=78 is preserved in label_audit; primary controls are matched 000.",
            "D5 fetch heads ranked on family-disjoint discovery pool, not intervention cohort.",
        ],
    }
    c.write_json(out / "summary.json", summary)
    return {
        "n_rows": len(rows),
        "gpu_seconds": time.time() - t0,
        "rows_path": str(path),
        "summary": summary,
        "label_audit": label_audit,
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
    follow_override: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, Any]:
    out = Path(out)
    if resume and c.skip_if_done(out):
        return {"skipped": True, "out": str(out)}
    plan = dry_run(
        label_source=str(cfg.get("label_source") or "historical"),
        include_sensitivity=bool(cfg.get("include_sensitivity", True)),
    )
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
        n_items=cfg.get("n_items"),
        prefer_v_override=prefer_v_override,
        follow_override=follow_override,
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
