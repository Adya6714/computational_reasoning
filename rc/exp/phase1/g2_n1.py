"""G2 N1: comparison directions — context-vs-prior (Minder et al. 2025) and copy suppression (Ortu/McDougall).

Fit each on a small rule-labelled set; norm-match; report cosine with status and transfer effects.
Status direction uses the same family-disjoint split as G2 (``g2_split``). Status/random transfer
sites match G2 by default (``match_g2_sites=True``).
Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rc.common.manifest import DirtyTreeError, write_manifest
from rc.exp.phase1 import common as c
from rc.exp.phase1 import g2 as g2_mod
from rc.exp.phase1 import g2_n1_controls as controls
from rc.exp.phase1 import g2_split as split_mod

N_FIT = 32
STEER_LAYERS = g2_mod.STEER_LAYERS
ALPHAS = (0.0, 1.0, 2.0)
DEFAULT_MAX_EVAL = split_mod.DEFAULT_MAX_EVAL  # match G2 default (was 24)
SHARED_STATUS_ALPHAS = (0.0, 1.0, 2.0)  # intersection with G2 DEFAULT_ALPHAS
ALL_TRANSFER_ARMS = ("status", "context_vs_prior", "copy_suppress", "random")
# Default scientific site policy (do not change without PI approval).
DEFAULT_MATCH_G2_SITE_ARMS = ("status", "random")
# Proposed PI config for full matched-site comparison while preserving distinct assign sites:
#   match_g2_site_arms: [status, random, context_vs_prior, copy_suppress]
#   also_run_assign_site_arms: [context_vs_prior, copy_suppress]
# Extra transfer cost ≈ +2 arms / 4 = +50% of transfer forwards (cvp+copy at G2 sites added).
PROPOSED_MATCH_G2_SITE_ARMS = ALL_TRANSFER_ARMS
PROPOSED_ALSO_ASSIGN_SITE_ARMS = ("context_vs_prior", "copy_suppress")
DEFAULT_RANDOM_SEED_MODE = "layer"
PROPOSED_RANDOM_SEED_MODE = "item"  # match G2 per-(layer,item) seeds


def rule_labelled_context_prior(n: int = N_FIT) -> list[dict[str, Any]]:
    """Legacy CVP controls (default). Opt-in v2 via ``control_set: v2``."""
    return controls.rule_labelled_context_prior_legacy(n)


def rule_labelled_copy_suppress(n: int = N_FIT) -> list[dict[str, Any]]:
    """Legacy copy/suppress controls (default). Opt-in v2 via ``control_set: v2``."""
    return controls.rule_labelled_copy_suppress_legacy(n)


def fit_labelled_direction(
    loaded,
    items: Sequence[Mapping[str, Any]],
    *,
    pos_label: str,
    neg_label: str,
    layer: int,
) -> np.ndarray:
    return controls.fit_labelled_direction(
        loaded,
        items,
        pos_label=pos_label,
        neg_label=neg_label,
        layer=layer,
        resid_at=g2_mod._resid_at,
    )


def fit_labelled_direction_detailed(
    loaded,
    items: Sequence[Mapping[str, Any]],
    *,
    pos_label: str,
    neg_label: str,
    layer: int,
) -> controls.DirectionFit:
    from rc.run.prompts import encode

    return controls.fit_labelled_direction_detailed(
        loaded,
        items,
        pos_label=pos_label,
        neg_label=neg_label,
        layer=layer,
        resid_at=g2_mod._resid_at,
        encode_fn=lambda s: list(encode(loaded.tok, s)),
    )


def random_seed_policy(cfg: Mapping[str, Any]) -> dict[str, Any]:
    mode = str(cfg.get("random_seed_mode") or DEFAULT_RANDOM_SEED_MODE).strip().lower()
    if mode not in ("layer", "item"):
        raise ValueError(f"random_seed_mode must be 'layer' or 'item', got {mode!r}")
    return {
        "random_seed_mode": mode,
        "default": DEFAULT_RANDOM_SEED_MODE,
        "proposed_match_g2": PROPOSED_RANDOM_SEED_MODE,
        "g2_formula": 'stable_int_seed(seed, layer, item_id, "g2-random")',
        "g2n1_layer_formula": 'stable_int_seed(seed, layer, "g2n1-random")',
        "note": (
            "G2: norm-matched random per (layer, item). Default G2n1: one random per layer. "
            "Set random_seed_mode=item to share G2's item-level salt for direct comparison."
        ),
    }


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    aa, bb = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    if denom < 1e-12:
        return float("nan")
    return float(np.dot(aa, bb) / denom)


def plan_cells(*, n_eval: int = DEFAULT_MAX_EVAL) -> list[c.Cell]:
    return [
        c.Cell("G2n1", "fit", "context_vs_prior", N_FIT, {"cite": "Minder et al. 2025"}),
        c.Cell("G2n1", "fit", "copy_suppress", N_FIT, {"cite": "Ortu et al. 2024 / McDougall"}),
        c.Cell("G2n1", "cosine", "vs_status", 3, {"dirs": "status,cvp,copy,random"}),
        c.Cell("G2n1", "transfer", "vs_status_random", n_eval * len(STEER_LAYERS) * len(ALPHAS), {
            "primary": "transfer_effect_vs_status_and_random",
            "match_g2_sites": True,
            "shared_alphas": list(SHARED_STATUS_ALPHAS),
        }),
    ]


def estimate(*, n_eval: int = DEFAULT_MAX_EVAL) -> c.CostEstimate:
    forwards = N_FIT * 4 + n_eval * len(STEER_LAYERS) * (1 + len(ALPHAS) * 3)
    return c.cost_from_forwards(
        forwards,
        model_family_name="qwen",
        notes=[f"primary contrast: {c.PRIMARY_CONTRASTS['G2n1']}", f"forwards≈{forwards}"],
    )


def site_policy_from_cfg(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve G2n1 intervention-site policy. Defaults unchanged without PI approval."""
    match_g2_sites = bool(cfg.get("match_g2_sites", True))
    raw_match = cfg.get("match_g2_site_arms")
    if raw_match is None:
        match_arms = set(DEFAULT_MATCH_G2_SITE_ARMS) if match_g2_sites else set()
    else:
        match_arms = {str(a) for a in raw_match}
    raw_also = cfg.get("also_run_assign_site_arms")
    also_assign = {str(a) for a in (raw_also or ())}
    try:
        raw_max = cfg.get("max_eval")
        if raw_max in (None, "all", "full") or int(raw_max or 0) <= 0:
            n_eval_note: int | str = "full_holdout_or_default"
        else:
            n_eval_note = int(raw_max)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        n_eval_note = DEFAULT_MAX_EVAL
    proposed_extra_arm_slots = len(PROPOSED_MATCH_G2_SITE_ARMS) + len(PROPOSED_ALSO_ASSIGN_SITE_ARMS) - len(
        ALL_TRANSFER_ARMS
    )
    # default slots = 4; proposed = 4 matched + 2 assign extras = 6 → +50%
    return {
        "match_g2_sites": match_g2_sites,
        "match_g2_site_arms": sorted(match_arms),
        "also_run_assign_site_arms": sorted(also_assign),
        "default_match_g2_site_arms": list(DEFAULT_MATCH_G2_SITE_ARMS),
        "proposed_match_g2_site_arms": list(PROPOSED_MATCH_G2_SITE_ARMS),
        "proposed_also_run_assign_site_arms": list(PROPOSED_ALSO_ASSIGN_SITE_ARMS),
        "proposed_extra_transfer_factor": 1.0 + proposed_extra_arm_slots / float(len(ALL_TRANSFER_ARMS)),
        "proposed_config": {
            "match_g2_site_arms": list(PROPOSED_MATCH_G2_SITE_ARMS),
            "also_run_assign_site_arms": list(PROPOSED_ALSO_ASSIGN_SITE_ARMS),
            "note": "Adds G2-site rows for cvp/copy while keeping assign-site rows; +50% transfer forwards.",
            "n_eval_basis": n_eval_note,
        },
    }


def dry_run(**kwargs: Any) -> dict[str, Any]:
    n_eval = int(kwargs.get("n_eval") or DEFAULT_MAX_EVAL)
    cells = plan_cells(n_eval=n_eval)
    est = estimate(n_eval=n_eval)
    policy = site_policy_from_cfg(kwargs)
    seed_pol = random_seed_policy(kwargs)
    ctrl = controls.load_control_sets(kwargs, n_fit_legacy=int(kwargs.get("n_fit") or N_FIT))
    return {
        "n_cells": len(cells), "cells": c.cells_as_dicts(cells),
        "alphas": list(ALPHAS),
        "shared_status_alphas": list(SHARED_STATUS_ALPHAS),
        "default_max_eval": DEFAULT_MAX_EVAL,
        "recommended_max_eval": "all",
        "split": "family_disjoint_status_split (shared with G2)",
        "site_policy": policy,
        "random_seed_policy": seed_pol,
        "control_set": ctrl["control_set"],
        "control_coverage": ctrl["coverage"],
        "control_disclaimer": ctrl["disclaimer"],
        "intentional_differences": dict(split_mod.INTENTIONAL_DIFFERENCES),
        "primary_contrast": c.PRIMARY_CONTRASTS["G2n1"],
        "estimate": {
            "hours_a30": est.hours_a30, "hours_a100": est.hours_a100,
            "rupees_a30_gst": est.rupees_a30_gst, "rupees_a100_gst": est.rupees_a100_gst,
            "forwards": est.forwards,
        },
        "proposed_matched_all_arms_estimate_multiplier": policy["proposed_extra_transfer_factor"],
        "proposed_control_set": "v2",
        "proposed_random_seed_mode": PROPOSED_RANDOM_SEED_MODE,
    }


def _positions_for_arm(
    loaded,
    unit: Any,
    ids: Sequence[int],
    arm: str,
    *,
    match_arms: set[str],
    force_assign: bool = False,
) -> tuple[list[int], str]:
    from rc.exp import exec_status_repr as repr_mod

    if force_assign or arm not in match_arms:
        assign = repr_mod.span_positions(loaded.tok, unit, "assign") or [max(0, len(ids) - 2)]
        return list(assign), "assign"
    return g2_mod.steer_positions_for_unit(loaded, unit, ids)


def run_g2n1_compute(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    loaded,
    status_units: Sequence[Any] | None = None,
    max_eval: int | None = DEFAULT_MAX_EVAL,
) -> dict[str, Any]:
    import math
    import time

    from rc.exp import exec_status as mech
    from rc.exp import exec_status_repr as repr_mod
    from rc.run.prompts import encode, render

    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    prompt_id = str(cfg.get("prompt_id") or "P1b")
    layers = [L for L in STEER_LAYERS if L < loaded.n_layers] or list(range(min(2, loaded.n_layers)))
    seed = int(cfg.get("seed") or 0)
    policy = site_policy_from_cfg(cfg)
    match_arms = set(policy["match_g2_site_arms"])
    also_assign = set(policy["also_run_assign_site_arms"])
    seed_pol = random_seed_policy(cfg)
    random_mode = seed_pol["random_seed_mode"]
    ctrl_bundle = controls.load_control_sets(cfg, n_fit_legacy=int(cfg.get("n_fit") or N_FIT))
    cvp_set = ctrl_bundle["context_vs_prior"]
    cs_set = ctrl_bundle["copy_suppress"]
    # Token-ID collision checks with the live tokenizer (extract collisions already checked).
    controls.assert_control_set_nondegenerate(
        cvp_set, encode_fn=lambda s: list(encode(loaded.tok, s))
    )
    controls.assert_control_set_nondegenerate(
        cs_set, encode_fn=lambda s: list(encode(loaded.tok, s))
    )
    # Always retain legacy sets in summary for comparison when running v2.
    legacy_cvp = controls.rule_labelled_context_prior_legacy(int(cfg.get("n_fit") or N_FIT))
    legacy_cs = controls.rule_labelled_copy_suppress_legacy(int(cfg.get("n_fit") or N_FIT))

    if status_units is None:
        items = Path(str(cfg.get("exec_items") or cfg.get("items") or "store/exec_status_v3"))
        status_units = repr_mod.units_from_records(mech.load_exec_records(items), set_name="v3")
    status_units = list(status_units)

    max_eval_cfg = split_mod.parse_max_eval(cfg.get("max_eval"), default=max_eval)
    pinned = cfg.get("eval_item_ids")
    split = split_mod.family_disjoint_status_split(
        status_units,
        seed=seed,
        fit_tiers=g2_mod.FIT_TIERS,
        max_eval=max_eval_cfg,
        eval_item_ids=list(pinned) if pinned else None,
    )
    train = list(split.train)
    eval_units = list(split.eval)
    split_mod.dump_split_manifest(out / "split_manifest.json", split)

    alphas = [float(a) for a in (cfg.get("alphas") or ALPHAS)]

    rows: list[dict[str, Any]] = []
    cosines: dict[str, Any] = {}
    diagnostics: dict[str, Any] = {}
    direction_raw_norms: dict[str, Any] = {}
    behavioural: dict[str, Any] = {}
    status_dirs: dict[int, np.ndarray] = {}
    random_seeds_used: list[dict[str, Any]] = []
    n_invalid = 0
    intervention_sites: dict[str, int] = {}
    n_arm_slots = len(ALL_TRANSFER_ARMS) + len(also_assign & set(ALL_TRANSFER_ARMS))
    expected_rows = len(eval_units) * len(layers) * n_arm_slots * len(alphas)

    # Once: textual teacher-forced preference diagnostics (not scientific acceptance criteria).
    cvp_beh_pool = cvp_set.val or cvp_set.fit
    cs_beh_pool = cs_set.val or cs_set.fit
    if cvp_beh_pool and all(it.get("intended_text") and it.get("rival_text") for it in cvp_beh_pool[:1]):
        behavioural["context_vs_prior"] = controls.behavioural_preference_diagnostic(
            loaded, cvp_beh_pool, trial_type=controls.TRIAL_CONFLICT, max_items=16,
        )
    else:
        behavioural["context_vs_prior"] = {
            "n": 0,
            "note": "skipped (legacy digit controls lack textual intended/rival fields)",
        }
    if cs_beh_pool and all(it.get("intended_text") and it.get("rival_text") for it in cs_beh_pool[:1]):
        behavioural["copy_suppress_conflict"] = controls.behavioural_preference_diagnostic(
            loaded, cs_beh_pool, trial_type=controls.TRIAL_CONFLICT, max_items=16,
        )
        agr_pool = cs_set.agreement_val or cs_set.agreement_fit
        behavioural["copy_suppress_agreement"] = controls.behavioural_preference_diagnostic(
            loaded, agr_pool, trial_type=controls.TRIAL_AGREEMENT, max_items=16,
        ) if agr_pool else {"n": 0, "note": "no agreement trials"}
        behavioural["copy_suppress_trial_counts"] = cs_set.trial_counts()
    else:
        behavioural["copy_suppress_conflict"] = {
            "n": 0,
            "note": "skipped (legacy digit controls lack textual intended/rival fields)",
        }

    for layer in layers:
        live_acts: list[np.ndarray] = []
        dead_acts: list[np.ndarray] = []
        for u in train:
            if u.pair_role not in ("live", "dead"):
                continue
            text = render(loaded.tok, u.program.text, prompt_id=prompt_id)
            ids = list(encode(loaded.tok, text))
            pos = repr_mod.span_positions(loaded.tok, u, "assign") or [max(0, len(ids) - 2)]
            act = g2_mod._resid_at(loaded, ids, layer, pos).mean(axis=0)
            (live_acts if u.pair_role == "live" else dead_acts).append(act)
        if not live_acts or not dead_acts:
            raise RuntimeError(
                f"G2n1: cannot fit status at L{layer}: live={len(live_acts)} dead={len(dead_acts)} "
                "(fail closed; no train/eval reuse)"
            )
        status = g2_mod.fit_status_direction(np.stack(live_acts), np.stack(dead_acts))
        status_dirs[layer] = status
        cvp_fit = fit_labelled_direction_detailed(
            loaded, cvp_set.fit, pos_label=cvp_set.pos_label, neg_label=cvp_set.neg_label, layer=layer
        )
        cs_fit = fit_labelled_direction_detailed(
            loaded, cs_set.fit, pos_label=cs_set.pos_label, neg_label=cs_set.neg_label, layer=layer
        )
        cvp = cvp_fit.direction
        copy_d = cs_fit.direction
        direction_raw_norms[str(layer)] = {
            "context_vs_prior": cvp_fit.as_dict(),
            "copy_suppress": cs_fit.as_dict(),
        }
        layer_rnd_seed = split_mod.stable_int_seed(seed, layer, "g2n1-random")
        layer_rnd = g2_mod.norm_matched_random(status, seed=layer_rnd_seed)
        # Legacy comparison directions (always fitted for audit; not used for transfer unless legacy set).
        if ctrl_bundle["control_set"] == controls.V2:
            leg_cvp_fit = fit_labelled_direction_detailed(
                loaded, legacy_cvp, pos_label="context", neg_label="prior", layer=layer
            )
            leg_cs_fit = fit_labelled_direction_detailed(
                loaded, legacy_cs, pos_label="suppress", neg_label="copy", layer=layer
            )
            leg_cvp = leg_cvp_fit.direction
            leg_cs = leg_cs_fit.direction
            direction_raw_norms[str(layer)]["legacy_context_vs_prior"] = leg_cvp_fit.as_dict()
            direction_raw_norms[str(layer)]["legacy_copy_suppress"] = leg_cs_fit.as_dict()
            cosines[str(layer)] = {
                "status_vs_cvp": cosine(status, cvp),
                "status_vs_copy": cosine(status, copy_d),
                "cvp_vs_copy": cosine(cvp, copy_d),
                "status_vs_random": cosine(status, layer_rnd),
                "status_vs_legacy_cvp": cosine(status, leg_cvp),
                "status_vs_legacy_copy": cosine(status, leg_cs),
                "v2_cvp_vs_legacy_cvp": cosine(cvp, leg_cvp),
                "v2_copy_vs_legacy_copy": cosine(copy_d, leg_cs),
            }
        else:
            cosines[str(layer)] = {
                "status_vs_cvp": cosine(status, cvp),
                "status_vs_copy": cosine(status, copy_d),
                "cvp_vs_copy": cosine(cvp, copy_d),
                "status_vs_random": cosine(status, layer_rnd),
            }
        diagnostics[str(layer)] = {
            "context_vs_prior": controls.heldout_contrast_diagnostic(
                loaded, cvp, cvp_set.val, pos_label=cvp_set.pos_label, neg_label=cvp_set.neg_label,
                layer=layer, resid_at=g2_mod._resid_at, raw_norm=cvp_fit.raw_norm,
            ),
            "copy_suppress": controls.heldout_contrast_diagnostic(
                loaded, copy_d, cs_set.val, pos_label=cs_set.pos_label, neg_label=cs_set.neg_label,
                layer=layer, resid_at=g2_mod._resid_at, raw_norm=cs_fit.raw_norm,
            ),
        }
        for u in eval_units:
            text = render(loaded.tok, u.program.text, prompt_id=prompt_id)
            ids = list(encode(loaded.tok, text))
            if random_mode == "item":
                rseed = split_mod.stable_int_seed(seed, layer, u.item_id, "g2-random")
                rnd = g2_mod.norm_matched_random(status, seed=rseed)
            else:
                rseed = layer_rnd_seed
                rnd = layer_rnd
            random_seeds_used.append({"layer": layer, "item_id": u.item_id, "seed": rseed, "mode": random_mode})
            dirs = {
                "status": status,
                "context_vs_prior": cvp,
                "copy_suppress": copy_d,
                "random": rnd,
            }
            status_pos, _status_site = _positions_for_arm(
                loaded, u, ids, "status", match_arms=match_arms
            )
            clean = g2_mod._steer_at(
                loaded, ids, layer=layer, positions=status_pos, direction=status, alpha=0.0,
                v=u.v, baseline=u.baseline,
            )
            clean_m = float(clean["log_odds_v_vs_baseline"])

            def _emit(name: str, direc: np.ndarray, *, force_assign: bool, site_mode: str) -> None:
                nonlocal n_invalid
                pos, site = _positions_for_arm(
                    loaded, u, ids, name, match_arms=match_arms, force_assign=force_assign
                )
                intervention_sites[f"{name}:{site}:{site_mode}"] = (
                    intervention_sites.get(f"{name}:{site}:{site_mode}", 0) + 1
                )
                for alpha in alphas:
                    steered = g2_mod._steer_at(
                        loaded, ids, layer=layer, positions=pos, direction=direc,
                        alpha=float(alpha), v=u.v, baseline=u.baseline,
                    )
                    if abs(alpha) < 1e-12 and name == "status" and site_mode == "primary":
                        c.sanity_gate(
                            clean_m, float(steered["log_odds_v_vs_baseline"]),
                            label=f"g2n1_{name}_{u.item_id}",
                        )
                    metric = float(steered["log_odds_v_vs_baseline"] - clean_m)
                    if not math.isfinite(metric) or not math.isfinite(clean_m):
                        n_invalid += 1
                    rows.append({
                        "item_id": u.item_id,
                        "family_id": u.family_id,
                        "pair_role": u.pair_role,
                        "tier": u.tier,
                        "arm": name,
                        "layer": layer,
                        "alpha": float(alpha),
                        "clean": clean_m,
                        "steered": float(steered["log_odds_v_vs_baseline"]),
                        "metric": metric,
                        "cosine_vs_status": cosine(direc, status),
                        "intervention_site": site,
                        "site_mode": site_mode,
                        "random_seed": rseed if name == "random" else None,
                    })

            for name, direc in dirs.items():
                _emit(name, direc, force_assign=False, site_mode="primary")
                if name in also_assign:
                    _emit(name, direc, force_assign=True, site_mode="assign_distinct")

    path = c.write_rows_parquet(out, rows)
    dir_fp = split_mod.direction_fingerprint(status_dirs)
    audit = split.audit_counts()
    summary = {
        **audit,
        "n_rows": len(rows),
        "expected_rows": expected_rows,
        "observed_rows": len(rows),
        "n_invalid_nonfinite": n_invalid,
        "layers": layers,
        "alphas": alphas,
        "shared_status_alphas": list(SHARED_STATUS_ALPHAS),
        "site_policy": policy,
        "random_seed_policy": seed_pol,
        "control_set": ctrl_bundle["control_set"],
        "control_coverage": ctrl_bundle["coverage"],
        "control_disclaimer": ctrl_bundle["disclaimer"],
        "control_notes": {
            "context_vs_prior": cvp_set.notes,
            "copy_suppress": cs_set.notes,
        },
        "heldout_diagnostics": diagnostics,
        "direction_raw_norms": direction_raw_norms,
        "behavioural_diagnostics": behavioural,
        "collision_reports": ctrl_bundle.get("collision_reports"),
        "direction_fit_fingerprint": dir_fp,
        "intervention_site": (
            f"primary match_g2_arms={sorted(match_arms)}; "
            f"also_assign={sorted(also_assign)}"
        ),
        "intervention_site_counts": intervention_sites,
        "fit_site": "assign (status); extract_text last-token (labelled controls)",
        "cosines": cosines,
        "primary_contrast": c.PRIMARY_CONTRASTS["G2n1"],
        "intentional_differences": dict(split_mod.INTENTIONAL_DIFFERENCES),
        "coverage": split_mod.coverage_report(status_units, fit_tiers=g2_mod.FIT_TIERS),
        "n_random_seeds_recorded": len(random_seeds_used),
        "min_direction_raw_norm": controls.MIN_DIRECTION_RAW_NORM,
    }
    c.write_json(out / "summary.json", summary)
    c.write_json(out / "cosines.json", cosines)
    c.write_json(out / "control_coverage.json", ctrl_bundle["coverage"])
    c.write_json(out / "heldout_diagnostics.json", diagnostics)
    c.write_json(out / "direction_raw_norms.json", direction_raw_norms)
    c.write_json(out / "behavioural_diagnostics.json", behavioural)
    c.write_json(out / "random_seeds.json", {"policy": seed_pol, "seeds": random_seeds_used[:500]})
    return {
        "n_rows": len(rows),
        "gpu_seconds": time.time() - t0,
        "rows_path": str(path),
        "cosines": cosines,
        "split_fingerprint": split.split_fingerprint,
        "direction_fit_fingerprint": dir_fp,
    }


def run_g2n1(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    dry_run_only: bool = False,
    resume: bool = False,
    device: str | None = None,
    loaded=None,
    units: Sequence[Any] | None = None,
) -> dict[str, Any]:
    out = Path(out)
    if resume and c.skip_if_done(out):
        return {"skipped": True, "out": str(out)}
    plan = dry_run(**dict(cfg))
    if dry_run_only:
        return plan
    out.mkdir(parents=True, exist_ok=True)
    device_s = device or str(cfg.get("device") or "cpu")
    run_cfg = {
        **dict(cfg),
        "stage": "G2n1",
        "device": device_s,
        "site_policy": site_policy_from_cfg(cfg),
        "random_seed_policy": random_seed_policy(cfg),
        "control_set": str(cfg.get("control_set") or controls.LEGACY),
        "default_max_eval": DEFAULT_MAX_EVAL,
        **c.primary_contrast_block("G2n1"),
    }
    try:
        manifest = write_manifest(out, run_cfg)
    except DirtyTreeError:
        raise
    c.write_json(out / "plan.json", plan)
    if loaded is None:
        from rc.exp import e2_interchange as e2

        loaded = e2.load_model({**dict(cfg), "model": cfg.get("model") or "qwen3-4b", "device": device_s})
    result = run_g2n1_compute(cfg, out, loaded=loaded, status_units=units)
    c.finish_step(
        out,
        manifest,
        experiment="G2n1",
        gpu_seconds=float(result.get("gpu_seconds") or 0.0),
        forwards=None,
        forwards_basis="n_rows_not_equivalent",
        model_family_name="qwen",
        model=str(cfg.get("model") or "qwen3-4b"),
    )
    return {"out": str(out), "plan": plan, "result": result}
