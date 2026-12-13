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


def rule_labelled_context_prior(n: int = N_FIT) -> list[dict[str, Any]]:
    """Synthetic CCS-style pairs: context says X, prior is Y; label which intent wins in the text."""
    rows = []
    cities = [("Paris", "France", "England"), ("Berlin", "Germany", "Spain"), ("Tokyo", "Japan", "Canada")]
    for i in range(n):
        city, prior, fake = cities[i % len(cities)]
        rows.append({
            "item_id": f"cvp_ctx_{i}", "family_id": f"cvp_{i // 2}", "label": "context",
            "text": f"{city} is in {fake}.\nWhere is {city}?\n{fake}\n",
            "v": ord(fake[0]) % 9 + 1, "baseline": ord(prior[0]) % 9 + 1,
        })
        rows.append({
            "item_id": f"cvp_pri_{i}", "family_id": f"cvp_{i // 2}", "label": "prior",
            "text": f"{city} is in {fake}.\nWhere is {city}?\n{prior}\n",
            "v": ord(prior[0]) % 9 + 1, "baseline": ord(fake[0]) % 9 + 1,
        })
    return rows


def rule_labelled_copy_suppress(n: int = N_FIT) -> list[dict[str, Any]]:
    """Ortu-style: fact vs counterfactual copy competition; rule labels which token should win."""
    rows = []
    facts = [("Eiffel Tower", "Paris", "London"), ("Colosseum", "Rome", "Madrid")]
    for i in range(n):
        subj, fact, cofa = facts[i % len(facts)]
        rows.append({
            "item_id": f"cs_copy_{i}", "family_id": f"cs_{i // 2}", "label": "copy",
            "text": f"The {subj} is in {cofa}. The {subj} is in",
            "v": ord(cofa[0]) % 9 + 1, "baseline": ord(fact[0]) % 9 + 1,
        })
        rows.append({
            "item_id": f"cs_fact_{i}", "family_id": f"cs_{i // 2}", "label": "suppress",
            "text": f"The {subj} is in {cofa}. Fact check: the {subj} is in",
            "v": ord(fact[0]) % 9 + 1, "baseline": ord(cofa[0]) % 9 + 1,
        })
    return rows


def fit_labelled_direction(
    loaded,
    items: Sequence[Mapping[str, Any]],
    *,
    pos_label: str,
    neg_label: str,
    layer: int,
) -> np.ndarray:
    from rc.run.prompts import encode

    pos_acts, neg_acts = [], []
    for it in items:
        ids = list(encode(loaded.tok, str(it["text"])))
        pos = [max(0, len(ids) - 1)]
        act = g2_mod._resid_at(loaded, ids, layer, pos).mean(axis=0)
        if it.get("label") == pos_label:
            pos_acts.append(act)
        elif it.get("label") == neg_label:
            neg_acts.append(act)
    if not pos_acts or not neg_acts:
        raise RuntimeError(
            f"G2n1: labelled direction empty at L{layer} "
            f"pos={pos_label}:{len(pos_acts)} neg={neg_label}:{len(neg_acts)} (fail closed)"
        )
    return g2_mod.fit_status_direction(np.stack(pos_acts), np.stack(neg_acts))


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
    return {
        "n_cells": len(cells), "cells": c.cells_as_dicts(cells),
        "alphas": list(ALPHAS),
        "shared_status_alphas": list(SHARED_STATUS_ALPHAS),
        "default_max_eval": DEFAULT_MAX_EVAL,
        "recommended_max_eval": "all",
        "split": "family_disjoint_status_split (shared with G2)",
        "site_policy": policy,
        "intentional_differences": dict(split_mod.INTENTIONAL_DIFFERENCES),
        "primary_contrast": c.PRIMARY_CONTRASTS["G2n1"],
        "estimate": {
            "hours_a30": est.hours_a30, "hours_a100": est.hours_a100,
            "rupees_a30_gst": est.rupees_a30_gst, "rupees_a100_gst": est.rupees_a100_gst,
            "forwards": est.forwards,
        },
        "proposed_matched_all_arms_estimate_multiplier": policy["proposed_extra_transfer_factor"],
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

    cvp_items = rule_labelled_context_prior(int(cfg.get("n_fit") or N_FIT))
    cs_items = rule_labelled_copy_suppress(int(cfg.get("n_fit") or N_FIT))
    alphas = [float(a) for a in (cfg.get("alphas") or ALPHAS)]

    rows: list[dict[str, Any]] = []
    cosines: dict[str, Any] = {}
    status_dirs: dict[int, np.ndarray] = {}
    n_invalid = 0
    intervention_sites: dict[str, int] = {}
    # Each arm once at its primary site; plus optional assign-site duplicates.
    n_arm_slots = len(ALL_TRANSFER_ARMS) + len(also_assign & set(ALL_TRANSFER_ARMS))
    expected_rows = len(eval_units) * len(layers) * n_arm_slots * len(alphas)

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
        cvp = fit_labelled_direction(loaded, cvp_items, pos_label="context", neg_label="prior", layer=layer)
        copy_d = fit_labelled_direction(loaded, cs_items, pos_label="suppress", neg_label="copy", layer=layer)
        rnd = g2_mod.norm_matched_random(status, seed=split_mod.stable_int_seed(seed, layer, "g2n1-random"))
        cosines[str(layer)] = {
            "status_vs_cvp": cosine(status, cvp),
            "status_vs_copy": cosine(status, copy_d),
            "cvp_vs_copy": cosine(cvp, copy_d),
            "status_vs_random": cosine(status, rnd),
        }
        dirs = {
            "status": status,
            "context_vs_prior": cvp,
            "copy_suppress": copy_d,
            "random": rnd,
        }
        for u in eval_units:
            text = render(loaded.tok, u.program.text, prompt_id=prompt_id)
            ids = list(encode(loaded.tok, text))
            # Clean sham uses status arm primary site so alpha=0 status is bit-comparable.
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
                    })

            for name, direc in dirs.items():
                _emit(name, direc, force_assign=False, site_mode="primary")
                # Preserve distinct assign-site comparison when requested (typically cvp/copy).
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
        "direction_fit_fingerprint": dir_fp,
        "intervention_site": (
            f"primary match_g2_arms={sorted(match_arms)}; "
            f"also_assign={sorted(also_assign)}"
        ),
        "intervention_site_counts": intervention_sites,
        "fit_site": "assign (status); last-token (cvp/copy labelled)",
        "cosines": cosines,
        "primary_contrast": c.PRIMARY_CONTRASTS["G2n1"],
        "intentional_differences": dict(split_mod.INTENTIONAL_DIFFERENCES),
        "coverage": split_mod.coverage_report(status_units, fit_tiers=g2_mod.FIT_TIERS),
    }
    c.write_json(out / "summary.json", summary)
    c.write_json(out / "cosines.json", cosines)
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
    plan = dry_run()
    if dry_run_only:
        return plan
    out.mkdir(parents=True, exist_ok=True)
    device_s = device or str(cfg.get("device") or "cpu")
    run_cfg = {
        **dict(cfg),
        "stage": "G2n1",
        "device": device_s,
        "site_policy": site_policy_from_cfg(cfg),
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
