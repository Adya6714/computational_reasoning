"""Negative-dose status steering along the G2 LIVE−DEAD direction.

Reuses G2 fit/split/sites/intervention path with bipolar alpha grid and
full-grid norm-matched random controls. LIVE preservation is reported.
CPU-safe import (no torch at module top level).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rc.common.manifest import DirtyTreeError, write_manifest
from rc.exp.phase1 import common as c
from rc.exp.phase1 import g2 as g2_mod
from rc.exp.phase1 import g2_split as split_mod

BUDGET_CEILING_RUPEES = 40.0
MODEL_NAME = "qwen3-4b"
QWEN_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
SEED = 141261

# Pre-registered bipolar grid (fixed before execution; do not max-pick post hoc)
NEGATIVE_ALPHAS = (0.0, -0.5, -1.0, -2.0, -4.0)
POSITIVE_ALPHAS = (0.5, 1.0, 2.0, 4.0)
BIPOLAR_ALPHAS = NEGATIVE_ALPHAS + POSITIVE_ALPHAS  # α=0 once

STEER_LAYERS = g2_mod.STEER_LAYERS
FIT_TIERS = g2_mod.FIT_TIERS
DEFAULT_MAX_EVAL = g2_mod.DEFAULT_MAX_EVAL
LIVE_PRESERVE_TOLERANCE = 0.25  # |Δ LIVE margin| mean abs vs α=0; soft report threshold

EXPECTED_COLS = (
    "item_id",
    "pair_role",
    "arm",
    "layer",
    "alpha",
    "metric",
    "clean",
    "steered",
)


def recovered_g2_semantics() -> dict[str, Any]:
    """Document recovered direction, normalization, sites, population from G2."""
    return {
        "direction": "fit_status_direction = DoM(LIVE acts, DEAD acts) at assign; L2-normalized via difference_of_means",
        "normalization": "unit L2 (difference_of_means)",
        "injection_positions": {
            "dead": "condition/note span else assign (g2.steer_positions_for_unit)",
            "live": "assign",
        },
        "fit_site": "assign",
        "layers": list(STEER_LAYERS),
        "fit_tiers": list(FIT_TIERS),
        "eval_population": "family_disjoint holdout via g2_split (fresh if no pinned eval_item_ids)",
        "default_max_eval": DEFAULT_MAX_EVAL,
        "positive_g2_alphas": list(g2_mod.DEFAULT_ALPHAS),
        "bipolar_alphas": list(BIPOLAR_ALPHAS),
        "random_control": "norm_matched_random at every alpha (not alpha=1 only)",
        "source_module": "rc.exp.phase1.g2",
    }


def estimate_forwards(
    *,
    n_eval: int = DEFAULT_MAX_EVAL,
    n_layers: int = len(STEER_LAYERS),
    n_alphas: int = len(BIPOLAR_ALPHAS),
    n_fit_units: int = 120,
    with_generation: bool = False,
) -> dict[str, Any]:
    # Fit: one forward per (fit_unit, layer) for resid capture
    fit_fwd = n_fit_units * n_layers
    # Eval: hooked clean (α=0 sham) once per unit×layer, then status+random × alphas
    eval_fwd = n_eval * n_layers * (1 + n_alphas * 2)
    gen_fwd = n_eval * n_layers * 2 if with_generation else 0  # sample negative status decodes
    total = fit_fwd + eval_fwd + gen_fwd
    est = c.cost_from_forwards(
        total,
        model_family_name="qwen",
        setup_hours=0.25,
        notes=[
            f"fit_forwards={fit_fwd}",
            f"eval_forwards={eval_fwd}_status+random_full_grid",
            f"generate_forwards={gen_fwd}",
            f"n_eval={n_eval}",
            f"n_layers={n_layers}",
            f"n_alphas={n_alphas}",
            f"budget_ceiling_rs={BUDGET_CEILING_RUPEES}",
            f"calibrated_sec_per_fwd={c.SEC_PER_FORWARD_QWEN3_4B}",
        ],
    )
    return {
        "forwards": total,
        "fit_forwards": fit_fwd,
        "eval_forwards": eval_fwd,
        "generate_forwards": gen_fwd,
        "estimate": c.estimate_dict(est),
        "within_budget": est.rupees_a100_gst <= BUDGET_CEILING_RUPEES,
        "budget_ceiling_rupees": BUDGET_CEILING_RUPEES,
        "go_nogo": "GO" if est.rupees_a100_gst <= BUDGET_CEILING_RUPEES else "NO-GO",
    }


def dry_run_plan(
    *,
    n_eval: int = DEFAULT_MAX_EVAL,
    n_layers: int = len(STEER_LAYERS),
    with_generation: bool = False,
) -> dict[str, Any]:
    cost = estimate_forwards(n_eval=n_eval, n_layers=n_layers, with_generation=with_generation)
    return {
        "semantics": recovered_g2_semantics(),
        "n_eval": n_eval,
        "n_layers": n_layers,
        "alphas": list(BIPOLAR_ALPHAS),
        "arms": ["status", "random"],
        "controls": [
            "alpha0_bit_identity",
            "norm_matched_random_full_grid",
            "LIVE_preservation",
        ],
        "cost": cost,
        "model": MODEL_NAME,
        "revision": QWEN_REVISION,
        "success_rule": (
            "DEAD improvement under negative status must exceed matched random and not be "
            "explained by generic degradation; LIVE must stay within tolerance."
        ),
    }


def verify_direction_sign(live: np.ndarray, dead: np.ndarray) -> dict[str, Any]:
    """Positive projection of LIVE onto status direction (LIVE−DEAD)."""
    direction = g2_mod.fit_status_direction(live, dead)
    live_m = live.mean(axis=0)
    dead_m = dead.mean(axis=0)
    live_proj = float(np.dot(live_m, direction))
    dead_proj = float(np.dot(dead_m, direction))
    return {
        "direction_norm": float(np.linalg.norm(direction)),
        "live_proj": live_proj,
        "dead_proj": dead_proj,
        "sign_ok": live_proj > dead_proj,
        "note": "status = LIVE−DEAD; LIVE should project higher than DEAD",
    }


def run_negative_steer_compute(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    loaded,
    units: Sequence[Any] | None = None,
    max_eval: int | None = DEFAULT_MAX_EVAL,
) -> dict[str, Any]:
    """Fit status direction; steer ±α with random controls; report DEAD/LIVE effects."""
    import time

    from rc.exp import exec_status as mech
    from rc.exp import exec_status_repr as repr_mod
    from rc.run.prompts import encode, render

    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    prompt_id = str(cfg.get("prompt_id") or "P1b")
    if units is None:
        items = Path(str(cfg.get("exec_items") or cfg.get("items") or "store/exec_status_v3"))
        units = repr_mod.units_from_records(mech.load_exec_records(items), set_name="v3")
    units = list(units)
    seed = int(cfg.get("seed") or SEED)
    max_eval_cfg = split_mod.parse_max_eval(cfg.get("max_eval"), default=max_eval)
    pinned = cfg.get("eval_item_ids")
    split = split_mod.family_disjoint_status_split(
        units,
        seed=seed,
        fit_tiers=FIT_TIERS,
        max_eval=max_eval_cfg,
        eval_item_ids=list(pinned) if pinned else None,
    )
    train = list(split.train)
    eval_units = list(split.eval)
    split_mod.dump_split_manifest(out / "split_manifest.json", split)

    layers = [L for L in STEER_LAYERS if L < loaded.n_layers] or list(range(min(2, loaded.n_layers)))
    directions: dict[int, np.ndarray] = {}
    sign_audits: dict[str, Any] = {}
    for layer in layers:
        live_acts: list[np.ndarray] = []
        dead_acts: list[np.ndarray] = []
        for u in train:
            text = render(loaded.tok, u.program.text, prompt_id=prompt_id)
            ids = list(encode(loaded.tok, text))
            pos = repr_mod.span_positions(loaded.tok, u, "assign") or [max(0, len(ids) - 2)]
            act = g2_mod._resid_at(loaded, ids, layer, pos).mean(axis=0)
            (live_acts if u.pair_role == "live" else dead_acts).append(act)
        if not live_acts or not dead_acts:
            raise RuntimeError(
                f"negative_steer: cannot fit status at L{layer}: "
                f"live={len(live_acts)} dead={len(dead_acts)}"
            )
        live_stack = np.stack(live_acts)
        dead_stack = np.stack(dead_acts)
        directions[layer] = g2_mod.fit_status_direction(live_stack, dead_stack)
        sign_audits[str(layer)] = verify_direction_sign(live_stack, dead_stack)
        if not sign_audits[str(layer)]["sign_ok"]:
            raise RuntimeError(f"direction sign inverted at L{layer}: {sign_audits[str(layer)]}")

    dir_fp = split_mod.direction_fingerprint(directions)
    alphas = [float(a) for a in (cfg.get("alphas") or BIPOLAR_ALPHAS)]
    # Ensure unique sorted for stable rows but keep 0 and both signs
    # Keep declaration order for reporting
    n_layers = len(layers)
    expected_rows = len(eval_units) * n_layers * len(alphas) * 2
    rows: list[dict[str, Any]] = []
    n_invalid = 0
    n_forwards = len(train) * n_layers  # fit
    intervention_sites: dict[str, int] = {}
    with_gen = bool(cfg.get("with_generation", False))

    for u in eval_units:
        text = render(loaded.tok, u.program.text, prompt_id=prompt_id)
        ids = list(encode(loaded.tok, text))
        steer_pos, site = g2_mod.steer_positions_for_unit(loaded, u, ids)
        intervention_sites[site] = intervention_sites.get(site, 0) + 1
        for layer, direc in directions.items():
            clean = g2_mod._steer_at(
                loaded,
                ids,
                layer=layer,
                positions=steer_pos,
                direction=direc,
                alpha=0.0,
                v=u.v,
                baseline=u.baseline,
            )
            n_forwards += 1
            clean_m = float(clean["log_odds_v_vs_baseline"])
            rnd = g2_mod.norm_matched_random(
                direc,
                seed=split_mod.stable_int_seed(seed, layer, u.item_id, "negsteer-random"),
            )
            for alpha in alphas:
                for arm, direction in (("status", direc), ("random", rnd)):
                    steered = g2_mod._steer_at(
                        loaded,
                        ids,
                        layer=layer,
                        positions=steer_pos,
                        direction=direction,
                        alpha=alpha,
                        v=u.v,
                        baseline=u.baseline,
                    )
                    n_forwards += 1
                    steered_m = float(steered["log_odds_v_vs_baseline"])
                    if abs(alpha) < 1e-12 and arm == "status":
                        if steered_m != clean_m:
                            raise RuntimeError(
                                f"alpha=0 not bit-identical: clean={clean_m!r} a0={steered_m!r} "
                                f"item={u.item_id} L{layer}"
                            )
                        c.sanity_gate(clean_m, steered_m, label=f"negsteer_a0_{u.item_id}_L{layer}")
                    metric = steered_m - clean_m
                    if not math.isfinite(metric) or not math.isfinite(clean_m):
                        n_invalid += 1
                    row: dict[str, Any] = {
                        "item_id": u.item_id,
                        "family_id": u.family_id,
                        "pair_role": u.pair_role,
                        "tier": u.tier,
                        "arm": arm,
                        "layer": layer,
                        "alpha": alpha,
                        "clean": clean_m,
                        "steered": steered_m,
                        "metric": metric,
                        "p_v": float(steered["p_v"]),
                        "intervention_site": site,
                        "random_seed": split_mod.stable_int_seed(
                            seed, layer, u.item_id, "negsteer-random"
                        ),
                    }
                    if with_gen and arm == "status" and alpha in (0.0, -1.0, -2.0):
                        # Affordable short decode for DEAD correction / LIVE accuracy
                        import torch

                        from rc.run import hooks
                        from rc.exp.exec_status_repr import add_direction_at_positions

                        device = next(loaded.model.parameters()).device
                        inp = torch.tensor([list(ids)], device=device)
                        if abs(alpha) < 1e-12:
                            ctx = hooks.sham(loaded, "resid", layer, list(steer_pos))
                        else:
                            store: dict = {}
                            with hooks.capture(loaded, "resid", [layer], store, list(steer_pos)):
                                with torch.no_grad():
                                    loaded.model(input_ids=inp, use_cache=False)
                            base = store[("resid", layer)][0]
                            values = add_direction_at_positions(base, list(steer_pos), direction, alpha)
                            ctx = hooks.patch_resid(loaded, layer, list(steer_pos), values)
                        with ctx:
                            with torch.no_grad():
                                out_ids = loaded.model.generate(
                                    inp,
                                    max_new_tokens=4,
                                    do_sample=False,
                                    pad_token_id=getattr(loaded.tok, "eos_token_id", None),
                                )
                        n_forwards += 1
                        gen = loaded.tok.decode(out_ids[0, len(ids) :].tolist())
                        digits = "".join(ch for ch in gen if ch.isdigit())
                        parsed = int(digits) if digits else None
                        row["gen_text"] = gen.strip()[:32]
                        row["gen_parsed"] = parsed
                        row["exact_assigned"] = int(parsed == u.v) if parsed is not None else 0
                        row["exact_baseline"] = int(parsed == u.baseline) if parsed is not None else 0
                    rows.append(row)

    path = c.write_rows_parquet(out, rows)
    import pandas as pd

    df = pd.DataFrame(rows)

    # DEAD: negative α should increase baseline preference ⇒ decrease assigned margin (metric < 0)
    # Report mean metric by role × arm × alpha (full grid; no max-picking)
    role_summaries = []
    for role in ("dead", "live"):
        sub = df[df.pair_role == role]
        for arm in ("status", "random"):
            for alpha in alphas:
                cell = sub[(sub.arm == arm) & (sub.alpha == alpha)]
                if len(cell) == 0:
                    continue
                role_summaries.append(
                    {
                        "pair_role": role,
                        "arm": arm,
                        "alpha": alpha,
                        "n": int(len(cell)),
                        "mean_metric": float(cell["metric"].mean()),
                        "mean_steered": float(cell["steered"].mean()),
                        "mean_clean": float(cell["clean"].mean()),
                    }
                )

    # Excess of status over random at each negative alpha on DEAD
    excess = []
    for alpha in alphas:
        if alpha >= 0:
            continue
        st = df[(df.pair_role == "dead") & (df.arm == "status") & (df.alpha == alpha)]
        rd = df[(df.pair_role == "dead") & (df.arm == "random") & (df.alpha == alpha)]
        if len(st) == 0 or len(rd) == 0:
            continue
        # For DEAD, improvement = reduction in assigned log-odds vs clean (more negative metric)
        excess.append(
            {
                "alpha": alpha,
                "mean_status_metric": float(st["metric"].mean()),
                "mean_random_metric": float(rd["metric"].mean()),
                "status_minus_random": float(st["metric"].mean() - rd["metric"].mean()),
                "n_status": int(len(st)),
                "n_random": int(len(rd)),
            }
        )

    # LIVE preservation: |metric| under negative status
    live_neg = df[(df.pair_role == "live") & (df.arm == "status") & (df.alpha < 0)]
    live_preserve = {
        "n": int(len(live_neg)),
        "mean_abs_metric": float(live_neg["metric"].abs().mean()) if len(live_neg) else None,
        "tolerance": LIVE_PRESERVE_TOLERANCE,
        "within_tolerance": (
            bool(float(live_neg["metric"].abs().mean()) <= LIVE_PRESERVE_TOLERANCE)
            if len(live_neg)
            else None
        ),
    }

    gen_summary = {}
    if with_gen and "exact_assigned" in df.columns:
        for role in ("dead", "live"):
            for alpha in (0.0, -1.0, -2.0):
                cell = df[(df.pair_role == role) & (df.arm == "status") & (df.alpha == alpha)]
                if len(cell) == 0 or "exact_assigned" not in cell.columns:
                    continue
                gen_summary[f"{role}_a{alpha}"] = {
                    "n": int(len(cell)),
                    "exact_assigned_rate": float(cell["exact_assigned"].mean()),
                    "exact_baseline_rate": float(cell["exact_baseline"].mean())
                    if "exact_baseline" in cell.columns
                    else None,
                }

    summary = {
        **split.audit_counts(),
        "n_rows": len(rows),
        "expected_rows": expected_rows,
        "n_forwards_observed": n_forwards,
        "n_invalid_nonfinite": n_invalid,
        "layers": layers,
        "alphas": alphas,
        "direction_fit_fingerprint": dir_fp,
        "direction_sign_audits": sign_audits,
        "intervention_site": "dead:condition_else_assign; live:assign",
        "intervention_site_counts": intervention_sites,
        "fit_site": "assign",
        "role_summaries": role_summaries,
        "dead_negative_excess_vs_random": excess,
        "live_preservation": live_preserve,
        "generation": gen_summary,
        "semantics": recovered_g2_semantics(),
        "primary_contrast": (
            "DEAD assigned-margin change under negative status vs matched random; "
            "LIVE preservation"
        ),
        "coverage": split_mod.coverage_report(units, fit_tiers=FIT_TIERS),
        "budget_ceiling_rupees": BUDGET_CEILING_RUPEES,
        "model": MODEL_NAME,
        "revision": QWEN_REVISION,
    }
    c.write_json(out / "summary.json", summary)
    c.write_json(out / "direction_sign_audits.json", sign_audits)
    return {
        "n_rows": len(rows),
        "gpu_seconds": time.time() - t0,
        "n_forwards": n_forwards,
        "rows_path": str(path),
        "direction_fit_fingerprint": dir_fp,
        "summary": summary,
    }


def run_negative_steer(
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
    n_eval = int(cfg.get("max_eval") or DEFAULT_MAX_EVAL)
    plan = dry_run_plan(n_eval=n_eval, with_generation=bool(cfg.get("with_generation", False)))
    if dry_run_only:
        return plan
    if not plan["cost"]["within_budget"]:
        raise RuntimeError(
            f"negative steer estimate {plan['cost']['estimate']['rupees_a100_gst']} "
            f"exceeds ceiling {BUDGET_CEILING_RUPEES}"
        )
    out.mkdir(parents=True, exist_ok=True)
    device_s = device or str(cfg.get("device") or "cpu")
    run_cfg = {
        **dict(cfg),
        "stage": "negative_steer",
        "device": device_s,
        "model": MODEL_NAME,
        "revision": QWEN_REVISION,
        "alphas": list(BIPOLAR_ALPHAS),
        "layers": list(STEER_LAYERS),
        "cost": plan["cost"],
        "local_files_only": bool(cfg.get("local_files_only", True)),
        **c.primary_contrast_block(
            "G2",
            {"negative_steer": "DEAD metric(status,α<0) - metric(random,α<0); LIVE preserve"},
        ),
    }
    try:
        manifest = write_manifest(out, run_cfg)
    except DirtyTreeError:
        raise
    c.write_json(out / "plan.json", plan)
    if loaded is None:
        from rc.exp import e2_interchange as e2

        loaded = e2.load_model(
            {
                **dict(cfg),
                "model": cfg.get("model") or MODEL_NAME,
                "device": device_s,
                "local_files_only": bool(cfg.get("local_files_only", True)),
            }
        )
    result = run_negative_steer_compute(cfg, out, loaded=loaded, units=units)
    c.finish_step(
        out,
        manifest,
        experiment="negative_steer",
        gpu_seconds=float(result.get("gpu_seconds") or 0.0),
        forwards=int(result.get("n_forwards") or 0),
        forwards_basis="observed_fit_and_steer",
        model_family_name="qwen",
        model=MODEL_NAME,
    )
    return {"out": str(out), "plan": plan, "result": result}
