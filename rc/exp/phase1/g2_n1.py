"""G2 N1: comparison directions — context-vs-prior (Minder et al. 2025) and copy suppression (Ortu/McDougall).

Fit each on a small rule-labelled set; norm-match; report cosine with status and transfer effects.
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

N_FIT = 32
STEER_LAYERS = g2_mod.STEER_LAYERS
ALPHAS = (0.0, 1.0, 2.0)


def rule_labelled_context_prior(n: int = N_FIT) -> list[dict[str, Any]]:
    """Synthetic CCS-style pairs: context says X, prior is Y; label which intent wins in the text."""
    rows = []
    cities = [("Paris", "France", "England"), ("Berlin", "Germany", "Spain"), ("Tokyo", "Japan", "Canada")]
    for i in range(n):
        city, prior, fake = cities[i % len(cities)]
        # context-follow: counterfactual context + ask for context answer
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
        d = np.zeros(loaded.d_model, dtype=np.float64)
        d[0] = 1.0
        return d
    return g2_mod.fit_status_direction(np.stack(pos_acts), np.stack(neg_acts))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    aa, bb = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    if denom < 1e-12:
        return float("nan")
    return float(np.dot(aa, bb) / denom)


def plan_cells(*, n_eval: int = 40) -> list[c.Cell]:
    return [
        c.Cell("G2n1", "fit", "context_vs_prior", N_FIT, {"cite": "Minder et al. 2025"}),
        c.Cell("G2n1", "fit", "copy_suppress", N_FIT, {"cite": "Ortu et al. 2024 / McDougall"}),
        c.Cell("G2n1", "cosine", "vs_status", 3, {"dirs": "status,cvp,copy,random"}),
        c.Cell("G2n1", "transfer", "vs_status_random", n_eval * len(STEER_LAYERS) * len(ALPHAS), {
            "primary": "transfer_effect_vs_status_and_random",
        }),
    ]


def estimate(*, n_eval: int = 40) -> c.CostEstimate:
    forwards = N_FIT * 4 + n_eval * len(STEER_LAYERS) * (1 + len(ALPHAS) * 3)
    return c.cost_from_forwards(
        forwards,
        model_family_name="qwen",
        notes=[f"primary contrast: {c.PRIMARY_CONTRASTS['G2n1']}", f"forwards≈{forwards}"],
    )


def dry_run(**kwargs: Any) -> dict[str, Any]:
    cells = plan_cells()
    est = estimate()
    return {
        "n_cells": len(cells), "cells": c.cells_as_dicts(cells),
        "primary_contrast": c.PRIMARY_CONTRASTS["G2n1"],
        "estimate": {
            "hours_a30": est.hours_a30, "hours_a100": est.hours_a100,
            "rupees_a30_gst": est.rupees_a30_gst, "rupees_a100_gst": est.rupees_a100_gst,
            "forwards": est.forwards,
        },
    }


def run_g2n1_compute(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    loaded,
    status_units: Sequence[Any] | None = None,
    max_eval: int = 24,
) -> dict[str, Any]:
    import time

    from rc.exp import exec_status as mech
    from rc.exp import exec_status_repr as repr_mod
    from rc.run.prompts import encode, render

    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    prompt_id = str(cfg.get("prompt_id") or "P1b")
    layers = [L for L in STEER_LAYERS if L < loaded.n_layers] or list(range(min(2, loaded.n_layers)))

    if status_units is None:
        items = Path(str(cfg.get("exec_items") or cfg.get("items") or "store/exec_status_v3"))
        status_units = repr_mod.units_from_records(mech.load_exec_records(items), set_name="v3")
    status_units = list(status_units)[: max(int(cfg.get("max_eval") or max_eval), 8)]

    cvp_items = rule_labelled_context_prior(int(cfg.get("n_fit") or N_FIT))
    cs_items = rule_labelled_copy_suppress(int(cfg.get("n_fit") or N_FIT))

    # Fit status on T2/T3 assign if possible
    fit_units = [u for u in status_units if getattr(u, "tier", "") in ("T2", "T3")] or status_units
    rows: list[dict[str, Any]] = []
    cosines: dict[str, Any] = {}

    for layer in layers:
        live_acts: list[np.ndarray] = []
        dead_acts: list[np.ndarray] = []
        for u in fit_units:
            if u.pair_role not in ("live", "dead"):
                continue
            text = render(loaded.tok, u.program.text, prompt_id=prompt_id)
            ids = list(encode(loaded.tok, text))
            pos = repr_mod.span_positions(loaded.tok, u, "assign") or [max(0, len(ids) - 2)]
            act = g2_mod._resid_at(loaded, ids, layer, pos).mean(axis=0)
            (live_acts if u.pair_role == "live" else dead_acts).append(act)
        status = (
            g2_mod.fit_status_direction(np.stack(live_acts), np.stack(dead_acts))
            if live_acts and dead_acts
            else np.eye(1, loaded.d_model).ravel()
        )
        cvp = fit_labelled_direction(loaded, cvp_items, pos_label="context", neg_label="prior", layer=layer)
        copy_d = fit_labelled_direction(loaded, cs_items, pos_label="suppress", neg_label="copy", layer=layer)
        rnd = g2_mod.norm_matched_random(status, seed=int(cfg.get("seed") or 0) + layer)
        cosines[str(layer)] = {
            "status_vs_cvp": cosine(status, cvp),
            "status_vs_copy": cosine(status, copy_d),
            "cvp_vs_copy": cosine(cvp, copy_d),
            "status_vs_random": cosine(status, rnd),
        }
        dirs = {"status": status, "context_vs_prior": cvp, "copy_suppress": copy_d, "random": rnd}
        for u in status_units[:max_eval]:
            text = render(loaded.tok, u.program.text, prompt_id=prompt_id)
            ids = list(encode(loaded.tok, text))
            pos = repr_mod.span_positions(loaded.tok, u, "assign") or [max(0, len(ids) - 2)]
            clean = g2_mod._steer_at(
                loaded, ids, layer=layer, positions=pos, direction=status, alpha=0.0, v=u.v, baseline=u.baseline,
            )
            clean_m = float(clean["log_odds_v_vs_baseline"])
            for name, direc in dirs.items():
                for alpha in ALPHAS:
                    steered = g2_mod._steer_at(
                        loaded, ids, layer=layer, positions=pos, direction=direc,
                        alpha=float(alpha), v=u.v, baseline=u.baseline,
                    )
                    if abs(alpha) < 1e-12:
                        c.sanity_gate(clean_m, float(steered["log_odds_v_vs_baseline"]), label=f"g2n1_{name}_{u.item_id}")
                    rows.append({
                        "item_id": u.item_id, "arm": name, "layer": layer, "alpha": float(alpha),
                        "clean": clean_m, "steered": float(steered["log_odds_v_vs_baseline"]),
                        "metric": float(steered["log_odds_v_vs_baseline"] - clean_m),
                        "cosine_vs_status": cosine(direc, status),
                    })

    path = c.write_rows_parquet(out, rows)
    c.write_json(out / "summary.json", {
        "n_rows": len(rows), "cosines": cosines, "primary_contrast": c.PRIMARY_CONTRASTS["G2n1"],
    })
    c.write_json(out / "cosines.json", cosines)
    return {"n_rows": len(rows), "gpu_seconds": time.time() - t0, "rows_path": str(path), "cosines": cosines}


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
    run_cfg = {**dict(cfg), "stage": "G2n1", "device": device_s, **c.primary_contrast_block("G2n1")}
    try:
        manifest = write_manifest(out, run_cfg)
    except DirtyTreeError:
        raise
    c.write_json(out / "plan.json", plan)
    if loaded is None:
        from rc.exp import e2_interchange as e2

        loaded = e2.load_model({**dict(cfg), "model": cfg.get("model") or "qwen3-4b", "device": device_s})
    result = run_g2n1_compute(cfg, out, loaded=loaded, status_units=units)
    c.finish_step(out, manifest, experiment="G2n1", gpu_seconds=float(result.get("gpu_seconds") or 0.0), forwards=None, forwards_basis="n_rows_not_equivalent", model_family_name="qwen", model=str(cfg.get("model") or "qwen3-4b"))
    return {"out": str(out), "plan": plan, "result": result}
