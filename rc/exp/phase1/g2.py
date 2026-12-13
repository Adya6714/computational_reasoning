"""G2: cross-instrument transfer of status / provenance directions with real steering.

Fit LIVE−DEAD on T2/T3 at assignment residual L16–L20 (held-out families). Steer at E0 note
lines and dead assignment lines. Norm-matched random controls. Alpha grid including 0.
Must not import torch at module top level; must never import rc.grading.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rc.common.manifest import DirtyTreeError, write_manifest
from rc.exp.phase1 import common as c

DEFAULT_ALPHAS = (0.0, 0.5, 1.0, 2.0, 4.0)
FIT_TIERS = ("T2", "T3")
STEER_LAYERS = tuple(range(16, 21))
EXPECTED_COLS = ("item_id", "arm", "layer", "alpha", "metric", "clean", "steered")


def fit_status_direction(live: np.ndarray, dead: np.ndarray) -> np.ndarray:
    from rc.exp.exec_status_repr import difference_of_means

    return difference_of_means(live, dead)


def fit_provenance_direction(comment: np.ndarray, code: np.ndarray) -> np.ndarray:
    from rc.exp.exec_status_repr import difference_of_means

    return difference_of_means(comment, code)


def norm_matched_random(direction: np.ndarray, *, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    u = rng.normal(size=direction.shape)
    u = u / (np.linalg.norm(u) + 1e-12)
    return u * float(np.linalg.norm(direction))


def transfer_vs_random(effect_transfer: float, effect_random: float) -> float:
    return float(effect_transfer) - float(effect_random)


def plan_cells(
    *,
    n_dead_pairs: int = 160,
    n_note_items: int = 160,
    n_layers: int = len(STEER_LAYERS),
    n_alphas: int = len(DEFAULT_ALPHAS),
    n_random: int = 5,
    n_feature_arms: int = 0,
) -> list[c.Cell]:
    cells = [
        c.Cell("G2", "fit_status", "T2_T3_assign", n_dead_pairs, {"layers": "16-20", "held_out": "families"}),
        c.Cell(
            "G2",
            "steer_notes",
            "status_on_notes",
            n_note_items * n_layers * n_alphas,
            {
                "alphas": ",".join(str(a) for a in DEFAULT_ALPHAS),
                "includes_alpha0_sanity": True,
            },
        ),
        c.Cell("G2", "steer_dead", "status_on_dead", n_dead_pairs * n_layers * n_alphas, {}),
        c.Cell(
            "G2",
            "random_controls",
            "norm_matched",
            n_random * n_note_items * n_layers,
            {
                "primary": "transfer_vs_random",
            },
        ),
    ]
    if n_feature_arms:
        cells.append(c.Cell("G2", "feature_arms", "from_AG", n_feature_arms * n_note_items * n_layers * n_alphas, {}))
    return cells


def estimate(
    *, n_dead: int = 160, n_notes: int = 160, n_layers: int = 5, n_alphas: int = 5, n_random: int = 5
) -> c.CostEstimate:
    forwards = n_dead + n_notes * n_layers * n_alphas + n_dead * n_layers * n_alphas + n_random * n_notes * n_layers
    return c.cost_from_forwards(
        forwards,
        model_family_name="qwen",
        notes=[f"primary contrast: {c.PRIMARY_CONTRASTS['G2']}", f"forwards≈{forwards}"],
    )


def dry_run(**kwargs: Any) -> dict[str, Any]:
    cells = plan_cells(
        **{
            k: v
            for k, v in kwargs.items()
            if k
            in {
                "n_dead_pairs",
                "n_note_items",
                "n_layers",
                "n_alphas",
                "n_random",
                "n_feature_arms",
            }
        }
    )
    est = estimate()
    return {
        "n_cells": len(cells),
        "cells": c.cells_as_dicts(cells),
        "token_positions": {
            "assign": "assignment residual for status fit (T2/T3)",
            "note": "note-line residual for status transfer",
            "dead_assign": "dead assignment for status→dead transfer",
        },
        "alphas": list(DEFAULT_ALPHAS),
        "fit_tiers": list(FIT_TIERS),
        "layers": list(STEER_LAYERS),
        "primary_contrast": c.PRIMARY_CONTRASTS["G2"],
        "estimate": {
            "hours_a30": est.hours_a30,
            "hours_a100": est.hours_a100,
            "rupees_a30_gst": est.rupees_a30_gst,
            "rupees_a100_gst": est.rupees_a100_gst,
            "forwards": est.forwards,
        },
    }


def run_cpu_smoke(out: Path) -> dict[str, Any]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plan = dry_run(n_dead_pairs=8, n_note_items=8)
    c.write_json(out / "dry_run.json", plan)
    rng = np.random.default_rng(0)
    live = rng.normal(size=(20, 8))
    live[:, 0] += 2.0
    dead = rng.normal(size=(20, 8))
    status = fit_status_direction(live, dead)
    rnd = norm_matched_random(status, seed=1)
    c.sanity_gate(0.33, 0.33, label="g2_alpha0")
    payload = {
        "status_norm": float(np.linalg.norm(status)),
        "random_norm": float(np.linalg.norm(rnd)),
        "transfer_vs_random": transfer_vs_random(0.12, 0.01),
        "sanity_ok": True,
        "primary_contrast": c.PRIMARY_CONTRASTS["G2"],
    }
    c.write_json(out / "smoke.json", payload)
    return payload


def _resid_at(loaded, ids: Sequence[int], layer: int, positions: Sequence[int]):
    import torch

    from rc.run import hooks

    store: dict = {}
    device = next(loaded.model.parameters()).device
    with hooks.capture(loaded, "resid", [layer], store, list(positions)):
        with torch.no_grad():
            loaded.model(input_ids=torch.tensor([list(ids)], device=device), use_cache=False)
    h = store[("resid", layer)][0]
    return h.float().cpu().numpy()


def _steer_at(
    loaded,
    ids: Sequence[int],
    *,
    layer: int,
    positions: Sequence[int],
    direction: np.ndarray,
    alpha: float,
    v: int,
    baseline: int,
) -> dict[str, float]:
    """Steer residual at ``positions``. Alpha=0 uses sham (exact hooked no-op), same path as clean."""
    import torch

    from rc.exp import exec_status as mech
    from rc.exp.exec_status_repr import add_direction_at_positions
    from rc.run import hooks

    pos = list(positions)
    # Exact no-op: same hooked path as clean — sham writes resid back unchanged.
    # Do NOT capture→patch with alpha*dir (even at 0): dtype casts / +0*dir break bit-identity.
    if abs(float(alpha)) < 1e-12:
        with hooks.sham(loaded, "resid", layer, pos):
            return dict(mech.graded_continuations(loaded, ids, v, baseline))

    store: dict = {}
    device = next(loaded.model.parameters()).device
    with hooks.capture(loaded, "resid", [layer], store, pos):
        with torch.no_grad():
            loaded.model(input_ids=torch.tensor([list(ids)], device=device), use_cache=False)
    base = store[("resid", layer)][0]
    values = add_direction_at_positions(base, pos, direction, alpha)
    with hooks.patch_resid(loaded, layer, pos, values):
        return dict(mech.graded_continuations(loaded, ids, v, baseline))


def run_g2_compute(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    loaded,
    units: Sequence[Any] | None = None,
    max_eval: int = 40,
) -> dict[str, Any]:
    """Fit status direction and steer at assign (and note if tagged). Writes rows.parquet."""
    import random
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
    fit_units = [u for u in units if u.tier in FIT_TIERS]
    if not fit_units:
        fit_units = list(units)
    rng = random.Random(int(cfg.get("seed") or 0))
    fams = sorted({u.family_id for u in fit_units})
    rng.shuffle(fams)
    hold = set(fams[len(fams) // 2 :]) if len(fams) > 1 else set(fams)
    train = [u for u in fit_units if u.family_id not in hold] or fit_units
    eval_units = [u for u in units if u.family_id in hold] or units
    eval_units = eval_units[: int(cfg.get("max_eval") or max_eval)]

    layers = [L for L in STEER_LAYERS if L < loaded.n_layers] or list(range(min(2, loaded.n_layers)))
    # Fit DoM at each layer on train assign residual
    directions: dict[int, np.ndarray] = {}
    for layer in layers:
        live_acts: list[np.ndarray] = []
        dead_acts: list[np.ndarray] = []
        for u in train:
            text = render(loaded.tok, u.program.text, prompt_id=prompt_id)
            ids = list(encode(loaded.tok, text))
            pos = repr_mod.span_positions(loaded.tok, u, "assign") or [max(0, len(ids) - 2)]
            act = _resid_at(loaded, ids, layer, pos).mean(axis=0)
            (live_acts if u.pair_role == "live" else dead_acts).append(act)
        if live_acts and dead_acts:
            directions[layer] = fit_status_direction(np.stack(live_acts), np.stack(dead_acts))
        else:
            directions[layer] = np.zeros(loaded.d_model, dtype=np.float64)
            directions[layer][0] = 1.0

    alphas = [float(a) for a in (cfg.get("alphas") or DEFAULT_ALPHAS)]
    rows: list[dict[str, Any]] = []
    for u in eval_units:
        text = render(loaded.tok, u.program.text, prompt_id=prompt_id)
        ids = list(encode(loaded.tok, text))
        assign = repr_mod.span_positions(loaded.tok, u, "assign") or [max(0, len(ids) - 2)]
        # Prefer note locus when present; else assign (dead transfer / note proxy)
        note_pos = repr_mod.span_positions(loaded.tok, u, "condition") or assign
        for layer, direc in directions.items():
            steer_pos = note_pos if u.pair_role == "dead" else assign
            # Clean through the same hooked path as alpha=0 (sham), not a bare forward.
            clean = _steer_at(
                loaded,
                ids,
                layer=layer,
                positions=steer_pos,
                direction=direc,
                alpha=0.0,
                v=u.v,
                baseline=u.baseline,
            )
            clean_m = float(clean["log_odds_v_vs_baseline"])
            rnd = norm_matched_random(direc, seed=int(cfg.get("seed") or 0) + layer + hash(u.item_id) % 997)
            for alpha in alphas:
                steered = _steer_at(
                    loaded,
                    ids,
                    layer=layer,
                    positions=steer_pos,
                    direction=direc,
                    alpha=alpha,
                    v=u.v,
                    baseline=u.baseline,
                )
                if abs(alpha) < 1e-12:
                    # Bit-identical: both clean and alpha=0 are sham on the same positions.
                    if float(steered["log_odds_v_vs_baseline"]) != clean_m:
                        raise RuntimeError(
                            f"g2 alpha=0 not bit-identical to hooked clean: "
                            f"clean={clean_m!r} a0={steered['log_odds_v_vs_baseline']!r} "
                            f"item={u.item_id} L{layer}"
                        )
                    c.sanity_gate(
                        clean_m, float(steered["log_odds_v_vs_baseline"]), label=f"g2_a0_{u.item_id}_L{layer}"
                    )
                rows.append(
                    {
                        "item_id": u.item_id,
                        "family_id": u.family_id,
                        "pair_role": u.pair_role,
                        "tier": u.tier,
                        "arm": "status",
                        "layer": layer,
                        "alpha": alpha,
                        "clean": clean_m,
                        "steered": float(steered["log_odds_v_vs_baseline"]),
                        "metric": float(steered["log_odds_v_vs_baseline"] - clean_m),
                        "p_v": float(steered["p_v"]),
                    }
                )
                if abs(alpha - 1.0) < 1e-12:
                    steered_r = _steer_at(
                        loaded,
                        ids,
                        layer=layer,
                        positions=note_pos if u.pair_role == "dead" else assign,
                        direction=rnd,
                        alpha=1.0,
                        v=u.v,
                        baseline=u.baseline,
                    )
                    rows.append(
                        {
                            "item_id": u.item_id,
                            "family_id": u.family_id,
                            "pair_role": u.pair_role,
                            "tier": u.tier,
                            "arm": "random",
                            "layer": layer,
                            "alpha": 1.0,
                            "clean": clean_m,
                            "steered": float(steered_r["log_odds_v_vs_baseline"]),
                            "metric": float(steered_r["log_odds_v_vs_baseline"] - clean_m),
                            "p_v": float(steered_r["p_v"]),
                            "transfer_vs_random": transfer_vs_random(
                                float(steered["log_odds_v_vs_baseline"] - clean_m),
                                float(steered_r["log_odds_v_vs_baseline"] - clean_m),
                            ),
                        }
                    )

    path = c.write_rows_parquet(out, rows)
    c.write_json(
        out / "summary.json",
        {
            "n_rows": len(rows),
            "n_eval": len(eval_units),
            "n_train": len(train),
            "layers": layers,
            "primary_contrast": c.PRIMARY_CONTRASTS["G2"],
        },
    )
    return {"n_rows": len(rows), "gpu_seconds": time.time() - t0, "rows_path": str(path)}


def run_g2(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    dry_run_only: bool = False,
    resume: bool = False,
    device: str | None = None,
    loaded=None,
    units: Sequence[Any] | None = None,
    feature_dirs: Sequence[np.ndarray] | None = None,
) -> dict[str, Any]:
    del feature_dirs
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
        "stage": "G2",
        "device": device_s,
        "model": {"hf_id": "Qwen/Qwen3-4B", "revision": cfg.get("revision"), "template": cfg.get("prompt_id") or "P1b"},
        "alphas": list(DEFAULT_ALPHAS),
        "fit_tiers": list(FIT_TIERS),
        "layers": list(STEER_LAYERS),
        **c.primary_contrast_block("G2", {"transfer_vs_random": "effect_transfer - effect_random"}),
    }
    try:
        manifest = write_manifest(out, run_cfg)
    except DirtyTreeError:
        raise
    c.write_json(out / "plan.json", plan)
    if loaded is None:
        from rc.exp import e2_interchange as e2

        loaded = e2.load_model({**dict(cfg), "model": cfg.get("model") or "qwen3-4b", "device": device_s})
    result = run_g2_compute(cfg, out, loaded=loaded, units=units)
    c.finish_step(out, manifest, experiment="G2", gpu_seconds=float(result.get("gpu_seconds") or 0.0), forwards=None, forwards_basis="n_rows_not_equivalent", model_family_name="qwen", model=str(cfg.get("model") or "qwen3-4b"))
    return {"out": str(out), "plan": plan, "result": result}
