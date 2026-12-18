"""G1b: freeze-scope mediation, attn-to-literal logging, 6/7-head ablation with 20 random sets.

Same 320 LIVE/DEAD pairs and fetch heads as G1 on Qwen3-4B.
Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rc.common.manifest import DirtyTreeError, write_manifest
from rc.exp.phase1 import common as c
from rc.exp.phase1 import g1 as g1_mod

FREEZE_SCOPES = ("answer_only", "read_line_only", "all_after_assign")
N_RANDOM_SETS = c.G1B_N_RANDOM_DEFAULT  # PI chooses 10 or 20 via config n_random_sets
EXPECTED_COLS = (
    "pair_id", "arm", "scope", "layer", "clean", "effect_full", "effect_frozen",
    "frozen_share", "attn_literal_live", "attn_literal_dead", "attn_literal_patched",
)


def plan_cells(
    *,
    n_pairs: int = c.G1_DEFAULT_N_PAIRS,
    n_random: int = N_RANDOM_SETS,
) -> list[c.Cell]:
    cells: list[c.Cell] = []
    for scope in FREEZE_SCOPES:
        cells.append(c.Cell("G1b", "freeze_scope", scope, n_pairs, {
            "layers": "16-20", "heads": "fetch6", "primary": "frozen_share_by_scope",
        }))
        cells.append(c.Cell("G1b", "freeze_scope_random", f"{scope}_rand20", n_pairs * n_random, {
            "n_random_sets": n_random, "exclude": "target_heads",
        }))
    cells.append(c.Cell("G1b", "attn_literal", "live_dead_patched", n_pairs, {
        "sites": "answer→assign_literal",
    }))
    cells.append(c.Cell("G1b", "ablate", "six_head", n_pairs * 2, {"n_heads": 6, "n_random": n_random}))
    cells.append(c.Cell("G1b", "ablate", "seven_head", n_pairs * 2, {"n_heads": 7, "n_random": n_random}))
    return cells


def estimate(*, n_pairs: int = c.G1_DEFAULT_N_PAIRS, n_layers: int = 5, n_random: int = N_RANDOM_SETS) -> c.CostEstimate:
    # scopes×(patch+freeze)×layers + random×scopes + attn×3 + ablate 2 arms × (1+random) × 2 roles
    forwards = n_pairs * (
        len(FREEZE_SCOPES) * n_layers * 2 * (1 + n_random)
        + 3
        + 2 * 2 * (1 + n_random)
    )
    return c.cost_from_forwards(
        forwards,
        model_family_name="qwen",
        notes=[
            f"primary contrast: {c.PRIMARY_CONTRASTS['G1b']}",
            f"forwards≈{forwards}",
            f"n_random_sets={n_random} (allowed {c.G1B_N_RANDOM_ALLOWED})",
            f"calibrated from G1 {c.MEASURED_G1_MINUTES_A100:.0f} min / {c.MEASURED_G1_FORWARDS} fwd on A100",
        ],
    )


def dry_run(**kwargs: Any) -> dict[str, Any]:
    n_pairs = int(kwargs.get("n_pairs") or c.G1_DEFAULT_N_PAIRS)
    n_random = c.resolve_g1b_n_random_sets(
        {"n_random_sets": kwargs["n_random_sets"]} if "n_random_sets" in kwargs else None
    )
    cells = plan_cells(n_pairs=n_pairs, n_random=n_random)
    est = estimate(n_pairs=n_pairs, n_random=n_random)
    return {
        "n_cells": len(cells),
        "cells": c.cells_as_dicts(cells),
        "freeze_scopes": list(FREEZE_SCOPES),
        "n_random_sets": n_random,
        "n_random_sets_allowed": list(c.G1B_N_RANDOM_ALLOWED),
        "primary_contrast": c.PRIMARY_CONTRASTS["G1b"],
        "estimate": c.estimate_dict(est),
    }


def _attn_to_literal(loaded, ids: Sequence[int], *, answer: Sequence[int], keys: Sequence[int], layers: Sequence[int]) -> float:
    """Mean attention mass from answer queries onto assign-literal keys across listed layers/heads."""
    import torch

    from rc.run import hooks

    store: dict = {}
    device = next(loaded.model.parameters()).device
    with hooks.capture_attn_rows(loaded, list(layers), store, list(answer)):
        with torch.no_grad():
            loaded.model(input_ids=torch.tensor([list(ids)], device=device), use_cache=False)
    masses = []
    for layer in layers:
        w = store.get(("attn_rows", layer))
        if w is None:
            continue
        # [B,H,P,T]
        key_idx = [k for k in keys if 0 <= k < w.shape[-1]]
        if not key_idx:
            continue
        masses.append(float(w[0, :, 0, key_idx].sum().item()))
    return float(sum(masses) / len(masses)) if masses else float("nan")


def run_g1b_compute(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    loaded,
    n_pairs: int,
    pairs: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    import time
    from contextlib import ExitStack

    from rc.exp import e2_conflict as cf
    from rc.exp import exec_status as mech
    from rc.exp import exec_status_repr as repr_mod
    from rc.run import hooks
    from rc.run.prompts import encode, render

    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if pairs is None:
        items = Path(str(cfg.get("items") or "store/exec_status_v3"))
        pairs = mech.group_pairs(mech.load_exec_records(items))[:n_pairs]
    pairs = list(pairs)[:n_pairs]
    if not pairs:
        raise RuntimeError("G1b: no pairs")

    layers = [L for L in c.G1_PATCH_LAYERS if L < loaded.n_layers] or list(range(min(3, loaded.n_layers)))
    heads6 = c.scale_heads_to_model(list(c.G1_FETCH_HEADS), n_layers=loaded.n_layers, n_heads=loaded.n_heads)
    heads7 = c.scale_heads_to_model(g1_mod.default_heads(include_extra=True), n_layers=loaded.n_layers, n_heads=loaded.n_heads)
    n_rand = int(cfg.get("n_random_sets") or N_RANDOM_SETS)
    rand6 = c.layer_matched_random_heads(heads6, n_model_heads=loaded.n_heads, seed=int(cfg.get("seed") or 0), n_sets=n_rand)
    rand7 = c.layer_matched_random_heads(heads7, n_model_heads=loaded.n_heads, seed=int(cfg.get("seed") or 1), n_sets=n_rand)
    prompt_id = str(cfg.get("prompt_id") or "P1b")
    rows: list[dict[str, Any]] = []

    for pair in pairs:
        live = pair["live"]
        dead = pair["dead"]
        live_unit = repr_mod.units_from_records([live], set_name="v3")[0]
        dead_unit = repr_mod.units_from_records([dead], set_name="v3")[0]
        live_ids = list(encode(loaded.tok, render(loaded.tok, live_unit.program.text, prompt_id=prompt_id)))
        dead_ids = list(encode(loaded.tok, render(loaded.tok, dead_unit.program.text, prompt_id=prompt_id)))
        assign_l = repr_mod.span_positions(loaded.tok, live_unit, "assign") or [max(0, len(live_ids) - 2)]
        assign_d = repr_mod.span_positions(loaded.tok, dead_unit, "assign") or [max(0, len(dead_ids) - 2)]
        read_d = repr_mod.span_positions(loaded.tok, dead_unit, "read") or [len(dead_ids) - 1]
        answer_l = [len(live_ids) - 1]
        answer_d = [len(dead_ids) - 1]
        n = min(len(assign_l), len(assign_d))
        assign_l, assign_d = assign_l[:n], assign_d[:n]
        pair_id = str(getattr(live, "pair_id", None) or live_unit.pair_id or live_unit.item_id)

        dead_clean = mech.graded_continuations(loaded, dead_ids, dead_unit.v, dead_unit.baseline)
        live_clean = mech.graded_continuations(loaded, live_ids, live_unit.v, live_unit.baseline)
        with hooks.sham(loaded, "resid", layers[0], assign_d):
            noop = mech.graded_continuations(loaded, dead_ids, dead_unit.v, dead_unit.baseline)
        c.sanity_gate(float(dead_clean["log_odds_v_vs_baseline"]), float(noop["log_odds_v_vs_baseline"]), label=f"g1b_{pair_id}")

        head_layers = sorted({hl for hl, _ in heads7 if hl < loaded.n_layers})
        dead_z = c.capture_attn_z(loaded, dead_ids, head_layers) if head_layers else {}

        attn_live = _attn_to_literal(loaded, live_ids, answer=answer_l, keys=assign_l, layers=layers)
        attn_dead = _attn_to_literal(loaded, dead_ids, answer=answer_d, keys=assign_d, layers=layers)

        for layer in layers:
            captured = mech.capture_sites(loaded, live_ids, [layer], sites=("resid",))
            values = captured[("resid", layer)]
            if hasattr(values, "dim") and values.dim() == 3:
                values = values[0]
            values = values[assign_l]
            with hooks.patch_resid(loaded, layer, assign_d, values):
                patched = mech.graded_continuations(loaded, dead_ids, dead_unit.v, dead_unit.baseline)
                attn_patched = _attn_to_literal(loaded, dead_ids, answer=answer_d, keys=assign_d, layers=[layer])
            effect_full = float(patched["log_odds_v_vs_baseline"] - dead_clean["log_odds_v_vs_baseline"])

            for scope in FREEZE_SCOPES:
                pos = c.freeze_positions_for_scope(
                    scope=scope, n_tokens=len(dead_ids), answer=answer_d, read=read_d, assign=assign_d,
                )
                with ExitStack() as stack:
                    stack.enter_context(hooks.patch_resid(loaded, layer, assign_d, values))
                    if head_layers:
                        stack.enter_context(c.freeze_heads_z(loaded, heads6, dead_z, pos))
                    frozen = mech.graded_continuations(loaded, dead_ids, dead_unit.v, dead_unit.baseline)
                effect_frozen = float(frozen["log_odds_v_vs_baseline"] - dead_clean["log_odds_v_vs_baseline"])
                rows.append({
                    "pair_id": pair_id, "arm": "freeze_scope", "scope": scope, "layer": layer,
                    "clean": float(dead_clean["log_odds_v_vs_baseline"]),
                    "effect_full": effect_full, "effect_frozen": effect_frozen,
                    "frozen_share": c.frozen_attention_share(effect_full, effect_frozen),
                    "attn_literal_live": attn_live, "attn_literal_dead": attn_dead,
                    "attn_literal_patched": attn_patched,
                    "live_clean": float(live_clean["log_odds_v_vs_baseline"]),
                })
                for ri, rset in enumerate(rand6):
                    with ExitStack() as stack:
                        stack.enter_context(hooks.patch_resid(loaded, layer, assign_d, values))
                        stack.enter_context(c.freeze_heads_z(loaded, rset, dead_z, pos))
                        fr = mech.graded_continuations(loaded, dead_ids, dead_unit.v, dead_unit.baseline)
                    ef = float(fr["log_odds_v_vs_baseline"] - dead_clean["log_odds_v_vs_baseline"])
                    rows.append({
                        "pair_id": pair_id, "arm": f"freeze_rand_{ri}", "scope": scope, "layer": layer,
                        "clean": float(dead_clean["log_odds_v_vs_baseline"]),
                        "effect_full": effect_full, "effect_frozen": ef,
                        "frozen_share": c.frozen_attention_share(effect_full, ef),
                        "attn_literal_live": attn_live, "attn_literal_dead": attn_dead,
                        "attn_literal_patched": attn_patched,
                    })

        # Ablation arms once per pair
        for label, heads, rsets in (("six_head", heads6, rand6), ("seven_head", heads7, rand7)):
            for role, ids, unit, clean, answer, lit in (
                ("live", live_ids, live_unit, live_clean, answer_l, assign_l),
                ("dead", dead_ids, dead_unit, dead_clean, answer_d, assign_d),
            ):
                with cf.heads_knockout(loaded, list(heads), answer, lit):
                    got = mech.graded_continuations(loaded, ids, unit.v, unit.baseline)
                rows.append({
                    "pair_id": pair_id, "arm": f"ablate_{label}", "scope": "answer", "layer": -1, "role": role,
                    "clean": float(clean["log_odds_v_vs_baseline"]),
                    "effect_full": float("nan"), "effect_frozen": float("nan"), "frozen_share": float("nan"),
                    "effect": float(got["log_odds_v_vs_baseline"] - clean["log_odds_v_vs_baseline"]),
                    "attn_literal_live": attn_live, "attn_literal_dead": attn_dead, "attn_literal_patched": float("nan"),
                })
                for ri, rset in enumerate(rsets):
                    with cf.heads_knockout(loaded, list(rset), answer, lit):
                        got_r = mech.graded_continuations(loaded, ids, unit.v, unit.baseline)
                    rows.append({
                        "pair_id": pair_id, "arm": f"ablate_{label}_rand_{ri}", "scope": "answer", "layer": -1, "role": role,
                        "clean": float(clean["log_odds_v_vs_baseline"]),
                        "effect_full": float("nan"), "effect_frozen": float("nan"), "frozen_share": float("nan"),
                        "effect": float(got_r["log_odds_v_vs_baseline"] - clean["log_odds_v_vs_baseline"]),
                        "attn_literal_live": attn_live, "attn_literal_dead": attn_dead, "attn_literal_patched": float("nan"),
                    })

    path = c.write_rows_parquet(out, rows)
    summary = g1_mod.summarise_mediation([r for r in rows if r.get("arm") == "freeze_scope"])
    c.write_json(out / "summary.json", {**summary, "n_rows": len(rows), "scopes": list(FREEZE_SCOPES)})
    return {"n_rows": len(rows), "gpu_seconds": time.time() - t0, "rows_path": str(path)}


def run_g1b(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    dry_run_only: bool = False,
    resume: bool = False,
    device: str | None = None,
    loaded=None,
    pairs: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    out = Path(out)
    if resume and c.skip_if_done(out):
        return {"skipped": True, "out": str(out)}
    n_pairs = int(cfg.get("n_pairs") or c.G1_DEFAULT_N_PAIRS)
    n_random = c.resolve_g1b_n_random_sets(cfg)
    plan = dry_run(n_pairs=n_pairs, n_random_sets=n_random)
    if dry_run_only:
        return plan
    out.mkdir(parents=True, exist_ok=True)
    device_s = device or str(cfg.get("device") or "cpu")
    run_cfg = {
        **dict(cfg), "stage": "G1b", "device": device_s, "n_pairs": n_pairs,
        "scopes": list(FREEZE_SCOPES), "n_random_sets": n_random,
        **c.primary_contrast_block("G1b"),
    }
    try:
        manifest = write_manifest(out, run_cfg)
    except DirtyTreeError:
        raise
    c.write_json(out / "plan.json", plan)
    if loaded is None:
        from rc.exp import e2_interchange as e2

        loaded = e2.load_model({**dict(cfg), "model": cfg.get("model") or "qwen3-4b", "device": device_s})
    cfg_run = {**dict(cfg), "n_random_sets": n_random}
    result = run_g1b_compute(cfg_run, out, loaded=loaded, n_pairs=n_pairs, pairs=pairs)
    c.finish_step(
        out,
        manifest,
        experiment="G1b",
        gpu_seconds=float(result.get("gpu_seconds") or 0.0),
        forwards=None,
        forwards_basis="n_rows_not_equivalent",
        model=str(cfg.get("model") or "qwen3-4b"),
        model_family_name="qwen",
    )
    return {"out": str(out), "plan": plan, "result": result}
