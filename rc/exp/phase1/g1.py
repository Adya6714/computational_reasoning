"""G1: mediation — LIVE→DEAD assignment residual patch, frozen attention, six-head ablation.

(i) Patch LIVE→DEAD at assign residual L16–L20; record fetch-head attention to the literal.
(ii) Same patch with those heads' attention frozen to DEAD values (primary: frozen-attn share).
(iii) Joint six-head ablation on LIVE and DEAD + 5 layer-matched random six-head sets.

Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rc.common.manifest import DirtyTreeError, write_manifest
from rc.exp.phase1 import common as c


def default_heads(*, include_extra: bool = True) -> list[tuple[int, int]]:
    heads = list(c.G1_FETCH_HEADS)
    if include_extra:
        heads.append(c.G1_EXTRA_HEAD)
    return heads


def plan_cells(
    *,
    n_pairs: int = 120,
    layers: Sequence[int] = c.G1_PATCH_LAYERS,
    heads: Sequence[tuple[int, int]] | None = None,
    n_random_sets: int = 5,
) -> list[c.Cell]:
    heads = list(heads or default_heads())
    cells = [
        c.Cell("G1", "i_patch_attn", "live_into_dead", n_pairs, {
            "layers": f"{layers[0]}-{layers[-1]}",
            "heads": ",".join(c.head_label(L, H) for L, H in heads),
            "locus": "assign",
        }),
        c.Cell("G1", "ii_freeze_attn", "live_into_dead_frozen", n_pairs, {
            "primary": "frozen_attention_share",
            "heads": ",".join(c.head_label(L, H) for L, H in heads),
        }),
        c.Cell("G1", "iii_ablate", "six_head", n_pairs * 2, {
            "roles": "live,dead",
            "n_heads": len(heads),
        }),
    ]
    for i in range(n_random_sets):
        cells.append(
            c.Cell("G1", "iii_ablate_random", f"rand_set_{i}", n_pairs * 2, {"n_heads": len(c.G1_FETCH_HEADS)})
        )
    return cells


def estimate(*, n_pairs: int = 120, n_layers: int = 5, n_random_sets: int = 5) -> c.CostEstimate:
    # (i) clean+capture+patch per pair×layer; (ii) freeze path; (iii) ablate + randoms
    forwards = n_pairs * (
        2  # clean live/dead
        + n_layers * 2  # patch + attn readout
        + n_layers  # frozen path
        + 2 * (1 + n_random_sets)  # ablations
    )
    return c.cost_from_forwards(
        forwards,
        notes=[f"primary contrast: {c.PRIMARY_CONTRASTS['G1']}"],
    )


def dry_run(
    *,
    n_pairs: int = 120,
    include_extra_head: bool = True,
    n_model_heads: int = 32,
    seed: int = 0,
) -> dict[str, Any]:
    heads = default_heads(include_extra=include_extra_head)
    random_sets = c.layer_matched_random_heads(c.G1_FETCH_HEADS, n_model_heads=n_model_heads, seed=seed, n_sets=5)
    cells = plan_cells(n_pairs=n_pairs, heads=heads, n_random_sets=5)
    positions_note = {
        "assign": "line_token_indices(program, lines['assign'])",
        "literal": "token span of assigned value v on the assignment line",
        "answer": "final prompt token (pre-answer)",
        "heads": [c.head_label(L, H) for L, H in heads],
    }
    return {
        "n_cells": len(cells),
        "cells": c.cells_as_dicts(cells),
        "n_pairs": n_pairs,
        "token_positions": positions_note,
        "random_sets": [[c.head_label(L, H) for L, H in s] for s in random_sets],
        "primary_contrast": c.PRIMARY_CONTRASTS["G1"],
        "estimate": {
            "hours_a30": estimate(n_pairs=n_pairs).hours_a30,
            "hours_a100": estimate(n_pairs=n_pairs).hours_a100,
            "rupees_a30_gst": estimate(n_pairs=n_pairs).rupees_a30_gst,
            "rupees_a100_gst": estimate(n_pairs=n_pairs).rupees_a100_gst,
        },
    }


def summarise_mediation(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate frozen-attention share and ablation effects from per-item rows."""
    shares = [float(r["frozen_share"]) for r in rows if r.get("frozen_share") is not None]
    full = [float(r["effect_full"]) for r in rows if r.get("effect_full") is not None]
    frozen = [float(r["effect_frozen"]) for r in rows if r.get("effect_frozen") is not None]
    import numpy as np

    return {
        "n": len(rows),
        "mean_frozen_share": float(np.mean(shares)) if shares else float("nan"),
        "mean_effect_full": float(np.mean(full)) if full else float("nan"),
        "mean_effect_frozen": float(np.mean(frozen)) if frozen else float("nan"),
        "primary_contrast": c.PRIMARY_CONTRASTS["G1"],
    }


def run_cpu_smoke(out: Path) -> dict[str, Any]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plan = dry_run(n_pairs=4)
    c.write_json(out / "dry_run.json", plan)
    # Synthetic mediation rows with sanity: noop patch == clean
    rows = []
    for i in range(4):
        clean = 0.2 + 0.01 * i
        noop = clean  # alpha=0 / no-op
        c.sanity_gate(clean, noop, label=f"g1_{i}")
        effect_full = 0.5 + 0.05 * i
        effect_frozen = 0.5 * effect_full
        rows.append({
            "item_id": f"p{i}",
            "clean": clean,
            "noop": noop,
            "effect_full": effect_full,
            "effect_frozen": effect_frozen,
            "frozen_share": c.frozen_attention_share(effect_full, effect_frozen),
        })
    summary = summarise_mediation(rows)
    c.write_json(out / "smoke.json", {"rows": rows, "summary": summary})
    return {"n_rows": len(rows), "summary": summary, "plan_cells": plan["n_cells"]}


def _pair_ids_and_score(loaded, rec, prompt_id: str = "P1b") -> tuple[list[int], dict[str, float], dict[str, Any]]:
    """Encode one exec_status record and return graded v-vs-baseline scores."""
    from rc.exp import exec_status as mech
    from rc.exp import exec_status_repr as repr_mod
    from rc.run.prompts import encode, render

    unit = repr_mod.units_from_records([rec], set_name="v3")[0]
    text = render(loaded.tok, unit.program.text, prompt_id=prompt_id)
    ids = list(encode(loaded.tok, text))
    graded = mech.graded_continuations(loaded, ids, unit.v, unit.baseline)
    return ids, graded, {"unit": unit, "assign": repr_mod.span_positions(loaded.tok, unit, "assign")}


def run_g1_gpu(cfg: Mapping[str, Any], out: Path, *, n_pairs: int, heads: Sequence[tuple[int, int]]) -> dict[str, Any]:
    """LIVE→DEAD assign residual patch, frozen-attn path, joint ablation + random sets."""
    import time
    from contextlib import ExitStack

    import pandas as pd

    from rc.exp import e2_conflict as cf
    from rc.exp import e2_interchange as e2
    from rc.exp import exec_status as mech
    from rc.run import hooks

    t0 = time.time()
    items = Path(str(cfg.get("items") or "store/exec_status_v3"))
    records = mech.load_exec_records(items)
    pairs = mech.group_pairs(records)[:n_pairs]
    c.write_json(out / "selected_pairs.json", {"n": len(pairs), "pair_ids": [str(p["live"].pair_id) for p in pairs]})
    loaded = e2.load_model({**dict(cfg), "model": cfg.get("model") or "qwen3-4b", "device": "cuda"})
    layers = [L for L in c.G1_PATCH_LAYERS if L < loaded.n_layers]
    random_sets = c.layer_matched_random_heads(
        c.G1_FETCH_HEADS, n_model_heads=int(loaded.n_heads), seed=int(cfg.get("seed") or 0), n_sets=5,
    )
    rows: list[dict[str, Any]] = []
    for i, pair in enumerate(pairs):
        live_ids, live_clean, live_meta = _pair_ids_and_score(loaded, pair["live"])
        dead_ids, dead_clean, dead_meta = _pair_ids_and_score(loaded, pair["dead"])
        assign_l = live_meta["assign"] or [live_meta["unit"].program.lines.get("assign", 1)]
        assign_d = dead_meta["assign"] or [dead_meta["unit"].program.lines.get("assign", 1)]
        n = min(len(assign_l), len(assign_d))
        if n == 0:
            continue
        assign_l, assign_d = assign_l[:n], assign_d[:n]
        # Sanity: sham patch (no-op) must match clean within 0.02
        with hooks.sham(loaded, "resid", layers[0], assign_d):
            noop = mech.graded_continuations(loaded, dead_ids, dead_meta["unit"].v, dead_meta["unit"].baseline)
        c.sanity_gate(
            float(dead_clean["log_odds_v_vs_baseline"]),
            float(noop["log_odds_v_vs_baseline"]),
            label=f"g1_noop_{pair['dead'].pair_id}",
        )
        for layer in layers:
            captured = mech.capture_sites(loaded, live_ids, [layer], sites=("resid",))
            values = captured[("resid", layer)]
            if hasattr(values, "dim") and values.dim() == 3:
                values = values[0]
            values = values[assign_l]
            # (i) patch only
            with hooks.patch_resid(loaded, layer, assign_d, values):
                patched = mech.graded_continuations(
                    loaded, dead_ids, dead_meta["unit"].v, dead_meta["unit"].baseline,
                )
            effect_full = float(patched["log_odds_v_vs_baseline"] - dead_clean["log_odds_v_vs_baseline"])
            # (ii) patch + freeze: path-patch attn outputs of fetch heads from DEAD clean
            dead_attn = mech.capture_sites(loaded, dead_ids, sorted({h[0] for h in heads}), sites=("attn",))
            with ExitStack() as stack:
                stack.enter_context(hooks.patch_resid(loaded, layer, assign_d, values))
                for hl, hh in heads:
                    if hl >= loaded.n_layers:
                        continue
                    # Freeze by re-writing the full attn output at answer-adjacent assign tokens from DEAD.
                    attn_vals = dead_attn.get(("attn", hl))
                    if attn_vals is None:
                        continue
                    if hasattr(attn_vals, "dim") and attn_vals.dim() == 3:
                        attn_vals = attn_vals[0]
                    # Approximate freeze: restore DEAD attn output at assign positions (head-mixed).
                    stack.enter_context(hooks.patch_component(loaded, hl, "attn", assign_d, attn_vals[assign_d]))
                frozen = mech.graded_continuations(
                    loaded, dead_ids, dead_meta["unit"].v, dead_meta["unit"].baseline,
                )
            effect_frozen = float(frozen["log_odds_v_vs_baseline"] - dead_clean["log_odds_v_vs_baseline"])
            rows.append({
                "pair_id": str(pair["live"].pair_id),
                "layer": layer,
                "arm": "i_ii",
                "clean": float(dead_clean["log_odds_v_vs_baseline"]),
                "noop": float(noop["log_odds_v_vs_baseline"]),
                "effect_full": effect_full,
                "effect_frozen": effect_frozen,
                "frozen_share": c.frozen_attention_share(effect_full, effect_frozen),
                "live_clean": float(live_clean["log_odds_v_vs_baseline"]),
            })
            # (iii) joint ablation on LIVE and DEAD
            for role, ids, meta, clean in (
                ("live", live_ids, live_meta, live_clean),
                ("dead", dead_ids, dead_meta, dead_clean),
            ):
                answer = [len(ids) - 1]
                lit = assign_l if role == "live" else assign_d
                with cf.heads_knockout(loaded, list(heads), answer, lit):
                    got = mech.graded_continuations(loaded, ids, meta["unit"].v, meta["unit"].baseline)
                rows.append({
                    "pair_id": str(pair["live"].pair_id),
                    "layer": layer,
                    "arm": "iii_six_head",
                    "role": role,
                    "effect": float(got["log_odds_v_vs_baseline"] - clean["log_odds_v_vs_baseline"]),
                })
                for ri, rset in enumerate(random_sets):
                    with cf.heads_knockout(loaded, list(rset), answer, lit):
                        got_r = mech.graded_continuations(loaded, ids, meta["unit"].v, meta["unit"].baseline)
                    rows.append({
                        "pair_id": str(pair["live"].pair_id),
                        "layer": layer,
                        "arm": f"iii_rand_{ri}",
                        "role": role,
                        "effect": float(got_r["log_odds_v_vs_baseline"] - clean["log_odds_v_vs_baseline"]),
                    })
        if (i + 1) % 10 == 0:
            print(f"g1 {i + 1}/{len(pairs)}")
    frame = pd.DataFrame(rows)
    frame.to_parquet(out / "rows.parquet")
    mediation = summarise_mediation([r for r in rows if r.get("arm") == "i_ii"])
    c.write_json(out / "summary.json", mediation)
    return {"n_rows": len(rows), "summary": mediation, "gpu_seconds": time.time() - t0}


def run_g1(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    dry_run_only: bool = False,
    resume: bool = False,
    device: str | None = None,
) -> dict[str, Any]:
    out = Path(out)
    if resume and c.skip_if_done(out):
        return {"skipped": True, "out": str(out)}
    n_pairs = int(cfg.get("n_pairs") or 120)
    plan = dry_run(n_pairs=n_pairs, include_extra_head=bool(cfg.get("include_extra_head", True)))
    if dry_run_only:
        return plan
    out.mkdir(parents=True, exist_ok=True)
    run_cfg = {
        **dict(cfg),
        "stage": "G1",
        "device": device or cfg.get("device") or "cpu",
        "model": {
            "hf_id": "Qwen/Qwen3-4B",
            "revision": cfg.get("revision"),
            "template": cfg.get("prompt_id") or "P1b",
        },
        "heads": [c.head_label(L, H) for L, H in default_heads()],
        "layers": list(c.G1_PATCH_LAYERS),
        **c.primary_contrast_block("G1", {"frozen_attention_share": "effect_frozen / effect_full"}),
    }
    try:
        manifest = write_manifest(out, run_cfg)
    except DirtyTreeError:
        raise
    c.write_json(out / "plan.json", plan)
    smoke = run_cpu_smoke(out / "cpu_smoke")
    gpu_seconds = 0.0
    gpu_result: dict[str, Any] | None = None
    if str(run_cfg.get("device")).lower() in ("cuda", "gpu"):
        gpu_result = run_g1_gpu(
            {**dict(cfg), "model": cfg.get("model") or "qwen3-4b"},
            out,
            n_pairs=n_pairs,
            heads=default_heads(include_extra=bool(cfg.get("include_extra_head", True))),
        )
        gpu_seconds = float(gpu_result.get("gpu_seconds") or 0.0)
    c.finish_step(out, manifest, gpu_seconds=gpu_seconds)
    return {"out": str(out), "smoke": smoke, "plan": plan, "gpu": gpu_result}
