"""G1: LIVE→DEAD assignment residual patch, per-head z freeze, six-head ablation.

(i) Patch LIVE→DEAD at assign residual L16–L20; record effects.
(ii) Same patch with fetch heads' pre-o_proj z at the answer position frozen to DEAD.
(iii) Joint six-head ablation on LIVE and DEAD + 5 layer-matched random sets (once per pair).

Primary contrast: frozen_attention_share — high means the effect does NOT go through those heads.
Must not import torch at module top level; must never import rc.grading.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rc.common.manifest import DirtyTreeError, write_manifest
from rc.exp.phase1 import common as c

EXPECTED_COLS = (
    "pair_id",
    "arm",
    "clean",
    "noop",
    "effect_full",
    "effect_frozen",
    "frozen_share",
    "layer",
)


def default_heads(*, include_extra: bool = True) -> list[tuple[int, int]]:
    heads = list(c.G1_FETCH_HEADS)
    if include_extra:
        heads.append(c.G1_EXTRA_HEAD)
    return heads


def plan_cells(
    *,
    n_pairs: int = c.G1_DEFAULT_N_PAIRS,
    layers: Sequence[int] = c.G1_PATCH_LAYERS,
    heads: Sequence[tuple[int, int]] | None = None,
    n_random_sets: int = 5,
) -> list[c.Cell]:
    heads = list(heads or default_heads())
    cells = [
        c.Cell(
            "G1",
            "i_patch_attn",
            "live_into_dead",
            n_pairs,
            {
                "layers": f"{layers[0]}-{layers[-1]}",
                "heads": ",".join(c.head_label(L, H) for L, H in heads),
                "locus": "assign",
            },
        ),
        c.Cell(
            "G1",
            "ii_freeze_attn",
            "live_into_dead_frozen",
            n_pairs,
            {
                "primary": "frozen_attention_share",
                "freeze": "per-head z at answer position",
                "heads": ",".join(c.head_label(L, H) for L, H in heads),
            },
        ),
        c.Cell(
            "G1",
            "iii_ablate",
            "six_head",
            n_pairs * 2,
            {
                "roles": "live,dead",
                "n_heads": len(heads),
                "once_per_pair": True,
            },
        ),
    ]
    for i in range(n_random_sets):
        cells.append(
            c.Cell("G1", "iii_ablate_random", f"rand_set_{i}", n_pairs * 2, {"n_heads": len(c.G1_FETCH_HEADS)})
        )
    return cells


def estimate(*, n_pairs: int = c.G1_DEFAULT_N_PAIRS, n_layers: int = 5, n_random_sets: int = 5) -> c.CostEstimate:
    # per pair: clean×2 + noop + (capture+patch+freeze)×layers + ablate×2×(1+random)
    forwards = n_pairs * (3 + n_layers * 3 + 2 * (1 + n_random_sets))
    return c.cost_from_forwards(
        forwards,
        model_family_name="qwen",
        notes=[
            f"primary contrast: {c.PRIMARY_CONTRASTS['G1']}",
            f"n_pairs={n_pairs} (all T0–T3)",
            f"forwards≈{forwards}",
        ],
    )


def dry_run(
    *, n_pairs: int = c.G1_DEFAULT_N_PAIRS, include_extra_head: bool = True, n_model_heads: int = 32, seed: int = 0
) -> dict[str, Any]:
    heads = default_heads(include_extra=include_extra_head)
    random_sets = c.layer_matched_random_heads(c.G1_FETCH_HEADS, n_model_heads=n_model_heads, seed=seed, n_sets=5)
    cells = plan_cells(n_pairs=n_pairs, heads=heads)
    est = estimate(n_pairs=n_pairs)
    return {
        "n_cells": len(cells),
        "cells": c.cells_as_dicts(cells),
        "n_pairs": n_pairs,
        "token_positions": {
            "assign": "assignment-line residual (patch)",
            "answer": "final prompt token (freeze z / ablation queries)",
            "literal": "assigned value span (ablation keys)",
            "heads": [c.head_label(L, H) for L, H in heads],
        },
        "random_sets": [[c.head_label(L, H) for L, H in s] for s in random_sets],
        "primary_contrast": c.PRIMARY_CONTRASTS["G1"],
        "frozen_share_note": "high share ⇒ effect does NOT go through fetch heads",
        "estimate": {
            "hours_a30": est.hours_a30,
            "hours_a100": est.hours_a100,
            "rupees_a30_gst": est.rupees_a30_gst,
            "rupees_a100_gst": est.rupees_a100_gst,
            "forwards": est.forwards,
        },
    }


def _bootstrap_ci(
    values: Sequence[float], *, seed: int = 0, n_boot: int = 2000, alpha: float = 0.05
) -> dict[str, float]:
    import numpy as np

    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        sample = rng.choice(arr, size=arr.size, replace=True)
        means.append(float(np.mean(sample)))
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(np.mean(arr)), "lo": float(lo), "hi": float(hi), "n": int(arr.size)}


def _paired_bootstrap_ci(
    a: Sequence[float], b: Sequence[float], *, seed: int = 0, n_boot: int = 2000, alpha: float = 0.05
) -> dict[str, float]:
    """CI for mean(a - b) with paired resampling."""
    import numpy as np

    aa = np.asarray(list(a), dtype=np.float64)
    bb = np.asarray(list(b), dtype=np.float64)
    if aa.size == 0 or aa.size != bb.size:
        return {"mean_diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    diff = aa - bb
    ci = _bootstrap_ci(diff.tolist(), seed=seed, n_boot=n_boot, alpha=alpha)
    return {"mean_diff": ci["mean"], "lo": ci["lo"], "hi": ci["hi"], "n": ci["n"]}


def summarise_mediation(rows: Sequence[Mapping[str, Any]], *, seed: int = 0) -> dict[str, Any]:
    """Per-layer median share, ratio-of-means, bootstrap CIs; (iii) paired six-head vs random."""
    import numpy as np

    ii = [r for r in rows if r.get("arm") == "i_ii" or (r.get("effect_full") is not None and r.get("arm") is None)]
    # Prefer explicit arm; fall back for smoke rows without arm
    if not any(r.get("arm") == "i_ii" for r in rows):
        ii = [r for r in rows if r.get("effect_full") is not None and r.get("effect_frozen") is not None]

    by_layer: dict[int, list[Mapping[str, Any]]] = {}
    for r in ii:
        raw_layer = r.get("layer")
        layer = int(raw_layer) if raw_layer is not None else -1
        by_layer.setdefault(layer, []).append(r)

    per_layer = {}
    for layer, group in sorted(by_layer.items()):
        shares = [float(r["frozen_share"]) for r in group if r.get("frozen_share") is not None]
        full = [float(r["effect_full"]) for r in group if r.get("effect_full") is not None]
        frozen = [float(r["effect_frozen"]) for r in group if r.get("effect_frozen") is not None]
        mean_full = float(np.mean(full)) if full else float("nan")
        mean_frozen = float(np.mean(frozen)) if frozen else float("nan")
        ratio_of_means = (mean_frozen / mean_full) if abs(mean_full) > 1e-12 else float("nan")
        per_layer[str(layer)] = {
            "n": len(group),
            "median_frozen_share": float(np.median(shares)) if shares else float("nan"),
            "ratio_of_means": float(ratio_of_means),
            "mean_effect_full": mean_full,
            "mean_effect_frozen": mean_frozen,
            "frozen_share_ci95": _bootstrap_ci(shares, seed=seed + layer + 1),
            "ratio_of_means_note": "mean(effect_frozen) / mean(effect_full); not mean of ratios",
        }

    # (iii) paired CIs: six-head vs each random set, LIVE and DEAD
    iii_six = [r for r in rows if r.get("arm") == "iii_six_head"]
    iii_paired = {}
    for role in ("live", "dead"):
        six_by_pair = {str(r["pair_id"]): float(r["effect"]) for r in iii_six if r.get("role") == role}
        role_block = {}
        for ri in range(5):
            arm = f"iii_rand_{ri}"
            rand_rows = [r for r in rows if r.get("arm") == arm and r.get("role") == role]
            pairs = sorted(set(six_by_pair) & {str(r["pair_id"]) for r in rand_rows})
            if not pairs:
                continue
            a = [six_by_pair[p] for p in pairs]
            b_map = {str(r["pair_id"]): float(r["effect"]) for r in rand_rows}
            b = [b_map[p] for p in pairs]
            role_block[arm] = _paired_bootstrap_ci(a, b, seed=seed + 100 + ri + (0 if role == "live" else 50))
        iii_paired[role] = role_block

    all_shares = [float(r["frozen_share"]) for r in ii if r.get("frozen_share") is not None]
    return {
        "n_ii_rows": len(ii),
        "per_layer": per_layer,
        "overall_median_frozen_share": float(np.median(all_shares)) if all_shares else float("nan"),
        "iii_paired_ci95": iii_paired,
        "primary_contrast": c.PRIMARY_CONTRASTS["G1"],
        "interpretation": "high frozen_share ⇒ effect does not go through fetch heads",
        "note": "Do not use mean-of-per-item ratios; prefer median share and ratio-of-means per layer.",
    }


def run_cpu_smoke(out: Path) -> dict[str, Any]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plan = dry_run(n_pairs=4)
    c.write_json(out / "dry_run.json", plan)
    rows = []
    for i in range(4):
        clean = 0.2 + 0.01 * i
        c.sanity_gate(clean, clean, label=f"g1_{i}")
        effect_full = 0.5 + 0.05 * i
        effect_frozen = 0.5 * effect_full
        rows.append(
            {
                "item_id": f"p{i}",
                "clean": clean,
                "noop": clean,
                "effect_full": effect_full,
                "effect_frozen": effect_frozen,
                "frozen_share": c.frozen_attention_share(effect_full, effect_frozen),
            }
        )
    summary = summarise_mediation(rows)
    c.write_json(out / "smoke.json", {"rows": rows, "summary": summary})
    return {"n_rows": len(rows), "summary": summary, "plan_cells": plan["n_cells"]}


def _pair_meta(loaded, rec, prompt_id: str = "P1b"):
    from rc.exp import exec_status as mech
    from rc.exp import exec_status_repr as repr_mod
    from rc.run.prompts import encode, render

    unit = repr_mod.units_from_records([rec], set_name="v3")[0]
    text = render(loaded.tok, unit.program.text, prompt_id=prompt_id)
    ids = list(encode(loaded.tok, text))
    graded = mech.graded_continuations(loaded, ids, unit.v, unit.baseline)
    assign = repr_mod.span_positions(loaded.tok, unit, "assign")
    if not assign:
        assign = [max(0, len(ids) - 2)]
    answer = [len(ids) - 1]
    return ids, graded, unit, assign, answer


def run_g1_compute(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    loaded,
    n_pairs: int,
    heads: Sequence[tuple[int, int]],
    pairs: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Real mediation loop. Works on CPU or CUDA with any Loaded of the right family."""
    import time
    from contextlib import ExitStack

    from rc.exp import e2_conflict as cf
    from rc.exp import exec_status as mech
    from rc.run import hooks

    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if pairs is None:
        items = Path(str(cfg.get("items") or "store/exec_status_v3"))
        records = mech.load_exec_records(items)
        pairs = mech.group_pairs(records)[:n_pairs]
    pairs = list(pairs)[:n_pairs]
    if not pairs:
        raise RuntimeError("G1: no LIVE/DEAD pairs")
    c.write_json(
        out / "selected_pairs.json",
        {
            "n": len(pairs),
            "pair_ids": [
                str(p["live"].pair_id if hasattr(p["live"], "pair_id") else p["live"].get("pair_id")) for p in pairs
            ],
        },
    )
    layers = [L for L in c.G1_PATCH_LAYERS if L < loaded.n_layers]
    if not layers:
        layers = list(range(min(3, loaded.n_layers)))
    heads = c.scale_heads_to_model(heads, n_layers=loaded.n_layers, n_heads=loaded.n_heads)
    random_sets = c.layer_matched_random_heads(
        [(L, H) for L, H in heads[:6]] or [(0, 0)],
        n_model_heads=int(loaded.n_heads),
        seed=int(cfg.get("seed") or 0),
        n_sets=5,
    )
    rows: list[dict[str, Any]] = []
    prompt_id = str(cfg.get("prompt_id") or "P1b")

    for i, pair in enumerate(pairs):
        live_ids, live_clean, live_unit, assign_l, answer_l = _pair_meta(loaded, pair["live"], prompt_id)
        dead_ids, dead_clean, dead_unit, assign_d, answer_d = _pair_meta(loaded, pair["dead"], prompt_id)
        n = min(len(assign_l), len(assign_d))
        if n == 0:
            continue
        assign_l, assign_d = assign_l[:n], assign_d[:n]
        pair_id = str(getattr(pair["live"], "pair_id", None) or pair.get("pair_id") or live_unit.item_id)

        # Sanity: sham / no-op resid patch
        with hooks.sham(loaded, "resid", layers[0], assign_d):
            noop = mech.graded_continuations(loaded, dead_ids, dead_unit.v, dead_unit.baseline)
        c.sanity_gate(
            float(dead_clean["log_odds_v_vs_baseline"]),
            float(noop["log_odds_v_vs_baseline"]),
            label=f"g1_noop_{pair_id}",
        )

        # Capture DEAD pre-o_proj z once for freeze (ii)
        head_layers = sorted({hl for hl, _hh in heads if hl < loaded.n_layers})
        dead_z = c.capture_attn_z(loaded, dead_ids, head_layers) if head_layers else {}

        for layer in layers:
            captured = mech.capture_sites(loaded, live_ids, [layer], sites=("resid",))
            values = captured[("resid", layer)]
            if hasattr(values, "dim") and values.dim() == 3:
                values = values[0]
            values = values[assign_l]
            with hooks.patch_resid(loaded, layer, assign_d, values):
                patched = mech.graded_continuations(loaded, dead_ids, dead_unit.v, dead_unit.baseline)
            effect_full = float(patched["log_odds_v_vs_baseline"] - dead_clean["log_odds_v_vs_baseline"])

            # (ii) patch + freeze fetch-head z at answer position to DEAD
            with ExitStack() as stack:
                stack.enter_context(hooks.patch_resid(loaded, layer, assign_d, values))
                if head_layers:
                    stack.enter_context(c.freeze_heads_z(loaded, heads, dead_z, answer_d))
                frozen = mech.graded_continuations(loaded, dead_ids, dead_unit.v, dead_unit.baseline)
            effect_frozen = float(frozen["log_odds_v_vs_baseline"] - dead_clean["log_odds_v_vs_baseline"])
            rows.append(
                {
                    "pair_id": pair_id,
                    "layer": int(layer),
                    "arm": "i_ii",
                    "clean": float(dead_clean["log_odds_v_vs_baseline"]),
                    "noop": float(noop["log_odds_v_vs_baseline"]),
                    "effect_full": effect_full,
                    "effect_frozen": effect_frozen,
                    "frozen_share": c.frozen_attention_share(effect_full, effect_frozen),
                    "live_clean": float(live_clean["log_odds_v_vs_baseline"]),
                }
            )

        # (iii) once per pair — joint ablation + random sets
        for role, ids, unit, clean, answer, lit in (
            ("live", live_ids, live_unit, live_clean, answer_l, assign_l),
            ("dead", dead_ids, dead_unit, dead_clean, answer_d, assign_d),
        ):
            with cf.heads_knockout(loaded, list(heads), answer, lit):
                got = mech.graded_continuations(loaded, ids, unit.v, unit.baseline)
            rows.append(
                {
                    "pair_id": pair_id,
                    "layer": -1,
                    "arm": "iii_six_head",
                    "role": role,
                    "effect": float(got["log_odds_v_vs_baseline"] - clean["log_odds_v_vs_baseline"]),
                    "clean": float(clean["log_odds_v_vs_baseline"]),
                    "noop": float(clean["log_odds_v_vs_baseline"]),
                    "effect_full": float("nan"),
                    "effect_frozen": float("nan"),
                    "frozen_share": float("nan"),
                }
            )
            for ri, rset in enumerate(random_sets):
                with cf.heads_knockout(loaded, list(rset), answer, lit):
                    got_r = mech.graded_continuations(loaded, ids, unit.v, unit.baseline)
                rows.append(
                    {
                        "pair_id": pair_id,
                        "layer": -1,
                        "arm": f"iii_rand_{ri}",
                        "role": role,
                        "effect": float(got_r["log_odds_v_vs_baseline"] - clean["log_odds_v_vs_baseline"]),
                        "clean": float(clean["log_odds_v_vs_baseline"]),
                        "noop": float(clean["log_odds_v_vs_baseline"]),
                        "effect_full": float("nan"),
                        "effect_frozen": float("nan"),
                        "frozen_share": float("nan"),
                    }
                )
        if (i + 1) % 10 == 0:
            print(f"g1 {i + 1}/{len(pairs)}")

    path = c.write_rows_parquet(out, rows)
    mediation = summarise_mediation([r for r in rows if r.get("arm") == "i_ii"])
    c.write_json(out / "summary.json", mediation)
    return {"n_rows": len(rows), "summary": mediation, "gpu_seconds": time.time() - t0, "rows_path": str(path)}


def run_g1(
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
    plan = dry_run(n_pairs=n_pairs, include_extra_head=bool(cfg.get("include_extra_head", True)))
    if dry_run_only:
        return plan
    out.mkdir(parents=True, exist_ok=True)
    device_s = device or str(cfg.get("device") or "cpu")
    run_cfg = {
        **dict(cfg),
        "stage": "G1",
        "device": device_s,
        "model": {"hf_id": "Qwen/Qwen3-4B", "revision": cfg.get("revision"), "template": cfg.get("prompt_id") or "P1b"},
        "heads": [c.head_label(L, H) for L, H in default_heads()],
        "layers": list(c.G1_PATCH_LAYERS),
        "n_pairs": n_pairs,
        **c.primary_contrast_block(
            "G1",
            {
                "frozen_attention_share": "effect_frozen/effect_full; high ⇒ not via fetch heads",
            },
        ),
    }
    try:
        manifest = write_manifest(out, run_cfg)
    except DirtyTreeError:
        raise
    c.write_json(out / "plan.json", plan)
    if loaded is None:
        from rc.exp import e2_interchange as e2

        loaded = e2.load_model({**dict(cfg), "model": cfg.get("model") or "qwen3-4b", "device": device_s})
    heads = default_heads(include_extra=bool(cfg.get("include_extra_head", True)))
    result = run_g1_compute(cfg, out, loaded=loaded, n_pairs=n_pairs, heads=heads, pairs=pairs)
    c.finish_step(out, manifest, experiment="G1", gpu_seconds=float(result.get("gpu_seconds") or 0.0), forwards=None, forwards_basis="n_rows_not_equivalent", model_family_name="qwen", model=str(cfg.get("model") or "qwen3-4b"))
    return {"out": str(out), "plan": plan, "result": result}
