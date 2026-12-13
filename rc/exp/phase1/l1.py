"""L1: Olmo fetch-head readout + cross-checkpoint patching (one model in memory).

D5-style readout → fetch_heads.json. Then donor activations cached to disk, donor freed,
recipient loaded, assignment residual + fetch-head outputs patched. 320 pairs.
Must not import torch at module top level; must never import rc.grading.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rc.common.manifest import DirtyTreeError, write_manifest
from rc.exp.phase1 import common as c

STAGES = (
    "olmo3-7b-think-sft",
    "olmo3-7b-think-dpo",
    "olmo3-7b-think-rlvr-step_0825",
    "olmo3-7b-think",
)
PATCH_PAIRS = (
    ("olmo3-7b-think-dpo", "olmo3-7b-think-rlvr-step_0825"),
    ("olmo3-7b-think-dpo", "olmo3-7b-think"),
    ("olmo3-7b-think-sft", "olmo3-7b-think-dpo"),
)
N_PAIRS = 320
TOP_K_HEADS = 6
# Default patch layers: every 2nd layer across depth (explicit; was silently last-5).
DEFAULT_LAYER_STRIDE = 2


def default_patch_layers(n_layers: int, *, stride: int = DEFAULT_LAYER_STRIDE) -> list[int]:
    """Every ``stride``-th layer from 0 .. n_layers-1 (inclusive of 0)."""
    n = max(int(n_layers), 0)
    s = max(int(stride), 1)
    return list(range(0, n, s))


def resolve_patch_layers(cfg: Mapping[str, Any], n_layers: int) -> list[int]:
    """Config ``patch_layers``: list[int] | "every_2" | "all". Default every 2nd."""
    raw = cfg.get("patch_layers")
    if raw is None:
        return default_patch_layers(n_layers)
    if isinstance(raw, str):
        key = raw.strip().lower()
        if key in ("every_2", "every2", "stride_2"):
            return default_patch_layers(n_layers, stride=2)
        if key == "all":
            return list(range(n_layers))
        raise ValueError(f"unknown patch_layers {raw!r}")
    layers = [int(x) for x in raw]
    return [L for L in layers if 0 <= L < n_layers]


def plan_cells(*, n_pairs: int = N_PAIRS, n_layers: int = 32, top_k: int = TOP_K_HEADS) -> list[c.Cell]:
    cells = [
        c.Cell("L1", "d5_readout", stage, n_pairs, {"layers": f"0-{n_layers - 1}", "metric": "attn_to_literal"})
        for stage in STAGES
    ]
    for src, dst in PATCH_PAIRS:
        cells.append(
            c.Cell(
                "L1",
                "patch_assign_resid",
                f"{src}→{dst}",
                n_pairs,
                {
                    "site": "resid",
                    "locus": "assign",
                    "primary": "restoration_direction",
                    "disk_cache": True,
                },
            )
        )
        cells.append(
            c.Cell(
                "L1",
                "patch_fetch_heads",
                f"{src}→{dst}",
                n_pairs,
                {
                    "site": "attn_z",
                    "top_k": top_k,
                },
            )
        )
        cells.append(c.Cell("L1", "patch_assign_resid", f"{dst}→{src}", n_pairs, {"site": "resid"}))
        cells.append(c.Cell("L1", "patch_fetch_heads", f"{dst}→{src}", n_pairs, {"site": "attn_z", "top_k": top_k}))
    return cells


def estimate(*, n_pairs: int = N_PAIRS, n_layers: int = 32, n_patch_layers: int | None = None) -> c.CostEstimate:
    patch_L = int(n_patch_layers if n_patch_layers is not None else len(default_patch_layers(n_layers)))
    n_readout = len(STAGES) * n_pairs
    # per directed patch pair: clean+noop + resid patch per layer + head-z patch
    n_directed = len(PATCH_PAIRS) * 2
    forwards = n_readout * 2 + n_directed * n_pairs * (2 + patch_L + 1)
    return c.cost_from_forwards(
        forwards,
        model_family_name="olmo",
        disk_gb=4 * 15.0,
        notes=[
            f"primary contrast: {c.PRIMARY_CONTRASTS['L1']}",
            f"forwards≈{forwards}",
            f"patch_layers=every 2nd → {patch_L}/{n_layers} layers (config: patch_layers)",
            "never hold two 7B models; disk-cache donor activations",
        ],
    )


def restoration_direction(clean_src: float, patched: float, clean_dst: float) -> str:
    d_src = abs(float(patched) - float(clean_src))
    d_dst = abs(float(patched) - float(clean_dst))
    if d_dst < d_src - 1e-12:
        return "toward_dst"
    if d_src < d_dst - 1e-12:
        return "toward_src"
    return "tie"


def rank_fetch_heads(rows: Sequence[Mapping[str, Any]], *, top_k: int = TOP_K_HEADS) -> list[dict[str, Any]]:
    from collections import defaultdict

    acc: dict[tuple[int, int], list[float]] = defaultdict(list)
    for row in rows:
        key = (int(row["layer"]), int(row["head"]))
        followed = float(row.get("attn_followed") or 0.0)
        ignored = float(row.get("attn_ignored") or 0.0)
        acc[key].append(followed - ignored)
    ranked: list[dict[str, Any]] = []
    for (L, H), v in acc.items():
        if not v:
            continue
        ranked.append({"layer": L, "head": H, "delta": sum(v) / len(v), "label": c.head_label(L, H)})
    ranked.sort(key=lambda r: -abs(float(r["delta"])))
    return ranked[:top_k]


def dry_run(*, n_pairs: int = N_PAIRS, n_layers: int = 32) -> dict[str, Any]:
    cells = plan_cells(n_pairs=n_pairs, n_layers=n_layers)
    patch_L = default_patch_layers(n_layers)
    est = estimate(n_pairs=n_pairs, n_layers=n_layers, n_patch_layers=len(patch_L))
    return {
        "n_cells": len(cells),
        "cells": c.cells_as_dicts(cells),
        "stages": list(STAGES),
        "patch_pairs": [f"{a}↔{b}" for a, b in PATCH_PAIRS],
        "n_pairs": n_pairs,
        "patch_layers": patch_L,
        "patch_layers_default": "every 2nd layer across depth",
        "token_positions": {
            "answer": "final prompt token",
            "literal": "assigned value on assign line",
            "assign": "assignment residual for cross-ckpt patch",
        },
        "primary_contrast": c.PRIMARY_CONTRASTS["L1"],
        "estimate": {
            "hours_a30": est.hours_a30,
            "hours_a100": est.hours_a100,
            "rupees_a30_gst": est.rupees_a30_gst,
            "rupees_a100_gst": est.rupees_a100_gst,
            "disk_gb": est.disk_gb,
            "forwards": est.forwards,
        },
    }


def run_cpu_smoke(out: Path) -> dict[str, Any]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plan = dry_run(n_pairs=8)
    c.write_json(out / "dry_run.json", plan)
    rows = [
        {"layer": layer, "head": head, "attn_followed": 0.4 + 0.05 * head, "attn_ignored": 0.1}
        for layer in range(20, 26)
        for head in range(4)
    ]
    tops = rank_fetch_heads(rows, top_k=6)
    direction = restoration_direction(0.7, 0.4, 0.3)
    c.sanity_gate(0.55, 0.55, label="l1_noop")
    payload = {"top_heads": tops, "restoration_direction": direction, "sanity_ok": True}
    c.write_json(out / "smoke.json", payload)
    c.write_json(out / "fetch_heads.json", {"heads": tops})
    return payload


def _free_model(loaded) -> None:
    import gc

    import torch

    del loaded
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def d5_readout(loaded, units: Sequence[Any], *, layers: Sequence[int] | None = None) -> list[dict[str, Any]]:
    """Attention mass answer→assign literal, split by followed vs ignored when gen labels exist."""
    import torch

    from rc.exp import exec_status_repr as repr_mod
    from rc.run import hooks
    from rc.run.prompts import encode, render

    layers = list(layers) if layers is not None else list(range(max(0, loaded.n_layers - 8), loaded.n_layers))
    rows: list[dict[str, Any]] = []
    for unit in units:
        text = render(loaded.tok, unit.program.text, prompt_id=unit.prompt_id)
        ids = list(encode(loaded.tok, text))
        answer = [len(ids) - 1]
        keys = repr_mod.span_positions(loaded.tok, unit, "assign") or [max(0, len(ids) - 2)]
        store: dict = {}
        device = next(loaded.model.parameters()).device
        with hooks.capture_attn_rows(loaded, layers, store, answer):
            with torch.no_grad():
                loaded.model(input_ids=torch.tensor([ids], device=device), use_cache=False)
        followed = bool(unit.gen_value is not None and int(unit.gen_value) == int(unit.v))
        for layer in layers:
            w = store.get(("attn_rows", layer))
            if w is None:
                continue
            # [B,H,P,T]
            for head in range(int(w.shape[1])):
                mass = float(w[0, head, 0, keys].sum().item())
                rows.append(
                    {
                        "item_id": unit.item_id,
                        "pair_role": unit.pair_role,
                        "layer": layer,
                        "head": head,
                        "attn_followed": mass if followed or unit.pair_role == "live" else 0.0,
                        "attn_ignored": mass if (not followed and unit.pair_role == "dead") else 0.0,
                        "attn_mass": mass,
                    }
                )
    return rows


def cache_donor_activations(
    loaded,
    units: Sequence[Any],
    cache_dir: Path,
    *,
    layers: Sequence[int],
    heads: Sequence[tuple[int, int]],
) -> Path:
    """Write per-item assign resid + head-z to disk. Returns cache_dir."""
    import numpy as np

    from rc.exp import exec_status as mech
    from rc.exp import exec_status_repr as repr_mod
    from rc.run.prompts import encode, render

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    head_layers = sorted({L for L, _ in heads if L < loaded.n_layers})
    for unit in units:
        text = render(loaded.tok, unit.program.text, prompt_id=unit.prompt_id)
        ids = list(encode(loaded.tok, text))
        assign = repr_mod.span_positions(loaded.tok, unit, "assign") or [max(0, len(ids) - 2)]
        answer = [len(ids) - 1]
        resid = {}
        for layer in layers:
            if layer >= loaded.n_layers:
                continue
            captured = mech.capture_sites(loaded, ids, [layer], sites=("resid",))
            vals = captured[("resid", layer)]
            if hasattr(vals, "dim") and vals.dim() == 3:
                vals = vals[0]
            resid[str(layer)] = vals[assign].float().cpu().numpy()
        z = {}
        if head_layers:
            z_raw = c.capture_attn_z(loaded, ids, head_layers)
            for L, tensor in z_raw.items():
                t = tensor[0] if hasattr(tensor, "dim") and tensor.dim() == 3 else tensor
                z[str(L)] = t[answer].float().cpu().numpy()
        np.savez_compressed(
            cache_dir / f"{unit.item_id}.npz",
            assign=np.asarray(assign),
            answer=np.asarray(answer),
            **{f"resid_{k}": v for k, v in resid.items()},
            **{f"z_{k}": v for k, v in z.items()},
        )
    return cache_dir


def patch_from_cache(
    loaded,
    units: Sequence[Any],
    cache_dir: Path,
    *,
    layers: Sequence[int],
    heads: Sequence[tuple[int, int]],
    donor_clean: Mapping[str, float],
) -> list[dict[str, Any]]:
    import numpy as np
    import torch

    from rc.exp import exec_status as mech
    from rc.exp import exec_status_repr as repr_mod
    from rc.run import hooks
    from rc.run.prompts import encode, render

    rows = []
    cache_dir = Path(cache_dir)
    for unit in units:
        path = cache_dir / f"{unit.item_id}.npz"
        if not path.is_file():
            continue
        blob = np.load(path)
        text = render(loaded.tok, unit.program.text, prompt_id=unit.prompt_id)
        ids = list(encode(loaded.tok, text))
        assign = repr_mod.span_positions(loaded.tok, unit, "assign") or [max(0, len(ids) - 2)]
        clean = mech.graded_continuations(loaded, ids, unit.v, unit.baseline)
        clean_m = float(clean["log_odds_v_vs_baseline"])
        with hooks.sham(loaded, "resid", layers[0] if layers else 0, assign):
            noop = mech.graded_continuations(loaded, ids, unit.v, unit.baseline)
        c.sanity_gate(clean_m, float(noop["log_odds_v_vs_baseline"]), label=f"l1_noop_{unit.item_id}")
        for layer in layers:
            key = f"resid_{layer}"
            if key not in blob.files or layer >= loaded.n_layers:
                continue
            values = torch.as_tensor(blob[key])
            n = min(len(assign), int(values.shape[0]))
            if n == 0:
                continue
            with hooks.patch_resid(loaded, layer, assign[:n], values[:n]):
                got = mech.graded_continuations(loaded, ids, unit.v, unit.baseline)
            patched_m = float(got["log_odds_v_vs_baseline"])
            rows.append(
                {
                    "item_id": unit.item_id,
                    "arm": "assign_resid",
                    "layer": layer,
                    "clean": clean_m,
                    "patched": patched_m,
                    "donor_clean": float(donor_clean.get(unit.item_id, float("nan"))),
                    "restoration": restoration_direction(
                        float(donor_clean.get(unit.item_id, clean_m)),
                        patched_m,
                        clean_m,
                    ),
                    "delta": patched_m - clean_m,
                }
            )
        # head-z patch at answer
        answer = [len(ids) - 1]
        dead_z = {}
        for L, _H in heads:
            key = f"z_{L}"
            if key in blob.files and L < loaded.n_layers:
                dead_z[L] = torch.as_tensor(blob[key]).unsqueeze(0)
        if dead_z:
            with c.freeze_heads_z(loaded, heads, dead_z, answer):
                got_h = mech.graded_continuations(loaded, ids, unit.v, unit.baseline)
            rows.append(
                {
                    "item_id": unit.item_id,
                    "arm": "fetch_heads_z",
                    "layer": -1,
                    "clean": clean_m,
                    "patched": float(got_h["log_odds_v_vs_baseline"]),
                    "donor_clean": float(donor_clean.get(unit.item_id, float("nan"))),
                    "restoration": restoration_direction(
                        float(donor_clean.get(unit.item_id, clean_m)),
                        float(got_h["log_odds_v_vs_baseline"]),
                        clean_m,
                    ),
                    "delta": float(got_h["log_odds_v_vs_baseline"]) - clean_m,
                }
            )
    return rows


def run_l1_compute(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    device: str,
    loaded_by_stage: Mapping[str, Any] | None = None,
    units: Sequence[Any] | None = None,
    stages: Sequence[str] | None = None,
    patch_pairs: Sequence[tuple[str, str]] | None = None,
    n_pairs: int = N_PAIRS,
) -> dict[str, Any]:
    import time

    from rc.exp import e2_interchange as e2
    from rc.exp import exec_status as mech
    from rc.exp import exec_status_repr as repr_mod

    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stages = list(stages or STAGES)
    patch_pairs = list(patch_pairs or PATCH_PAIRS)
    if units is None:
        items = Path(str(cfg.get("items") or "store/exec_status_v3"))
        units = repr_mod.units_from_records(mech.load_exec_records(items), set_name="v3")[: max(n_pairs * 2, 8)]
    units = list(units)[: max(n_pairs * 2, 8)]

    def load_stage(name: str):
        if loaded_by_stage and name in loaded_by_stage:
            return loaded_by_stage[name], False
        return e2.load_model({**dict(cfg), "model": name, "device": device}), True

    # --- D5 readout on first available stage (prefer DPO) ---
    readout_stage = "olmo3-7b-think-dpo" if "olmo3-7b-think-dpo" in stages else stages[0]
    loaded, owned = load_stage(readout_stage)
    d5_rows = d5_readout(loaded, units)
    tops = rank_fetch_heads(d5_rows, top_k=int(cfg.get("top_k") or TOP_K_HEADS))
    if not tops:
        # tiny models / empty attn: fall back to first heads
        tops = [
            {"layer": 0, "head": h, "delta": 0.0, "label": c.head_label(0, h)} for h in range(min(4, loaded.n_heads))
        ]
    c.write_json(out / "fetch_heads.json", {"heads": tops, "stage": readout_stage, "n_d5_rows": len(d5_rows)})
    heads = [(int(h["layer"]), int(h["head"])) for h in tops]
    n_model_layers = int(loaded.n_layers)
    patch_layers = resolve_patch_layers(cfg, n_model_layers)
    if owned:
        _free_model(loaded)

    all_rows: list[dict[str, Any]] = [{**r, "arm": "d5"} for r in d5_rows]
    cache_root = out / "donor_cache"
    c.write_json(
        out / "patch_layers.json",
        {
            "layers": patch_layers,
            "n_layers_model": n_model_layers,
            "default": "every 2nd layer across depth",
            "n_patch_layers": len(patch_layers),
        },
    )
    for src, dst in patch_pairs:
        # donor
        donor, owned_d = load_stage(src)
        donor_units = units
        d_layers = [L for L in patch_layers if L < donor.n_layers] or default_patch_layers(donor.n_layers)
        d_heads = c.scale_heads_to_model(heads, n_layers=donor.n_layers, n_heads=donor.n_heads)
        # donor clean metrics
        donor_clean = {}
        from rc.run.prompts import encode, render

        for u in donor_units:
            text = render(donor.tok, u.program.text, prompt_id=u.prompt_id)
            ids = list(encode(donor.tok, text))
            g = mech.graded_continuations(donor, ids, u.v, u.baseline)
            donor_clean[u.item_id] = float(g["log_odds_v_vs_baseline"])
        cache_dir = cache_donor_activations(
            donor, donor_units, cache_root / f"{src}_to_{dst}", layers=d_layers, heads=d_heads
        )
        if owned_d:
            _free_model(donor)
        # recipient
        recip, owned_r = load_stage(dst)
        r_layers = [L for L in d_layers if L < recip.n_layers]
        r_heads = c.scale_heads_to_model(heads, n_layers=recip.n_layers, n_heads=recip.n_heads)
        patch_rows = patch_from_cache(
            recip, donor_units, cache_dir, layers=r_layers, heads=r_heads, donor_clean=donor_clean
        )
        for row in patch_rows:
            row["src"] = src
            row["dst"] = dst
        all_rows.extend(patch_rows)
        if owned_r:
            _free_model(recip)

    if not all_rows:
        raise RuntimeError("L1 produced zero rows")
    path = c.write_rows_parquet(out, all_rows)
    c.write_json(
        out / "summary.json",
        {
            "n_rows": len(all_rows),
            "n_fetch_heads": len(tops),
            "patch_layers": patch_layers,
            "n_patch_layers": len(patch_layers),
            "primary_contrast": c.PRIMARY_CONTRASTS["L1"],
        },
    )
    return {"n_rows": len(all_rows), "gpu_seconds": time.time() - t0, "rows_path": str(path), "fetch_heads": tops}


def run_l1(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    dry_run_only: bool = False,
    resume: bool = False,
    device: str | None = None,
    loaded_by_stage: Mapping[str, Any] | None = None,
    units: Sequence[Any] | None = None,
) -> dict[str, Any]:
    out = Path(out)
    if resume and c.skip_if_done(out):
        return {"skipped": True, "out": str(out)}
    n_pairs = int(cfg.get("n_pairs") or N_PAIRS)
    plan = dry_run(n_pairs=n_pairs)
    if dry_run_only:
        return plan
    out.mkdir(parents=True, exist_ok=True)
    device_s = device or str(cfg.get("device") or "cpu")
    run_cfg = {
        **dict(cfg),
        "stage": "L1",
        "device": device_s,
        "stages": list(STAGES),
        "patch_pairs": list(PATCH_PAIRS),
        "n_pairs": n_pairs,
        "patch_layers": cfg.get("patch_layers") or "every_2",
        "template": cfg.get("prompt_id") or "P1b",
        **c.primary_contrast_block("L1", {"restoration_direction": "toward_dst|toward_src|tie"}),
    }
    try:
        manifest = write_manifest(out, run_cfg)
    except DirtyTreeError:
        raise
    c.write_json(out / "plan.json", plan)
    result = run_l1_compute(
        cfg,
        out,
        device=device_s,
        loaded_by_stage=loaded_by_stage,
        units=units,
        n_pairs=n_pairs,
    )
    c.finish_step(out, manifest, experiment="L1", gpu_seconds=float(result.get("gpu_seconds") or 0.0), forwards=None, forwards_basis="n_rows_not_equivalent", model_family_name="olmo")
    return {"out": str(out), "plan": plan, "result": result}
