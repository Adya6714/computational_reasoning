"""L1: Olmo fetch-head readout + cross-checkpoint patching (one model in memory).

D5-style readout → fetch_heads.json. Then donor activations cached to disk, donor freed,
recipient loaded, assignment residual + fetch-head outputs patched. 320 pairs.

SFT→DPO may use a controlled common DPO ``chat_template`` (``sft_dpo_common_template``)
so donor/recipient share one rendered prompt while checkpoint weights stay native.
That is a common-prompt comparison — keep native-template analyses separate; do not
silently rewrite preregistration text.
Must not import torch at module top level; must never import rc.grading.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rc.common.manifest import DirtyTreeError, write_manifest
from rc.exp.phase1 import common as c
from rc.exp.phase1 import l1_pipeline as pipe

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
    n_readout = n_pairs  # one D5 forward per DEAD item (LIVE excluded by default)
    n_pairs_patch = n_pairs
    n_transitions = len(PATCH_PAIRS)
    # per transition: donor_clean + cache resid + cache z + 2× patch_from_cache (resid, heads)
    # each patch_from_cache: clean + sham + interventions
    per_item_patch = 1 + 2 + (2 + patch_L) + (2 + 1)
    forwards = n_readout + n_transitions * n_pairs_patch * per_item_patch
    return c.cost_from_forwards(
        forwards,
        model_family_name="olmo",
        disk_gb=4 * 15.0,
        notes=[
            f"primary contrast: {c.PRIMARY_CONTRASTS['L1']}",
            f"forwards≈{forwards}",
            f"patch_layers=every 2nd → {patch_L}/{n_layers} layers (config: patch_layers)",
            "never hold two 7B models; disk-cache donor activations",
            "resume: reusable DPO→RLVR/DPO→final donor caches skip donor recompute; "
            "SFT→DPO still needs SFT donor cache under common_template",
            "per-transition parquet resume avoids redoing completed transitions",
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
    """Rank via conditional means (delegates to discovery module)."""
    from rc.exp.phase1 import l1_d5_discovery as d5disc

    masses = d5_item_masses_from_readout_rows(rows)
    tops, _audit = d5disc.rank_fetch_heads_conditional(masses, top_k=top_k, bootstrap_n=0)
    return tops


def d5_item_masses_from_readout_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Normalize d5_readout rows to per-(item,layer,head) masses with explicit followed bit."""
    out: list[dict[str, Any]] = []
    for row in rows:
        if "followed" in row and "attn_mass" in row:
            out.append(
                {
                    "item_id": str(row["item_id"]),
                    "layer": int(row["layer"]),
                    "head": int(row["head"]),
                    "attn_mass": float(row["attn_mass"]),
                    "followed": bool(row["followed"]),
                }
            )
            continue
        # Legacy smoke rows: exactly one of attn_followed / attn_ignored is the mass
        mass_f = float(row.get("attn_followed") or 0.0)
        mass_i = float(row.get("attn_ignored") or 0.0)
        if mass_f > 0 and mass_i == 0:
            out.append(
                {
                    "item_id": str(row.get("item_id") or "legacy"),
                    "layer": int(row["layer"]),
                    "head": int(row["head"]),
                    "attn_mass": mass_f,
                    "followed": True,
                }
            )
        elif mass_i > 0 and mass_f == 0:
            out.append(
                {
                    "item_id": str(row.get("item_id") or "legacy"),
                    "layer": int(row["layer"]),
                    "head": int(row["head"]),
                    "attn_mass": mass_i,
                    "followed": False,
                }
            )
    return out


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
    rows = []
    for layer in range(20, 26):
        for head in range(4):
            mass = 0.4 + 0.05 * head
            rows.append(
                {"item_id": "f", "layer": layer, "head": head, "attn_mass": mass, "followed": True}
            )
            rows.append(
                {"item_id": "i", "layer": layer, "head": head, "attn_mass": 0.1, "followed": False}
            )
    tops = rank_fetch_heads(rows, top_k=6)
    direction = restoration_direction(0.7, 0.4, 0.3)
    c.sanity_gate(0.55, 0.55, label="l1_noop")
    payload = {"top_heads": tops, "restoration_direction": direction, "sanity_ok": True}
    c.write_json(out / "smoke.json", payload)
    c.write_json(out / "fetch_heads.json", {"heads": tops})
    return payload


def _free_model(loaded=None, holder: dict | None = None, *keys: str) -> None:
    """Release model references. Prefer ``holder`` + keys so caller maps drop refs too.

    Deleting a function-local name alone does not free models still held by
    ``loaded_by_stage`` / ``stage_models`` / closures.
    """
    if holder is not None:
        pipe.release_model_slot(holder, *keys)
        return
    import gc

    del loaded
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def d5_readout(
    loaded,
    units: Sequence[Any],
    *,
    layers: Sequence[int] | None = None,
    dpo_follow_by_pair: Mapping[str, int] | None = None,
    context: str = "d5_readout",
    ranking_population: str = "dead",
) -> list[dict[str, Any]]:
    """Attention mass answer→assign literal with explicit DPO-era follow labels.

    ``ranking_population='dead'`` (production default): LIVE units are skipped so they
    cannot enter the behavioural contrast as followed=True. LIVE remains available for
    intervention/preservation evaluation on a separate path.

    ``ranking_population='all'`` is the legacy behaviour (LIVE counted as followed).
    DEAD units require historical ``dpo_follow_by_pair`` or observed ``gen_value``.
    Missing labels must not be treated as ignored (fail closed).
    """
    import torch

    from rc.exp import exec_status_repr as repr_mod
    from rc.exp.phase1 import l1_d5_discovery as d5disc
    from rc.run import hooks
    from rc.run.prompts import encode, render

    layers = list(layers) if layers is not None else list(range(max(0, loaded.n_layers - 8), loaded.n_layers))
    rows: list[dict[str, Any]] = []
    missing_gen: list[str] = []
    pop = str(ranking_population or "dead").lower()
    if pop not in {"dead", "all"}:
        raise pipe.L1PipelineError(f"unknown d5 ranking_population={ranking_population!r}")
    for unit in units:
        if str(unit.pair_role) == "live":
            if pop == "dead":
                continue
            followed = True
        elif dpo_follow_by_pair is not None:
            followed = d5disc.follow_label_for_unit(unit, dpo_follow_by_pair, context=context)
        elif unit.gen_value is not None:
            followed = bool(int(unit.gen_value) == int(unit.v))
        else:
            missing_gen.append(str(unit.item_id))
            continue
        text = render(loaded.tok, unit.program.text, prompt_id=unit.prompt_id)
        ids = list(encode(loaded.tok, text))
        answer = [len(ids) - 1]
        assign_keys = repr_mod.span_positions(loaded.tok, unit, "assign") or [max(0, len(ids) - 2)]
        store: dict = {}
        device = next(loaded.model.parameters()).device
        with hooks.capture_attn_rows(loaded, layers, store, answer):
            with torch.no_grad():
                loaded.model(input_ids=torch.tensor([ids], device=device), use_cache=False)
        for layer in layers:
            w = store.get(("attn_rows", layer))
            if w is None:
                continue
            for head in range(int(w.shape[1])):
                mass = float(w[0, head, 0, assign_keys].sum().item())
                rows.append(
                    {
                        "item_id": unit.item_id,
                        "pair_id": unit.pair_id,
                        "pair_role": unit.pair_role,
                        "layer": layer,
                        "head": head,
                        "attn_mass": mass,
                        "followed": followed,
                        "attn_followed": mass if followed else 0.0,
                        "attn_ignored": mass if not followed else 0.0,
                    }
                )
    if missing_gen:
        raise pipe.L1PipelineError(
            f"{context}: {len(missing_gen)} DEAD units lack gen_value and no dpo_follow_by_pair "
            f"— refusing silent ignored classification. e.g. {missing_gen[0]}"
        )
    return rows


def cache_donor_activations(
    loaded,
    units: Sequence[Any],
    cache_dir: Path,
    *,
    layers: Sequence[int],
    heads: Sequence[tuple[int, int]],
    stage: str = "",
    recip_tok=None,
    chat_template: str | None = None,
    alignment_mode: str = "native",
    template_audit: Mapping[str, Any] | None = None,
) -> Path:
    """Write per-item assign resid + head-z to disk. Returns cache_dir."""
    import numpy as np

    from rc.exp import exec_status as mech
    from rc.exp import exec_status_repr as repr_mod
    from rc.exp.phase1 import tokenizer_align as talign
    from rc.run.prompts import encode, render

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if recip_tok is not None:
        audit = talign.assert_tokenizers_content_compatible(
            loaded.tok,
            recip_tok,
            error_cls=pipe.L1PipelineError,
            mode=alignment_mode,
            common_template=chat_template,
        )
        template_audit = {**(template_audit or {}), **audit}
        for unit in units:
            if talign.item_alignment_fingerprint(
                loaded.tok, unit, chat_template=chat_template
            ) != talign.item_alignment_fingerprint(recip_tok, unit, chat_template=chat_template):
                raise pipe.L1PipelineError(
                    f"donor/recipient alignment mismatch before cache write for {unit.item_id}"
                )
    head_layers = sorted({L for L, _ in heads if L < loaded.n_layers})
    resid_layers = [int(L) for L in layers if int(L) < loaded.n_layers]
    with talign.temporary_chat_template(loaded.tok, chat_template):
        for unit in units:
            text = render(
                loaded.tok, unit.program.text, prompt_id=unit.prompt_id, chat_template=chat_template
            )
            ids = list(encode(loaded.tok, text))
            assign = list(repr_mod.span_positions(loaded.tok, unit, "assign"))
            if not assign:
                raise pipe.L1PipelineError(
                    f"empty assign span for donor cache item={unit.item_id}; refusing position fallback"
                )
            answer = [len(ids) - 1]
            resid = {}
            if resid_layers:
                captured = mech.capture_sites(loaded, ids, resid_layers, sites=("resid",))
                for layer in resid_layers:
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
                z_layout=np.asarray(["compact_answer"]),
                **{f"resid_{k}": v for k, v in resid.items()},
                **{f"z_{k}": v for k, v in z.items()},
            )
    pipe.write_donor_cache_manifest(
        cache_dir,
        units=units,
        layers=layers,
        head_layers=head_layers,
        heads=heads,
        d_model=int(loaded.d_model),
        tok=loaded.tok,
        stage=stage or str(getattr(loaded.cfg, "name", "")),
        chat_template=chat_template,
        alignment_mode=alignment_mode,
        template_audit=template_audit,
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
    arm: pipe.ArmName,
    chat_template: str | None = None,
    alignment_mode: str = "native",
) -> list[dict[str, Any]]:
    import numpy as np
    import torch

    from rc.exp import exec_status as mech
    from rc.exp import exec_status_repr as repr_mod
    from rc.exp.phase1 import tokenizer_align as talign
    from rc.run import hooks
    from rc.run.prompts import encode, render

    cache_dir = Path(cache_dir)
    head_layers = sorted({L for L, _ in heads})
    pipe.assert_donor_cache_complete(
        cache_dir,
        units,
        layers=layers if arm in ("assign_resid", "random_assign_resid") else [],
        head_layers=head_layers if arm in ("fetch_heads_z", "random_heads_z") else [],
        heads=heads,
        d_model=int(loaded.d_model),
        tok=loaded.tok,
        chat_template=chat_template,
        mode=alignment_mode,
    )
    rows: list[dict[str, Any]] = []
    resid_layers = [int(L) for L in layers if int(L) < loaded.n_layers]
    with talign.temporary_chat_template(loaded.tok, chat_template):
        for unit in units:
            path = cache_dir / f"{unit.item_id}.npz"
            blob = np.load(path)
            text = render(
                loaded.tok, unit.program.text, prompt_id=unit.prompt_id, chat_template=chat_template
            )
            ids = list(encode(loaded.tok, text))
            assign = list(repr_mod.span_positions(loaded.tok, unit, "assign"))
            if not assign:
                raise pipe.L1PipelineError(
                    f"empty assign span for recipient item={unit.item_id}; refusing position fallback"
                )
            np_assign = [int(x) for x in blob["assign"]]
            if np_assign != assign:
                raise pipe.L1PipelineError(
                    f"assign positions donor≠recipient for {unit.item_id}: {np_assign} vs {assign}"
                )
            clean = mech.graded_continuations(loaded, ids, unit.v, unit.baseline)
            clean_m = float(clean["log_odds_v_vs_baseline"])
            if not math.isfinite(clean_m):
                raise pipe.L1PipelineError(f"nonfinite clean log_odds for {unit.item_id}")
            donor_m = float(donor_clean[unit.item_id])
            if not math.isfinite(donor_m):
                raise pipe.L1PipelineError(f"nonfinite donor_clean for {unit.item_id}")
            sham_layer = resid_layers[0] if resid_layers else 0
            with hooks.sham(loaded, "resid", sham_layer, assign):
                noop = mech.graded_continuations(loaded, ids, unit.v, unit.baseline)
            c.sanity_gate(clean_m, float(noop["log_odds_v_vs_baseline"]), label=f"l1_noop_{unit.item_id}")
            if arm in ("assign_resid", "random_assign_resid"):
                for layer in resid_layers:
                    key = f"resid_{layer}"
                    values = torch.as_tensor(blob[key])
                    if int(values.shape[0]) != len(assign):
                        raise pipe.L1PipelineError(
                            f"resid cache rows {int(values.shape[0])} != assign positions {len(assign)} "
                            f"for {unit.item_id} layer={layer} (refusing silent truncation)"
                        )
                    with hooks.patch_resid(loaded, layer, assign, values):
                        got = mech.graded_continuations(loaded, ids, unit.v, unit.baseline)
                    patched_m = float(got["log_odds_v_vs_baseline"])
                    rows.append(
                        {
                            "item_id": unit.item_id,
                            "arm": arm,
                            "layer": layer,
                            "clean": clean_m,
                            "patched": patched_m,
                            "donor_clean": donor_m,
                            "restoration": restoration_direction(donor_m, patched_m, clean_m),
                            "delta": patched_m - clean_m,
                        }
                    )
            elif arm in ("fetch_heads_z", "random_heads_z"):
                answer = [len(ids) - 1]
                np_answer = [int(x) for x in blob["answer"]]
                if np_answer != answer:
                    raise pipe.L1PipelineError(
                        f"answer positions donor≠recipient for {unit.item_id}: {np_answer} vs {answer}"
                    )
                dead_z: dict[int, Any] = {}
                for L, _H in heads:
                    key = f"z_{L}"
                    if key not in blob.files:
                        raise pipe.L1PipelineError(f"missing z activations {key} for item={unit.item_id}")
                    dead_z[L] = torch.as_tensor(blob[key])
                if not dead_z:
                    raise pipe.L1PipelineError(f"missing z activations for heads patch item={unit.item_id}")
                applied: list[dict[str, Any]] = []
                with c.freeze_heads_z(
                    loaded,
                    heads,
                    dead_z,
                    answer,
                    source_rows=list(range(len(answer))),
                    applied=applied,
                ):
                    got_h = mech.graded_continuations(loaded, ids, unit.v, unit.baseline)
                if not applied:
                    raise pipe.L1PipelineError(
                        f"head patch applied zero sites for {unit.item_id} (compact-z mapping failed)"
                    )
                patched_m = float(got_h["log_odds_v_vs_baseline"])
                rows.append(
                    {
                        "item_id": unit.item_id,
                        "arm": arm,
                        "layer": -1,
                        "clean": clean_m,
                        "patched": patched_m,
                        "donor_clean": donor_m,
                        "restoration": restoration_direction(donor_m, patched_m, clean_m),
                        "delta": patched_m - clean_m,
                    }
                )
            else:
                raise pipe.L1PipelineError(f"unknown patch arm {arm!r}")
    pipe.assert_intervention_coverage(
        rows, units, arm, layers=resid_layers if arm in ("assign_resid", "random_assign_resid") else None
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

    holder: dict[str, Any] = {}

    def load_stage(name: str):
        if loaded_by_stage and name in loaded_by_stage:
            return loaded_by_stage[name], False
        from rc.exp.phase1.snapshot_resolve import resolve_model_yaml_snapshot

        resolve_model_yaml_snapshot(name, allow_download=bool(cfg.get("allow_download")))
        return e2.load_model(
            {**dict(cfg), "model": name, "device": device, "local_files_only": True}
        ), True

    from rc.exp.phase1 import l1_transitions as l1t
    from rc.exp.phase1 import tokenizer_align as talign
    from rc.run.prompts import encode, render

    # CPU tokenizer preflight for ALL transitions before any GPU model load.
    preflight = l1t.preflight_all_transitions(
        patch_pairs,
        units,
        cfg=cfg,
        allow_download=bool(cfg.get("allow_download")),
    )
    c.write_json(out / "alignment_preflight.json", preflight)

    # --- D5 readout on first available stage (prefer DPO); sequential — one model at a time ---
    readout_stage = "olmo3-7b-think-dpo" if "olmo3-7b-think-dpo" in stages else stages[0]
    if loaded_by_stage is None:
        from rc.exp.phase1.snapshot_resolve import resolve_model_yaml_snapshot

        needed = {readout_stage}
        for src, dst in patch_pairs:
            needed.add(src)
            needed.add(dst)
        for name in sorted(needed):
            resolve_model_yaml_snapshot(name, allow_download=bool(cfg.get("allow_download")))
    loaded, owned = load_stage(readout_stage)
    holder["readout"] = loaded
    from rc.exp.phase1 import l1_d5_discovery as d5disc
    from rc.exp.phase1 import l1_n3_f5 as f5mod

    ranking_pop = str(cfg.get("d5_ranking_population") or "dead")
    disc_mode = str(cfg.get("d5_discovery_mode") or "in_sample")
    traj = f5mod.resolve_f5_trajectories_path(cfg)
    d5_follow = d5disc.load_dpo_follow_by_pair_id(traj) if traj is not None else None
    eval_fams = {str(u.family_id) for u in units}
    eval_items = {str(u.item_id) for u in units}
    disc_units = list(units)
    disc_audit: dict[str, Any] = {
        "ranking_population": ranking_pop,
        "d5_discovery_mode": disc_mode,
        "limitation": (
            "in_sample ranking uses evaluation DEAD items (not a held-out causal claim for heads). "
            "family_disjoint requires leftover families; if L1 eval covers all T0–T3 families, "
            "use L1n3 fetch_heads.json instead."
        ),
    }
    if disc_mode == "family_disjoint":
        if traj is None:
            raise pipe.L1PipelineError("d5_discovery_mode=family_disjoint requires f5_trajectories")
        items_path = Path(str(cfg.get("items") or "store/exec_status_v3"))
        all_units = repr_mod.units_from_records(mech.load_exec_records(items_path), set_name="v3")
        disc_units, pool_audit = d5disc.build_discovery_pool(
            all_units,
            trajectories_csv=traj,
            evaluation_family_ids=eval_fams,
            evaluation_item_ids=eval_items,
        )
        disc_audit["pool"] = pool_audit
    d5_rows = d5_readout(
        loaded,
        disc_units,
        dpo_follow_by_pair=d5_follow,
        context=f"L1 D5 readout ({readout_stage})",
        ranking_population=ranking_pop,
    )
    disc_ids = {str(r["item_id"]) for r in d5_rows}
    disc_audit["n_d5_rows"] = len(d5_rows)
    disc_audit["n_d5_dead_items"] = len({r["item_id"] for r in d5_rows if r.get("pair_role") == "dead"})
    disc_audit["n_d5_live_items"] = len({r["item_id"] for r in d5_rows if r.get("pair_role") == "live"})
    disc_audit["evaluation_item_overlap"] = sorted(disc_ids & eval_items)
    disc_audit["evaluation_item_overlap_count"] = len(disc_ids & eval_items)
    c.write_json(out / "discovery_audit.json", disc_audit)
    tops = pipe.require_fetch_heads(
        rank_fetch_heads(d5_rows, top_k=int(cfg.get("top_k") or TOP_K_HEADS)),
        context=f"L1 D5 readout ({readout_stage})",
    )
    ranking_method = "behavioural_contrast"
    c.write_json(
        out / "fetch_heads.json",
        {
            "heads": tops,
            "stage": readout_stage,
            "n_d5_rows": len(d5_rows),
            "ranking_method": ranking_method,
            "ranking_population": ranking_pop,
            "d5_discovery_mode": disc_mode,
        },
    )
    heads = [(int(h["layer"]), int(h["head"])) for h in tops]
    n_model_layers = int(loaded.n_layers)
    patch_layers = resolve_patch_layers(cfg, n_model_layers)
    if owned:
        pipe.release_owned_model(holder, "readout", owned=True)
    else:
        holder.pop("readout", None)
    loaded = None

    d5_only = [{**r, "arm": "d5"} for r in d5_rows]
    c.write_rows_parquet(out / "d5", d5_only, name="rows.parquet")
    c.write_json(out / "d5" / "status.json", {"arm": "d5", "n_rows": len(d5_only), "status": "ok"})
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

    transition_results: list[dict[str, Any]] = []
    failed: list[str] = []
    all_rows: list[dict[str, Any]] = list(d5_only)
    resume = bool(cfg.get("resume_transitions", True))

    for src, dst in patch_pairs:
        slug = l1t.transition_slug(src, dst)
        if resume and l1t.transition_complete(out, src, dst):
            rows = l1t.load_transition_rows(out, src, dst)
            all_rows.extend(rows)
            transition_results.append(
                {"src": src, "dst": dst, "slug": slug, "status": "resumed", "n_rows": len(rows)}
            )
            continue
        mode, common_tmpl = l1t.resolve_common_template_for_pair(cfg, src, dst)
        try:
            donor, owned_d = load_stage(src)
            holder["donor"] = donor
            donor_units = units
            d_layers = [L for L in patch_layers if L < donor.n_layers] or default_patch_layers(donor.n_layers)
            d_heads = c.scale_heads_to_model(heads, n_layers=donor.n_layers, n_heads=donor.n_heads)
            if loaded_by_stage and dst in loaded_by_stage:
                recip_tok = loaded_by_stage[dst].tok
            else:
                recip_tok = talign.load_tokenizer_only(dst, allow_download=bool(cfg.get("allow_download")))
            cache_dir = cache_root / f"{src}_to_{dst}"
            reuse = l1t.audit_donor_cache_reuse(
                cache_dir,
                src=src,
                dst=dst,
                units=donor_units,
                layers=d_layers,
                heads=d_heads,
                d_model=int(donor.d_model),
                recip_tok=recip_tok,
                chat_template=common_tmpl,
                mode=mode,
            )
            c.write_json(l1t.transition_dir(out, src, dst) / "cache_reuse.json", reuse)
            donor_clean: dict[str, float] = {}
            with talign.temporary_chat_template(donor.tok, common_tmpl):
                for u in donor_units:
                    text = render(
                        donor.tok, u.program.text, prompt_id=u.prompt_id, chat_template=common_tmpl
                    )
                    ids = list(encode(donor.tok, text))
                    g = mech.graded_continuations(donor, ids, u.v, u.baseline)
                    donor_clean[u.item_id] = float(g["log_odds_v_vs_baseline"])
            if not reuse.get("reusable"):
                cache_donor_activations(
                    donor,
                    donor_units,
                    cache_dir,
                    layers=d_layers,
                    heads=d_heads,
                    stage=src,
                    recip_tok=recip_tok,
                    chat_template=common_tmpl,
                    alignment_mode=mode,
                )
            recip_tok = None
            if owned_d:
                pipe.release_owned_model(holder, "donor", owned=True)
            else:
                holder.pop("donor", None)
            donor = None
            recip, owned_r = load_stage(dst)
            holder["recip"] = recip
            r_layers = [L for L in d_layers if L < recip.n_layers]
            r_heads = c.scale_heads_to_model(heads, n_layers=recip.n_layers, n_heads=recip.n_heads)
            resid_rows = patch_from_cache(
                recip,
                donor_units,
                cache_dir,
                layers=r_layers,
                heads=[],
                donor_clean=donor_clean,
                arm="assign_resid",
                chat_template=common_tmpl,
                alignment_mode=mode,
            )
            head_rows = patch_from_cache(
                recip,
                donor_units,
                cache_dir,
                layers=[],
                heads=r_heads,
                donor_clean=donor_clean,
                arm="fetch_heads_z",
                chat_template=common_tmpl,
                alignment_mode=mode,
            )
            patch_rows = resid_rows + head_rows
            for row in patch_rows:
                row["src"] = src
                row["dst"] = dst
                row["alignment_mode"] = mode
            expect = l1t.expected_intervention_rows(n_units=len(donor_units), n_resid_layers=len(r_layers))
            if len(patch_rows) != expect and len(r_layers) == len(patch_layers):
                raise pipe.L1PipelineError(
                    f"{src}→{dst}: intervention rows {len(patch_rows)} != expected {expect}"
                )
            meta = l1t.write_transition_rows(
                out,
                src,
                dst,
                patch_rows,
                meta={
                    "alignment_mode": mode,
                    "n_resid_layers": len(r_layers),
                    "n_units": len(donor_units),
                    "cache_reused": bool(reuse.get("reusable")),
                },
            )
            all_rows.extend(patch_rows)
            transition_results.append(meta)
            if owned_r:
                pipe.release_owned_model(holder, "recip", owned=True)
            else:
                holder.pop("recip", None)
            recip = None
        except Exception as exc:  # noqa: BLE001 — continue independent transitions
            failed.append(f"{src}→{dst}: {exc}")
            c.write_json(
                l1t.transition_dir(out, src, dst) / "status.json",
                {"src": src, "dst": dst, "slug": slug, "status": "failed", "error": str(exc)},
            )
            for key in ("donor", "recip"):
                if key in holder:
                    try:
                        pipe.release_owned_model(holder, key, owned=True)
                    except Exception:  # noqa: BLE001
                        holder.pop(key, None)

    path = c.write_rows_parquet(out, all_rows)
    summary = {
        "n_rows": len(all_rows),
        "n_d5_rows": len(d5_only),
        "n_intervention_rows": len(all_rows) - len(d5_only),
        "n_fetch_heads": len(tops),
        "patch_layers": patch_layers,
        "n_patch_layers": len(patch_layers),
        "transitions": transition_results,
        "failed_transitions": failed,
        "expected_intervention_rows_per_transition": l1t.expected_intervention_rows(
            n_units=len(units), n_resid_layers=len(patch_layers)
        ),
        "primary_contrast": c.PRIMARY_CONTRASTS["L1"],
        "sft_dpo_common_template_default": True,
        "scientific_note": (
            "SFT→DPO uses controlled common DPO chat_template when enabled; "
            "native-template comparisons remain separate and must not be pooled."
        ),
    }
    c.write_json(out / "summary.json", summary)
    if failed:
        raise pipe.L1PipelineError(
            "L1 incomplete: failed transitions remain (per-transition parquet preserved where completed): "
            + " | ".join(failed)
        )
    if len(all_rows) <= len(d5_only):
        raise pipe.L1PipelineError(
            "L1 produced zero intervention rows — refusing synthetic success fallback"
        )
    return {
        "n_rows": len(all_rows),
        "gpu_seconds": time.time() - t0,
        "rows_path": str(path),
        "fetch_heads": tops,
        "transitions": transition_results,
    }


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
    run_cfg_compute = {
        **dict(cfg),
        "resume_transitions": bool(resume) or bool(cfg.get("resume_transitions", True)),
        "sft_dpo_common_template": cfg.get("sft_dpo_common_template", True),
    }
    result = run_l1_compute(
        run_cfg_compute,
        out,
        device=device_s,
        loaded_by_stage=loaded_by_stage,
        units=units,
        n_pairs=n_pairs,
    )
    # Final SHA256SUMS only after all required transitions pass (run_l1_compute raises otherwise).
    c.finish_step(out, manifest, experiment="L1", gpu_seconds=float(result.get("gpu_seconds") or 0.0), forwards=None, forwards_basis="n_rows_not_equivalent", model_family_name="olmo")
    return {"out": str(out), "plan": plan, "result": result}
