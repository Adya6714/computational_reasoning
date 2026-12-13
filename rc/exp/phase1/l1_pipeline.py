"""Shared scientific-integrity helpers for L1 / L1n3 donor-cache patching pipeline."""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

ArmName = Literal["assign_resid", "fetch_heads_z", "random_assign_resid", "random_heads_z"]

# Design header (rc/exp/phase1/l1_n3.py): re-broken = SFT follows, DPO fixed, final follows.
# Operationalized with teacher-forced prefer_v at assign-site rivalry (v vs baseline) — no PI thresholds.
L1N3_CHECKPOINT_STAGES: tuple[str, str, str] = (
    "olmo3-7b-think-sft",
    "olmo3-7b-think-dpo",
    "olmo3-7b-think",
)

L1N3_TRANSITION_TABLE: tuple[dict[str, str], ...] = (
    {
        "tag": "rebroken",
        "definition": "SFT follows, DPO fixed, final follows (design L1n3)",
        "operational": "prefer_v_sft==0 AND prefer_v_dpo==1 AND prefer_v_final==0",
        "interpretation": (
            "prefer_v==1 means log_odds(v)>0 (teacher-forced preference for assigned v over baseline); "
            "prefer_v==0 means preference for baseline. "
            "'Follows' / re-broken note-following ⟺ prefer_v==0; 'fixed' at DPO ⟺ prefer_v==1."
        ),
    },
    {
        "tag": "never_followed",
        "definition": "Control items that do not re-follow at final",
        "operational": "prefer_v_final==1 AND NOT rebroken",
        "interpretation": "Final checkpoint prefers v (does not exhibit note-following pattern)",
    },
    {
        "tag": "excluded",
        "definition": "Does not match rebroken or never_followed selection",
        "operational": "all other checkpoint patterns",
        "interpretation": "Not used in primary L1n3 contrast rows",
    },
)


class L1PipelineError(RuntimeError):
    """Invalid donor cache, coverage, labels, or checkpoint dependencies for L1/L1n3."""


def require_fetch_heads(ranked: Sequence[Mapping[str, Any]], *, context: str) -> list[dict[str, Any]]:
    if not ranked:
        raise L1PipelineError(
            f"{context}: empty DPO fetch-head ranking — refusing arbitrary layer-zero head fallback"
        )
    return [dict(r) for r in ranked]


def prefer_v_from_graded(graded: Mapping[str, float]) -> float:
    lo = float(graded["log_odds_v_vs_baseline"])
    if not math.isfinite(lo):
        raise L1PipelineError(f"nonfinite log_odds in graded readout: {lo!r}")
    pv = graded.get("prefer_v")
    if pv is not None and math.isfinite(float(pv)):
        return float(pv)
    return float(lo > 0.0)


def measure_checkpoint_prefer_v(
    loaded_by_stage: Mapping[str, Any],
    units: Sequence[Any],
    *,
    stages: Sequence[str] = L1N3_CHECKPOINT_STAGES,
    prompt_id: str = "P1b",
) -> dict[str, dict[str, float]]:
    from rc.exp import exec_status as mech
    from rc.run.prompts import encode, render

    missing = [s for s in stages if s not in loaded_by_stage]
    if missing:
        raise L1PipelineError(
            f"L1n3 checkpoint labeling requires loaded stages {list(stages)}; missing {missing}"
        )
    out: dict[str, dict[str, float]] = {}
    for u in units:
        iid = str(u.item_id)
        out[iid] = {}
        for stage in stages:
            loaded = loaded_by_stage[stage]
            text = render(loaded.tok, u.program.text, prompt_id=prompt_id)
            ids = list(encode(loaded.tok, text))
            graded = mech.graded_continuations(loaded, ids, u.v, u.baseline)
            short = stage.rsplit("-", 1)[-1] if stage.startswith("olmo3") else stage
            key = {"olmo3-7b-think-sft": "sft", "olmo3-7b-think-dpo": "dpo", "olmo3-7b-think": "final"}.get(
                stage, short
            )
            out[iid][key] = prefer_v_from_graded(graded)
    return out


def classify_l1n3_tag(prefs: Mapping[str, float]) -> str:
    pv_sft = float(prefs.get("sft", float("nan")))
    pv_dpo = float(prefs.get("dpo", float("nan")))
    pv_final = float(prefs.get("final", float("nan")))
    for v in (pv_sft, pv_dpo, pv_final):
        if not math.isfinite(v):
            raise L1PipelineError(f"nonfinite checkpoint prefer_v for classification: {prefs!r}")
    rebroken = pv_sft == 0.0 and pv_dpo == 1.0 and pv_final == 0.0
    if rebroken:
        return "rebroken"
    if pv_final == 1.0:
        return "never_followed"
    return "excluded"


def label_units_from_checkpoints(
    loaded_by_stage: Mapping[str, Any],
    units: Sequence[Any],
    *,
    n_items: int,
    prompt_id: str = "P1b",
    prefer_v_override: Mapping[str, Mapping[str, float]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return labelled units + audit dict (transition table copy and per-item prefs)."""
    if prefer_v_override is not None:
        prefs = {str(k): dict(v) for k, v in prefer_v_override.items()}
        for u in units:
            if str(u.item_id) not in prefs:
                prefs[str(u.item_id)] = measure_checkpoint_prefer_v(
                    loaded_by_stage, [u], prompt_id=prompt_id
                )[str(u.item_id)]
    else:
        prefs = measure_checkpoint_prefer_v(
            loaded_by_stage, units, prompt_id=prompt_id
        )
    labelled: list[dict[str, Any]] = []
    counts: dict[str, int] = defaultdict(int)
    for u in units:
        iid = str(u.item_id)
        if iid not in prefs:
            raise L1PipelineError(f"missing checkpoint measurements for item_id={iid}")
        tag = classify_l1n3_tag(prefs[iid])
        counts[tag] += 1
        labelled.append({"unit": u, "tag": tag, "checkpoint_prefer_v": dict(prefs[iid])})
    rebroken = [x for x in labelled if x["tag"] == "rebroken"]
    controls = [x for x in labelled if x["tag"] == "never_followed"]
    if not rebroken:
        raise L1PipelineError(
            "no items classified rebroken after checkpoint prefer_v measurement — "
            "refusing production L1n3 (need SFT follows / DPO fixed / final follows pattern)"
        )
    if not controls:
        raise L1PipelineError("no never_followed control items after checkpoint labeling")
    selected = (rebroken + controls)[: max(int(n_items), 1)]
    audit = {
        "transition_table": list(L1N3_TRANSITION_TABLE),
        "checkpoint_stages": list(L1N3_CHECKPOINT_STAGES),
        "tag_counts_all": dict(counts),
        "n_rebroken": len(rebroken),
        "n_never_followed": len(controls),
        "n_selected": len(selected),
        "per_item_prefer_v": prefs,
    }
    return selected, audit


def dpo_restore_share_detailed(*, clean_final: float, clean_dpo: float, patched: float) -> dict[str, Any]:
    cf, cd, p = float(clean_final), float(clean_dpo), float(patched)
    gap = cd - cf
    raw = {
        "clean_final": cf,
        "clean_dpo": cd,
        "patched": p,
        "gap_dpo_minus_final": gap,
    }
    if not all(math.isfinite(x) for x in (cf, cd, p, gap)):
        return {**raw, "dpo_restore_share": float("nan"), "defined": False, "reason": "nonfinite_input"}
    if abs(gap) < 1e-12:
        return {**raw, "dpo_restore_share": float("nan"), "defined": False, "reason": "zero_gap"}
    share = (p - cf) / gap
    return {**raw, "dpo_restore_share": float(share), "defined": True, "reason": ""}


def summarize_restore_shares(rows: Sequence[Mapping[str, Any]], *, tag: str | None = None) -> dict[str, Any]:
    subset = [r for r in rows if tag is None or r.get("tag") == tag]
    defined = []
    undefined = 0
    for r in subset:
        det = r.get("dpo_restore_share_detail") or {}
        if det.get("defined"):
            defined.append(float(det["dpo_restore_share"]))
        elif r.get("dpo_restore_share") == r.get("dpo_restore_share") and math.isfinite(float(r["dpo_restore_share"])):
            defined.append(float(r["dpo_restore_share"]))
        else:
            undefined += 1
    return {
        "n_rows": len(subset),
        "n_defined": len(defined),
        "n_undefined": undefined,
        "mean_defined_only": float(sum(defined) / len(defined)) if defined else float("nan"),
    }


def _tokenizer_fingerprint(tok) -> str:
    name = str(getattr(tok, "name_or_path", "") or "")
    return hashlib.sha256(name.encode("utf-8")).hexdigest()[:16]


def write_donor_cache_manifest(
    cache_dir: Path,
    *,
    units: Sequence[Any],
    layers: Sequence[int],
    head_layers: Sequence[int],
    heads: Sequence[tuple[int, int]],
    d_model: int,
    tok,
    stage: str,
) -> None:
    manifest = {
        "stage": stage,
        "n_items": len(units),
        "item_ids": [str(u.item_id) for u in units],
        "layers": [int(L) for L in layers],
        "head_layers": [int(L) for L in head_layers],
        "heads": [[int(a), int(b)] for a, b in heads],
        "d_model": int(d_model),
        "tokenizer_fingerprint": _tokenizer_fingerprint(tok),
    }
    (Path(cache_dir) / "donor_cache_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def assert_donor_cache_complete(
    cache_dir: Path,
    units: Sequence[Any],
    *,
    layers: Sequence[int],
    head_layers: Sequence[int],
    heads: Sequence[tuple[int, int]],
    d_model: int,
    tok,
) -> dict[str, Any]:
    import numpy as np

    cache_dir = Path(cache_dir)
    man_path = cache_dir / "donor_cache_manifest.json"
    if man_path.is_file():
        manifest = json.loads(man_path.read_text(encoding="utf-8"))
        if int(manifest.get("d_model", d_model)) != int(d_model):
            raise L1PipelineError(
                f"donor cache d_model mismatch: manifest={manifest.get('d_model')} model={d_model}"
            )
        fp = manifest.get("tokenizer_fingerprint")
        if fp and fp != _tokenizer_fingerprint(tok):
            raise L1PipelineError("donor cache tokenizer fingerprint mismatch vs recipient")
    missing_files: list[str] = []
    bad_keys: list[str] = []
    for u in units:
        path = cache_dir / f"{u.item_id}.npz"
        if not path.is_file():
            missing_files.append(str(path))
            continue
        blob = np.load(path)
        for layer in layers:
            key = f"resid_{layer}"
            if key not in blob.files:
                bad_keys.append(f"{u.item_id}:{key}")
                continue
            arr = np.asarray(blob[key])
            if arr.ndim != 2 or int(arr.shape[-1]) != int(d_model):
                raise L1PipelineError(
                    f"bad resid shape {u.item_id} {key}: {arr.shape} expected (*, {d_model})"
                )
        for layer in head_layers:
            key = f"z_{layer}"
            if key not in blob.files:
                bad_keys.append(f"{u.item_id}:{key}")
                continue
            arr = np.asarray(blob[key])
            if arr.ndim != 2:
                raise L1PipelineError(f"bad z shape {u.item_id} {key}: {arr.shape}")
    if missing_files:
        raise L1PipelineError(
            f"donor cache missing {len(missing_files)} item files (fail closed). e.g. {missing_files[0]}"
        )
    if bad_keys:
        raise L1PipelineError(
            f"donor cache missing activation keys: {bad_keys[:5]}{'...' if len(bad_keys) > 5 else ''}"
        )
    return {"n_items": len(units), "n_layers": len(layers), "n_head_layers": len(head_layers)}


def assert_intervention_coverage(
    rows: Sequence[Mapping[str, Any]],
    units: Sequence[Any],
    arm: ArmName,
    *,
    layers: Sequence[int] | None = None,
) -> None:
    by_item: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        if str(r.get("arm") or "") == arm:
            by_item[str(r["item_id"])].append(r)
    for u in units:
        iid = str(u.item_id)
        got = by_item.get(iid, [])
        if not got:
            raise L1PipelineError(f"intervention coverage: no rows for item_id={iid} arm={arm}")
        if arm in ("assign_resid", "random_assign_resid"):
            if layers is None:
                raise L1PipelineError(f"layers required for coverage check arm={arm}")
            got_layers = {int(r["layer"]) for r in got}
            want = set(int(L) for L in layers)
            if got_layers != want:
                raise L1PipelineError(
                    f"coverage mismatch item={iid} arm={arm}: layers={sorted(got_layers)} expected={sorted(want)}"
                )
        elif arm in ("fetch_heads_z", "random_heads_z"):
            if len(got) != 1:
                raise L1PipelineError(
                    f"coverage mismatch item={iid} arm={arm}: expected 1 row got {len(got)}"
                )


def join_tags_by_item_id(rows: Sequence[Mapping[str, Any]], labelled: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    by_id = {str(lab["unit"].item_id): lab for lab in labelled}
    out: list[dict[str, Any]] = []
    for row in rows:
        iid = str(row.get("item_id") or "")
        lab = by_id.get(iid)
        if lab is None:
            raise L1PipelineError(f"intervention row item_id={iid} has no label join")
        merged = dict(row)
        merged["tag"] = lab["tag"]
        merged["checkpoint_prefer_v"] = lab.get("checkpoint_prefer_v")
        out.append(merged)
    return out


def random_resid_layers(
    primary_layers: Sequence[int],
    n_layers: int,
    *,
    seed: int,
    count: int | None = None,
) -> list[int]:
    import random

    primary = set(int(L) for L in primary_layers if 0 <= int(L) < n_layers)
    pool = [L for L in range(n_layers) if L not in primary]
    if not pool:
        raise L1PipelineError(
            "random resid control: no layers disjoint from primary assign layers"
        )
    k = int(count if count is not None else len(primary))
    k = min(k, len(pool))
    rng = random.Random(int(seed))
    return sorted(rng.sample(pool, k=k))


def random_control_heads(
    primary: Sequence[tuple[int, int]],
    n_layers: int,
    n_heads: int,
    *,
    seed: int,
) -> list[tuple[int, int]]:
    """Layer-matched random heads that are disjoint from the primary set.

    Never falls back to primary heads. Requires at least one unused head per
    primary layer (or enough heads in other layers when a layer is exhausted).
    """
    import random

    primary_list = [(int(a), int(b)) for a, b in primary]
    primary_set = set(primary_list)
    if not primary_list:
        raise L1PipelineError("random head control: empty primary head list")
    if n_heads < 2 and any(True for _ in primary_list):
        # Need room for a distinct head; single-head models cannot host a head control.
        raise L1PipelineError(
            f"random head control impossible: n_heads={n_heads} cannot be disjoint from primary"
        )
    by_layer: dict[int, list[int]] = {}
    for layer, head in primary_list:
        by_layer.setdefault(layer, []).append(head)
    rng = random.Random(int(seed))
    chosen: list[tuple[int, int]] = []
    for layer, used in sorted(by_layer.items()):
        banned = set(used)
        pool = [h for h in range(n_heads) if h not in banned]
        if len(pool) < len(used):
            raise L1PipelineError(
                f"random head control: layer {layer} has only {len(pool)} non-primary heads "
                f"but needs {len(used)} (n_heads={n_heads}); refusing overlap with primary"
            )
        picks = rng.sample(pool, k=len(used))
        chosen.extend((layer, h) for h in picks)
    if any(p in primary_set for p in chosen):
        raise L1PipelineError(
            f"random head control overlaps primary: {sorted(set(chosen) & primary_set)}"
        )
    if len(chosen) != len(primary_list):
        raise L1PipelineError(
            f"random head control cardinality mismatch: {len(chosen)} vs primary {len(primary_list)}"
        )
    _ = n_layers  # documented for callers; layer identity comes from primary
    return chosen