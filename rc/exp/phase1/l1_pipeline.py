"""Shared scientific-integrity helpers for L1 / L1n3 donor-cache patching pipeline."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

ArmName = Literal["assign_resid", "fetch_heads_z", "random_assign_resid", "random_heads_z"]

# Primary L1n3 labels use *generation* follow = int(gen == assigned) from F5 (see l1_n3_f5).
# On DEAD items, follow=1 is the erroneous assigned-value behaviour.
# Rebroken = SFT follow=1, DPO follow=0, final follow=1 (code 101) — NOT prefer_v 0→1→0.
L1N3_CHECKPOINT_STAGES: tuple[str, str, str] = (
    "olmo3-7b-think-sft",
    "olmo3-7b-think-dpo",
    "olmo3-7b-think",
)

L1N3_TRANSITION_TABLE: tuple[dict[str, str], ...] = (
    {
        "tag": "rebroken",
        "f5_code": "101",
        "definition": "SFT follows assigned, DPO fixed (does not follow), final re-follows (F5)",
        "operational": "follow_sft==1 AND follow_dpo==0 AND follow_final==1",
        "interpretation": (
            "On DEAD items, follow=int(gen_value==assigned_value) is erroneous note-following. "
            "Rebroken is the 101 subset of DPO-fixed. Teacher-forced prefer_v is diagnostic only."
        ),
    },
    {
        "tag": "stable_control",
        "f5_code": "000",
        "definition": "Never followed at SFT/DPO/final (stable non-followers)",
        "operational": "follow_sft==0 AND follow_dpo==0 AND follow_final==0",
        "interpretation": "Matched behavioural controls for rebroken.",
    },
    {
        "tag": "excluded",
        "f5_code": "*",
        "definition": "Other F5 codes (audit only; not primary contrast)",
        "operational": "all other SFT/DPO/final follow patterns on T0–T3 DEAD",
        "interpretation": "F5 groups (DPO-fixed, never-follow, …) reported separately from matched 000.",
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


def classify_l1n3_tag_from_follow(follows: Mapping[str, float]) -> str:
    """Primary tag from generation follow bits (F5). Keys: sft/dpo/final ∈ {0,1}."""
    from rc.exp.phase1.l1_n3_f5 import classify_follow_tag

    sft = int(follows["sft"])
    dpo = int(follows["dpo"])
    fin = int(follows["final"])
    return classify_follow_tag(sft, dpo, fin)


def classify_l1n3_tag(prefs: Mapping[str, float]) -> str:
    """DEPRECATED name kept for tests: interprets values as *follow* bits, not prefer_v.

    Historical bug used prefer_v 0→1→0; correct rebroken is follow 1→0→1.
    """
    return classify_l1n3_tag_from_follow(prefs)


def release_model_slot(holder: dict[str, Any], *keys: str) -> None:
    """Drop model references from ``holder`` then GC / empty CUDA cache."""
    for key in keys:
        holder.pop(key, None)
    finalize_gpu_release()


def release_owned_model(
    holder: dict[str, Any],
    key: str,
    *,
    owned: bool,
) -> None:
    """Clear holder before loading the next stage; caller must set local model var to None."""
    holder.pop(key, None)
    if owned:
        pass
    finalize_gpu_release()


def finalize_gpu_release() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def gpu_memory_snapshot() -> dict[str, float | bool | str]:
    try:
        import torch

        if not torch.cuda.is_available():
            return {"cuda": False}
        return {
            "cuda": True,
            "allocated_bytes": float(torch.cuda.memory_allocated()),
            "reserved_bytes": float(torch.cuda.memory_reserved()),
        }
    except Exception:
        return {"cuda": False}


def log_stage_gpu(stage: str, log: list[dict[str, Any]] | None, *, event: str) -> None:
    snap = gpu_memory_snapshot()
    snap.update({"stage": stage, "event": event})
    if log is not None:
        log.append(snap)


def measure_checkpoint_prefer_v_sequential(
    load_fn,
    units: Sequence[Any],
    *,
    stages: Sequence[str] = L1N3_CHECKPOINT_STAGES,
    prompt_id: str = "P1b",
    persist_path: Path | None = None,
) -> dict[str, dict[str, float]]:
    """Teacher-forced prefer_v diagnostic: one stage at a time, persist, release."""
    from rc.exp import exec_status as mech
    from rc.run.prompts import encode, render

    out: dict[str, dict[str, float]] = {str(u.item_id): {} for u in units}
    holder: dict[str, Any] = {}
    stage_key = {
        "olmo3-7b-think-sft": "sft",
        "olmo3-7b-think-dpo": "dpo",
        "olmo3-7b-think": "final",
    }
    for stage in stages:
        loaded, owned = load_fn(stage)
        holder[stage] = loaded
        key = stage_key.get(stage, stage)
        for u in units:
            text = render(loaded.tok, u.program.text, prompt_id=prompt_id)
            ids = list(encode(loaded.tok, text))
            graded = mech.graded_continuations(loaded, ids, u.v, u.baseline)
            out[str(u.item_id)][key] = prefer_v_from_graded(graded)
        if owned:
            release_model_slot(holder, stage)
        else:
            holder.pop(stage, None)
    if persist_path is not None:
        Path(persist_path).parent.mkdir(parents=True, exist_ok=True)
        Path(persist_path).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def label_units_from_checkpoints(
    loaded_by_stage: Mapping[str, Any],
    units: Sequence[Any],
    *,
    n_items: int,
    prompt_id: str = "P1b",
    prefer_v_override: Mapping[str, Mapping[str, float]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """REMOVED as primary cohort selector.

    Prefer_v is teacher-forced and was previously wired with reversed semantics.
    Use ``l1_n3_f5.build_historical_cohort`` (generation follow) instead.
    """
    raise L1PipelineError(
        "label_units_from_checkpoints/prefer_v primary labeling removed. "
        "Use historical F5 generation trajectories (l1_n3_f5.build_historical_cohort) "
        "or label_source=fresh with generation follow. "
        f"Canonical transition table: {list(L1N3_TRANSITION_TABLE)}"
    )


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
    chat_template: str | None = None,
    alignment_mode: str = "native",
    template_audit: Mapping[str, Any] | None = None,
) -> None:
    from rc.exp.phase1 import tokenizer_align as talign

    tok_info = talign.tokenizer_content_fingerprint(tok)
    eff_fp = (
        talign._sha256_text(str(chat_template))
        if chat_template is not None
        else tok_info["components"].get("chat_template")
    )
    manifest = {
        "stage": stage,
        "n_items": len(units),
        "item_ids": [str(u.item_id) for u in units],
        "layers": [int(L) for L in layers],
        "head_layers": [int(L) for L in head_layers],
        "heads": [[int(a), int(b)] for a, b in heads],
        "d_model": int(d_model),
        "alignment_schema": talign.ALIGNMENT_SCHEMA,
        "alignment_mode": alignment_mode,
        "effective_chat_template_fp": eff_fp,
        "template_audit": dict(template_audit or {}),
        "tokenizer": {
            "content_fingerprint": tok_info["content_fingerprint"],
            "core_fingerprint": tok_info["core_fingerprint"],
            "provenance": tok_info["provenance"],
            "native_chat_template_fp": tok_info["components"].get("chat_template"),
        },
        "item_alignments": {
            str(u.item_id): talign.item_alignment_fingerprint(tok, u, chat_template=chat_template)
            for u in units
        },
    }
    (Path(cache_dir) / "donor_cache_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def supplement_donor_cache_manifest_if_absent(
    cache_dir: Path,
    *,
    units: Sequence[Any],
    layers: Sequence[int],
    head_layers: Sequence[int],
    heads: Sequence[tuple[int, int]],
    d_model: int,
    tok,
    stage: str = "",
) -> bool:
    """Add alignment + tokenizer content fields to a legacy cache without overwriting existing keys.

    Requires every unit NPZ and ``assign``/``answer`` arrays to match recomputed alignment on ``tok``
    (the donor checkpoint tokenizer). Returns True if the manifest file was updated.
    """
    from rc.exp.phase1 import tokenizer_align as talign

    cache_dir = Path(cache_dir)
    man_path = cache_dir / "donor_cache_manifest.json"
    manifest: dict[str, Any] = {}
    if man_path.is_file():
        manifest = json.loads(man_path.read_text(encoding="utf-8"))
        if manifest.get("item_alignments") and (manifest.get("tokenizer") or {}).get("content_fingerprint"):
            return False
    import numpy as np

    item_alignments: dict[str, str] = {}
    for unit in units:
        iid = str(unit.item_id)
        path = cache_dir / f"{iid}.npz"
        if not path.is_file():
            raise L1PipelineError(f"cannot supplement manifest: missing donor cache file {path}")
        align = talign.item_alignment_payload(tok, unit)
        blob = np.load(path)
        np_assign = [int(x) for x in blob["assign"]]
        np_answer = [int(x) for x in blob["answer"]]
        if np_assign != align["assign_positions"] or np_answer != align["answer_positions"]:
            raise L1PipelineError(
                f"cannot supplement manifest: npz positions disagree with donor tokenizer for {iid}"
            )
        item_alignments[iid] = talign.item_alignment_fingerprint(tok, unit)
    tok_info = talign.tokenizer_content_fingerprint(tok)
    additions = {
        "alignment_schema": talign.ALIGNMENT_SCHEMA,
        "tokenizer": {
            "content_fingerprint": tok_info["content_fingerprint"],
            "provenance": tok_info["provenance"],
        },
        "item_alignments": item_alignments,
    }
    for key, val in additions.items():
        if key not in manifest:
            manifest[key] = val
        elif key == "tokenizer" and isinstance(manifest[key], dict) and isinstance(val, dict):
            for sk, sv in val.items():
                manifest[key].setdefault(sk, sv)
    if stage and "stage" not in manifest:
        manifest["stage"] = stage
    for field, val in (
        ("n_items", len(units)),
        ("item_ids", [str(u.item_id) for u in units]),
        ("layers", [int(L) for L in layers]),
        ("head_layers", [int(L) for L in head_layers]),
        ("heads", [[int(a), int(b)] for a, b in heads]),
        ("d_model", int(d_model)),
    ):
        manifest.setdefault(field, val)
    man_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return True


def assert_donor_cache_complete(
    cache_dir: Path,
    units: Sequence[Any],
    *,
    layers: Sequence[int],
    head_layers: Sequence[int],
    heads: Sequence[tuple[int, int]],
    d_model: int,
    tok,
    chat_template: str | None = None,
    mode: str = "native",
) -> dict[str, Any]:
    import numpy as np

    from rc.exp.phase1 import tokenizer_align as talign

    cache_dir = Path(cache_dir)
    man_path = cache_dir / "donor_cache_manifest.json"
    manifest: dict[str, Any] = {}
    if man_path.is_file():
        manifest = json.loads(man_path.read_text(encoding="utf-8"))
        if int(manifest.get("d_model", d_model)) != int(d_model):
            raise L1PipelineError(
                f"donor cache d_model mismatch: manifest={manifest.get('d_model')} model={d_model}"
            )
        item_alignments = manifest.get("item_alignments")
        if not item_alignments:
            raise L1PipelineError(
                "donor cache manifest lacks per-item alignment fingerprints (legacy cache); "
                "regenerate donor cache on the donor checkpoint or run "
                "supplement_donor_cache_manifest_if_absent with the donor tokenizer"
            )
        tok_block = manifest.get("tokenizer") or {}
        donor_content = tok_block.get("content_fingerprint")
        donor_core = tok_block.get("core_fingerprint")
        if not donor_content and not donor_core:
            raise L1PipelineError(
                "donor cache manifest lacks tokenizer content fingerprint; regenerate donor cache"
            )
        recip_info = talign.tokenizer_content_fingerprint(tok)
        man_mode = str(manifest.get("alignment_mode") or mode or "native")
        if man_mode == "native" or mode == "native":
            if donor_content and donor_content != recip_info["content_fingerprint"]:
                raise L1PipelineError(
                    "donor cache tokenizer content fingerprint mismatch vs recipient "
                    "(incompatible vocab/config/special tokens or chat template; fail closed)"
                )
        else:
            # Common-template caches: require core equality + effective template match.
            if donor_core and donor_core != recip_info["core_fingerprint"]:
                raise L1PipelineError(
                    "donor cache tokenizer core fingerprint mismatch vs recipient under common-template mode"
                )
            man_eff = manifest.get("effective_chat_template_fp")
            want_eff = (
                talign._sha256_text(str(chat_template))
                if chat_template is not None
                else recip_info["components"].get("chat_template")
            )
            if man_eff and want_eff and man_eff != want_eff:
                raise L1PipelineError(
                    f"donor cache effective chat_template fingerprint mismatch: "
                    f"manifest={man_eff} recipient_effective={want_eff}"
                )
        talign.assert_recipient_alignments(
            item_alignments,
            tok,
            units,
            cache_dir=cache_dir,
            error_cls=L1PipelineError,
            chat_template=chat_template,
        )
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