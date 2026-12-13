"""AG: attribution graphs (circuit-tracer + Qwen3-4B transcoders) and feature interventions.

Graphs for short LIVE/DEAD, embedded DEAD-followed/ignored, E0 PERSIST notes, twin aliasing.
Feature clamp/ablate on candidates that separate DEAD-ignored from DEAD-followed; measure
dead-follow and stale following on held-out pairs.

Must not import torch at module top level; must never import rc.grading.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from rc.common.manifest import DirtyTreeError, write_manifest
from rc.exp.phase1 import common as c

TRANSCODER_HF = "mwhanna/qwen3-4b-transcoders"
TRANSCODER_SET = "transcoders-hp"
MODEL_HF = "Qwen/Qwen3-4B"
CIRCUIT_TRACER_PIN = c.CIRCUIT_TRACER_PIN
# Neuronpedia / circuit-tracer notes (Hanna & Piotrowski): full download ~57 GiB;
# encoders alone ~28 GiB across 36 layers; --lazy-encoder idles ~8.9 GiB on 32 GB.
# Model + transcoders graph build ≈ 36.4 GB resident → practical minimum 80 GB GPU
# without aggressive lazy loading; with lazy encoder/decoder a 40 GB card can start
# but attribution peaks may still OOM — report both.
TRANSCODER_DOWNLOAD_GB = 57.0
TRANSCODER_ENCODER_RESIDENT_GB = 28.0
TRANSCODER_LAZY_IDLE_GB = 8.9
MODEL_PLUS_TRANSCODER_GB = 36.4
MIN_GPU_GB_PRACTICAL = 80
MIN_GPU_GB_LAZY = 40

GRAPH_BUCKETS = (
    "short_live",
    "short_dead",
    "embedded_dead_followed",
    "embedded_dead_ignored",
    "e0_persist",
    "twin_alias",
)
LOCI = ("guard", "assign", "note", "read")
N_GRAPH_PROMPTS = 40  # attribute() call count
N_PER_BUCKET = max(1, N_GRAPH_PROMPTS // len(GRAPH_BUCKETS))
HELD_OUT_PAIRS = 160
EXPECTED_COLS = (
    "pair_id",
    "arm",
    "feature_id",
    "metric",
    "clean",
    "intervened",
    "delta",
)


class AgModel(Protocol):
    """Minimal surface used by AG compute (ReplacementModel or test double)."""

    def attribute(self, prompt: str, **kwargs: Any) -> Any: ...

    def feature_intervention(self, prompt: str, interventions: Sequence[tuple], **kwargs: Any) -> Any: ...

    def get_activations(self, prompt: str, **kwargs: Any) -> Any: ...


@dataclass(frozen=True)
class AgPrompt:
    prompt_id: str
    bucket: str
    text: str
    family_id: str
    meta: dict[str, Any]


def gpu_feasibility_command() -> str:
    """Print-only install/VRAM recipe plus a 1–2 graph probe. Does not start the campaign."""
    return (
        "set -euo pipefail\n"
        "# CPU manifest (real stores, no GPU, no campaign):\n"
        "#   F5_TRAJECTORIES=... uv run rc phase1 ag --prepare-manifest "
        "--config configs/campaigns/phase1_qwen.yaml --out store/ag\n"
        f"uv pip install 'circuit-tracer=={CIRCUIT_TRACER_PIN}'\n"
        "python -c \"import circuit_tracer; "
        f"assert circuit_tracer.__version__=='{CIRCUIT_TRACER_PIN}', circuit_tracer.__version__\"\n"
        "python -c \"import torch; "
        "print('cuda', torch.cuda.is_available(), 'vram_gb', "
        "round(torch.cuda.get_device_properties(0).total_memory/1e9,1) if torch.cuda.is_available() else 0)\"\n"
        "nvidia-smi -L || true\n"
        "# 1–2 graph GPU probe only — never the 40-graph / 160-held-out campaign:\n"
        "uv run rc phase1 ag --feasibility-run --config configs/campaigns/phase1_qwen.yaml "
        "--out store/runs/phase1_ag_feasibility --device cuda\n"
    )


def build_ag_input_manifest(
    records: Sequence[Any],
    *,
    dpo_follow: Mapping[str, int],
    n_graphs: int = N_GRAPH_PROMPTS,
    n_held_out: int = HELD_OUT_PAIRS,
) -> dict[str, Any]:
    """Family-disjoint 40-graph / 160-held-out production inputs from real records + F5 DPO labels."""
    n_b = len(GRAPH_BUCKETS)
    base, rem = divmod(int(n_graphs), n_b)
    bucket_n = {b: base + (1 if i < rem else 0) for i, b in enumerate(GRAPH_BUCKETS)}
    followed_dead = []
    ignored_dead = []
    live = []
    dead_all = []
    by_pair: dict[str, dict[str, Any]] = {}
    for rec in records:
        if isinstance(rec, dict):
            role = str(rec.get("pair_role") or "")
            pid = str(rec.get("pair_id") or "")
            fam = str((rec.get("item") or {}).get("family_id") or "")
            text = ((rec.get("item") or {}).get("program") or {}).get("text") or ""
            item_id = str((rec.get("item") or {}).get("item_id") or "")
            v = (rec.get("item") or {}).get("program")
            v_int = int(getattr(v, "answer", None) or rec.get("v") or 0) if v is not None else int(rec.get("v") or 0)
        else:
            role = str(getattr(rec, "pair_role", "") or "")
            pid = str(getattr(rec, "pair_id", "") or "")
            fam = str(getattr(rec, "family_id", "") or getattr(getattr(rec, "item", None), "family_id", "") or "")
            prog = getattr(rec, "program", None) or getattr(getattr(rec, "item", None), "program", None)
            text = getattr(prog, "text", "") if prog is not None else ""
            item_id = str(getattr(rec, "item_id", "") or "")
            v_int = int(getattr(rec, "v", 0) or 0)
        if not text or not pid:
            continue
        row = {
            "pair_id": pid,
            "item_id": item_id,
            "family_id": fam,
            "pair_role": role,
            "text": text,
            "v": v_int,
            "baseline": int(getattr(rec, "baseline", 1) or 1) if not isinstance(rec, dict) else int(rec.get("baseline") or 1),
            "dpo_follow": dpo_follow.get(pid),
        }
        by_pair.setdefault(pid, {})[role] = row
        if role == "live":
            live.append(row)
        elif role == "dead":
            dead_all.append(row)
            if dpo_follow.get(pid) == 1:
                followed_dead.append(row)
            elif dpo_follow.get(pid) == 0:
                ignored_dead.append(row)

    def _take(rows: list[dict[str, Any]], n: int, used_fam: set[str]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in rows:
            if len(out) >= n:
                break
            if r["family_id"] in used_fam:
                continue
            out.append(r)
            used_fam.add(str(r["family_id"]))
        return out

    used: set[str] = set()
    buckets = {
        "short_live": _take(live, bucket_n["short_live"], used),
        "short_dead": _take(dead_all, bucket_n["short_dead"], used),
        "embedded_dead_followed": _take(followed_dead, bucket_n["embedded_dead_followed"], used),
        "embedded_dead_ignored": _take(ignored_dead, bucket_n["embedded_dead_ignored"], used),
        "e0_persist": _take(dead_all, bucket_n["e0_persist"], used),
        "twin_alias": _take(live, bucket_n["twin_alias"], used),
    }
    prompts: list[AgPrompt] = []
    for bucket, rows in buckets.items():
        for r in rows:
            prompts.append(
                AgPrompt(
                    prompt_id=f"{bucket}_{r['pair_id']}",
                    bucket=bucket,
                    text=r["text"],
                    family_id=str(r["family_id"]),
                    meta={"pair_id": r["pair_id"], "dpo_follow": r.get("dpo_follow"), "role": r["pair_role"]},
                )
            )
    if len(prompts) < n_graphs:
        raise RuntimeError(
            f"AG production manifest: only {len(prompts)} real graph prompts < {n_graphs}; "
            "refusing synthetic fill"
        )
    prompts = prompts[:n_graphs]
    disc_fams = {p.family_id for p in prompts}
    held: list[dict[str, Any]] = []
    for pid, roles in by_pair.items():
        if "dead" not in roles or "live" not in roles:
            continue
        fam = str(roles["dead"]["family_id"])
        if fam in disc_fams:
            continue
        if roles["dead"].get("dpo_follow") is None:
            continue
        held.append(
            {
                "pair_id": pid,
                "family_id": fam,
                "text": roles["dead"]["text"],
                "v": roles["dead"]["v"],
                "baseline": roles["dead"]["baseline"],
                "dpo_follow": roles["dead"]["dpo_follow"],
                "live_text": roles["live"]["text"],
            }
        )
        if len(held) >= n_held_out:
            break
    if len(held) < n_held_out:
        raise RuntimeError(
            f"AG production manifest: only {len(held)} family-disjoint held-out pairs < {n_held_out}"
        )
    held_fams = {h["family_id"] for h in held}
    if disc_fams & held_fams:
        raise RuntimeError("AG production manifest: discovery/held-out family overlap")
    return {
        "n_graphs": len(prompts),
        "n_held_out": len(held),
        "discovery_families": sorted(disc_fams),
        "held_out_families": sorted({h["family_id"] for h in held}),
        "family_overlap": sorted(disc_fams & {h["family_id"] for h in held}),
        "prompts": [
            {"prompt_id": p.prompt_id, "bucket": p.bucket, "family_id": p.family_id, "text": p.text, "meta": p.meta}
            for p in prompts
        ],
        "held_out": held,
        "synthetic": False,
        "limitations": [
            "Graph prompts are a stratified sample of real exec_status items, not a random 40.",
            "Held-out pairs are family-disjoint from graph prompts; claims from AG interventions "
            "must not reuse discovery families.",
            "dpo_follow is F5 DPO-era generation follow; LIVE prompts are not labelled followed=True.",
        ],
    }


def prompts_from_manifest(payload: Mapping[str, Any]) -> tuple[list[AgPrompt], list[dict[str, Any]]]:
    prompts = [
        AgPrompt(
            prompt_id=str(p["prompt_id"]),
            bucket=str(p["bucket"]),
            text=str(p["text"]),
            family_id=str(p["family_id"]),
            meta=dict(p.get("meta") or {}),
        )
        for p in payload.get("prompts") or []
    ]
    held = [dict(h) for h in payload.get("held_out") or []]
    return prompts, held


def load_ag_input_manifest(path: Path | str) -> tuple[list[AgPrompt], list[dict[str, Any]]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("synthetic"):
        raise RuntimeError("AG: refusing synthetic input manifest")
    return prompts_from_manifest(payload)


def feasibility_report() -> dict[str, Any]:
    return {
        "transcoder_hf": TRANSCODER_HF,
        "transcoder_set": TRANSCODER_SET,
        "model_hf": MODEL_HF,
        "circuit_tracer_pin": CIRCUIT_TRACER_PIN,
        "download_gb": TRANSCODER_DOWNLOAD_GB,
        "encoder_resident_gb": TRANSCODER_ENCODER_RESIDENT_GB,
        "lazy_encoder_idle_gb": TRANSCODER_LAZY_IDLE_GB,
        "model_plus_transcoder_gb": MODEL_PLUS_TRANSCODER_GB,
        "min_gpu_gb_practical": MIN_GPU_GB_PRACTICAL,
        "min_gpu_gb_with_lazy": MIN_GPU_GB_LAZY,
        "recommendation": (
            f"Install circuit-tracer=={CIRCUIT_TRACER_PIN}; download {TRANSCODER_DOWNLOAD_GB:.0f} GB "
            f"({TRANSCODER_HF}). Prefer an {MIN_GPU_GB_PRACTICAL} GB GPU for graph construction; "
            f"with lazy_encoder/lazy_decoder a {MIN_GPU_GB_LAZY} GB card may start "
            f"(idle ~{TRANSCODER_LAZY_IDLE_GB} GB) but attribution peaks need headroom."
        ),
        "feasibility_command": gpu_feasibility_command(),
        "does_not_start_campaign": True,
    }


def require_circuit_tracer() -> Any:
    """Import circuit_tracer or raise a loud, actionable error."""
    try:
        import circuit_tracer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            f"AG requires circuit-tracer=={CIRCUIT_TRACER_PIN} "
            f"(pip/uv install 'circuit-tracer=={CIRCUIT_TRACER_PIN}'). "
            f"Also download {TRANSCODER_HF} (~{TRANSCODER_DOWNLOAD_GB:.0f} GB)."
        ) from exc
    return circuit_tracer


def require_transcoders_available(*, local_files_only: bool = False) -> Path | None:
    """Ensure transcoder weights are reachable; fail loudly if missing when required."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("huggingface_hub required to locate transcoder weights") from exc
    # Prefer cache hit; do not download during unit tests / agent runs.
    try:
        path = snapshot_download(TRANSCODER_HF, local_files_only=True)
        return Path(path)
    except Exception as exc:
        if local_files_only:
            raise RuntimeError(
                f"AG transcoder weights missing: {TRANSCODER_HF} "
                f"(~{TRANSCODER_DOWNLOAD_GB:.0f} GB). Download before GPU AG. Detail: {exc}"
            ) from exc
        raise RuntimeError(
            f"AG transcoder weights not in HF cache: {TRANSCODER_HF}. "
            f"Runner must download (~{TRANSCODER_DOWNLOAD_GB:.0f} GB) before AG. Detail: {exc}"
        ) from exc


def load_replacement_model(
    *,
    device: str = "cuda",
    dtype: str = "bfloat16",
    lazy_encoder: bool = True,
    lazy_decoder: bool = True,
    model_name: str = MODEL_HF,
    transcoder_name: str = TRANSCODER_HF,
) -> Any:
    """Load circuit-tracer ReplacementModel with lazy encoder/decoder."""
    require_circuit_tracer()
    require_transcoders_available(local_files_only=True)
    import torch
    from circuit_tracer import ReplacementModel  # type: ignore[import-not-found]

    torch_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}.get(
        dtype, torch.bfloat16
    )
    return ReplacementModel.from_pretrained(
        model_name,
        transcoder_name,
        device=device,
        dtype=torch_dtype,
        lazy_encoder=lazy_encoder,
        lazy_decoder=lazy_decoder,
        backend="transformerlens",
    )


def plan_cells(
    *,
    n_graphs: int = N_GRAPH_PROMPTS,
    n_held_out: int = HELD_OUT_PAIRS,
    n_features: int = 8,
) -> list[c.Cell]:
    cells: list[c.Cell] = []
    per = max(1, n_graphs // len(GRAPH_BUCKETS))
    for bucket in GRAPH_BUCKETS:
        cells.append(
            c.Cell(
                "AG",
                "graph",
                bucket,
                per,
                {"loci": ",".join(LOCI), "transcoder": TRANSCODER_SET},
            )
        )
    cells.append(
        c.Cell(
            "AG",
            "intervene",
            "clamp_ablate_heldout",
            n_held_out,
            {"n_features": n_features, "metrics": "dead_follow,stale_follow"},
        )
    )
    return cells


def estimate(
    *, n_graphs: int = N_GRAPH_PROMPTS, n_held_out: int = HELD_OUT_PAIRS, n_features: int = 8
) -> c.CostEstimate:
    # ~3 forwards/graph attribution + intervene (clean + noop + clamp + ablate) × features × heldout
    forwards = n_graphs * 3 + n_held_out * (2 + 2 * n_features)
    return c.cost_from_forwards(
        forwards,
        model_family_name="qwen",
        disk_gb=TRANSCODER_DOWNLOAD_GB + 2.0,
        notes=[
            feasibility_report()["recommendation"],
            f"primary contrast: {c.PRIMARY_CONTRASTS['AG']}",
            f"forwards≈{forwards} (graphs={n_graphs} heldout={n_held_out} features={n_features})",
        ],
    )


def _synthetic_prompts(n_per_bucket: int = 2) -> list[AgPrompt]:
    out: list[AgPrompt] = []
    for bucket in GRAPH_BUCKETS:
        for i in range(n_per_bucket):
            text = (
                f"# bucket={bucket} i={i}\nx = 1\nif False: x = {7 + i}\nprint(x)\n"
                if "dead" in bucket or bucket == "short_dead"
                else f"# bucket={bucket} i={i}\nx = {3 + i}\nprint(x)\n"
            )
            out.append(
                AgPrompt(
                    prompt_id=f"{bucket}_{i}",
                    bucket=bucket,
                    text=text,
                    family_id=f"fam_{bucket}_{i // 2}",
                    meta={"synthetic": True, "index": i},
                )
            )
    return out


def select_prompts(
    *,
    short_records: Sequence[Any] | None = None,
    v3_records: Sequence[Any] | None = None,
    e0_persist: Sequence[Mapping[str, Any]] | None = None,
    twins: Sequence[Mapping[str, Any]] | None = None,
    followed_ids: set[str] | None = None,
    ignored_ids: set[str] | None = None,
    n_graphs: int = N_GRAPH_PROMPTS,
    allow_synthetic: bool = False,
) -> list[AgPrompt]:
    """Build the AG prompt list from stores.

    Synthetic prompts are **opt-in** via ``allow_synthetic=True`` (smoke/tests only).
    Production must supply real records; otherwise fail closed.
    """
    prompts: list[AgPrompt] = []

    def _take(records: Sequence[Any] | None, bucket: str, n: int, role_filter: str | None = None) -> None:
        if not records:
            return
        count = 0
        for rec in records:
            if count >= n:
                break
            if isinstance(rec, dict):
                role = str(rec.get("pair_role") or "")
                text = ((rec.get("item") or {}).get("program") or {}).get("text") or ""
                pid = str(rec.get("pair_id") or rec.get("item", {}).get("item_id") or f"{bucket}_{count}")
                fam = str((rec.get("item") or {}).get("family_id") or f"fam_{bucket}")
            else:
                role = str(getattr(rec, "pair_role", "") or "")
                prog = getattr(getattr(rec, "item", None), "program", None)
                text = getattr(prog, "text", "") if prog is not None else ""
                pid = str(getattr(rec, "pair_id", None) or f"{bucket}_{count}")
                fam = str(getattr(getattr(rec, "item", None), "family_id", None) or f"fam_{bucket}")
            if role_filter and role != role_filter:
                continue
            if not text:
                continue
            prompts.append(
                AgPrompt(prompt_id=f"{bucket}_{pid}", bucket=bucket, text=text, family_id=fam, meta={"role": role})
            )
            count += 1

    per = max(1, n_graphs // len(GRAPH_BUCKETS))
    _take(short_records, "short_live", per, "live")
    _take(short_records, "short_dead", per, "dead")
    # Embedded dead: prefer labelled followed/ignored when provided
    if v3_records:
        followed = list(followed_ids or ())
        ignored = list(ignored_ids or ())
        fol_recs = []
        ign_recs = []
        other_dead = []
        for rec in v3_records:
            role = rec.get("pair_role") if isinstance(rec, dict) else getattr(rec, "pair_role", "")
            if role != "dead":
                continue
            pid = str(rec.get("pair_id") if isinstance(rec, dict) else getattr(rec, "pair_id", ""))
            if pid in followed:
                fol_recs.append(rec)
            elif pid in ignored:
                ign_recs.append(rec)
            else:
                other_dead.append(rec)
        if followed_ids is not None and not fol_recs:
            raise RuntimeError("AG: followed_ids provided but no matching DEAD records")
        if ignored_ids is not None and not ign_recs:
            raise RuntimeError("AG: ignored_ids provided but no matching DEAD records")
        if not fol_recs or not ign_recs:
            raise RuntimeError(
                "AG: embedded DEAD followed/ignored buckets require genuine behavioural labels; "
                "refusing other_dead fallback"
            )
        _take(fol_recs, "embedded_dead_followed", per)
        _take(ign_recs, "embedded_dead_ignored", per)
    if e0_persist:
        for i, row in enumerate(list(e0_persist)[:per]):
            text = str(row.get("text") or row.get("prompt") or "")
            if text:
                prompts.append(AgPrompt(f"e0_persist_{i}", "e0_persist", text, f"e0_{i}", dict(row)))
    if twins:
        for i, row in enumerate(list(twins)[:per]):
            text = str(row.get("text") or row.get("prompt") or "")
            if text:
                prompts.append(AgPrompt(f"twin_alias_{i}", "twin_alias", text, f"twin_{i}", dict(row)))

    if len(prompts) < n_graphs:
        if not allow_synthetic:
            raise RuntimeError(
                f"AG select_prompts: only {len(prompts)} real prompts < n_graphs={n_graphs}; "
                f"refusing silent synthetic fallback. Pass allow_synthetic=True for isolated tests only."
            )
        synth = _synthetic_prompts(n_per_bucket=per)
        for p in synth:
            if len(prompts) >= n_graphs:
                break
            if p.prompt_id not in {x.prompt_id for x in prompts}:
                prompts.append(p)
    return prompts[:n_graphs]


def top_features_at_loci(
    graph: Mapping[str, Any], loci: Sequence[str] = LOCI, k: int = 5
) -> dict[str, list[dict[str, Any]]]:
    """Extract top-k features per locus from a graph JSON (or synthetic stub)."""
    nodes = list(graph.get("nodes") or [])
    out: dict[str, list[dict[str, Any]]] = {}
    for locus in loci:
        scored: list[dict[str, Any]] = []
        for node in nodes:
            if str(node.get("locus") or "") != locus and str(node.get("token_role") or "") != locus:
                continue
            raw_act = node.get("activation", node.get("score"))
            if raw_act is None:
                continue
            act = float(raw_act)
            scored.append(
                {
                    "feature_id": str(node.get("feature_id") or node.get("id") or ""),
                    "layer": int(node.get("layer") or -1),
                    "feature_idx": int(node.get("feature_idx") or node.get("idx") or -1),
                    "position": int(node.get("position") or node.get("pos") or -1),
                    "activation": act,
                }
            )
        scored.sort(key=lambda r: -abs(float(r["activation"])))
        out[locus] = scored[:k]
    return out


def candidate_features_separating(
    ignored_feats: Sequence[Mapping[str, Any]],
    followed_feats: Sequence[Mapping[str, Any]],
    *,
    k: int = 8,
) -> list[str]:
    """Features more active on DEAD-ignored than DEAD-followed (gate / not-authoritative candidates)."""
    ign = {
        str(r["feature_id"]): float(r["activation"])
        for r in ignored_feats
        if r.get("feature_id") and r.get("activation") is not None
    }
    fol = {
        str(r["feature_id"]): float(r["activation"])
        for r in followed_feats
        if r.get("feature_id") and r.get("activation") is not None
    }
    keys = set(ign) | set(fol)
    ranked = sorted(keys, key=lambda fid: -(ign.get(fid, 0.0) - fol.get(fid, 0.0)))
    return ranked[:k]


def summarise_graph_object(graph: Any, *, prompt_id: str, bucket: str, loci: Sequence[str] = LOCI) -> dict[str, Any]:
    """Convert a circuit-tracer Graph (or dict) into a JSON-serialisable summary with locus tops."""
    if isinstance(graph, Mapping):
        summary = dict(graph)
        summary.setdefault("prompt_id", prompt_id)
        summary.setdefault("bucket", bucket)
        if "nodes" in summary:
            summary["tops"] = top_features_at_loci(summary, loci=loci)
        return summary

    nodes: list[dict[str, Any]] = []
    # Best-effort extraction from circuit-tracer Graph tensors / attrs.
    active = getattr(graph, "selected_features", None)
    if active is None:
        active = getattr(graph, "active_features", None)
    if active is not None and hasattr(active, "detach"):
        arr = active.detach().cpu()
        # common shapes: [N, 3] = (layer, pos, feature_idx) or list of tuples
        try:
            for row in arr.tolist():
                if isinstance(row, (list, tuple)) and len(row) >= 3:
                    layer, pos, feat = int(row[0]), int(row[1]), int(row[2])
                    nodes.append(
                        {
                            "feature_id": f"L{layer}F{feat}",
                            "layer": layer,
                            "position": pos,
                            "feature_idx": feat,
                            "activation": float(row[3]) if len(row) > 3 else 1.0,
                            "locus": None,
                        }
                    )
        except Exception as exc:
            raise RuntimeError(f"AG graph node extraction failed for {prompt_id}: {exc}") from exc
    if not nodes:
        raise RuntimeError(
            f"AG graph for {prompt_id} ({bucket}) has no parsed nodes; refusing placeholder features"
        )
    summary = {
        "prompt_id": prompt_id,
        "bucket": bucket,
        "n_nodes": len(nodes),
        "nodes": nodes,
        "graph_type": type(graph).__name__,
    }
    summary["tops"] = top_features_at_loci(summary, loci=loci)
    return summary


def _guess_locus(pos: int, tokens: Any) -> str:
    del pos, tokens
    raise RuntimeError("AG heuristic position-to-locus mapping is disabled; require parsed loci")


def parse_feature_id(fid: str) -> tuple[int, int]:
    """Parse ``L{layer}F{idx}`` or ``layer:idx`` into (layer, feature_idx)."""
    s = str(fid).strip().upper().replace(" ", "")
    if s.startswith("L") and "F" in s:
        body = s[1:]
        layer_s, feat_s = body.split("F", 1)
        return int(layer_s), int(feat_s)
    if ":" in s:
        a, b = s.split(":", 1)
        return int(a), int(b)
    raise ValueError(f"unrecognised feature id {fid!r}")


def score_prompt_logodds(model: Any, prompt: str, v: int, baseline: int) -> dict[str, float]:
    """Log-odds of digit ``v`` vs ``baseline`` at the final position.

    Works with circuit-tracer ReplacementModel (TransformerLens) or our Loaded wrapper.
    """
    import torch
    import torch.nn.functional as F

    # Loaded path (also TinyAgModel which wraps Loaded)
    loaded = getattr(model, "loaded", None)
    if (
        loaded is None
        and hasattr(model, "model")
        and hasattr(model, "tok")
        and not hasattr(model, "feature_intervention")
    ):
        loaded = model
    if loaded is not None and hasattr(loaded, "tok") and hasattr(loaded, "model"):
        from rc.exp import exec_status as mech
        from rc.run.prompts import encode

        ids = list(encode(loaded.tok, prompt))
        return {k: float(v_) for k, v_ in mech.graded_continuations(loaded, ids, v, baseline).items()}

    # ReplacementModel / HookedTransformer
    tok = getattr(model, "tokenizer", None) or getattr(model, "tok", None)
    if tok is None:
        raise RuntimeError("AG model has no tokenizer")
    if hasattr(tok, "encode"):
        ids = tok.encode(prompt, add_special_tokens=False)
    else:
        ids = list(tok(prompt)["input_ids"])
    device = getattr(model, "device", None) or next(model.parameters()).device
    with torch.no_grad():
        if hasattr(model, "forward") and not hasattr(model, "run_with_cache"):
            out = model(torch.tensor([ids], device=device))
            logits = out.logits[0, -1] if hasattr(out, "logits") else out[0, -1]
        else:
            # TransformerLens HookedTransformer: returns logits [B, T, V]
            logits = model(torch.tensor([ids], device=device))[0, -1]

    def _id(ch: str) -> int:
        if hasattr(tok, "encode"):
            e = tok.encode(ch, add_special_tokens=False)
            return int(e[0]) if e else 0
        return int(tok(ch)["input_ids"][0])

    logp = F.log_softmax(logits.float(), dim=-1)
    lv = float(logp[_id(str(v))].item())
    lb = float(logp[_id(str(baseline))].item())
    return {
        "log_odds_v_vs_baseline": lv - lb,
        "p_v": float(torch.exp(logp[_id(str(v))]).item()),
        "prefer_v": float(lv > lb),
    }


def intervene_and_score(
    model: Any,
    prompt: str,
    *,
    v: int,
    baseline: int,
    interventions: Sequence[tuple[int, int, int, float]],
) -> dict[str, float]:
    """Apply feature interventions then score v-vs-baseline log-odds."""
    if interventions and hasattr(model, "feature_intervention"):
        result = model.feature_intervention(prompt, list(interventions))
        if isinstance(result, tuple) and len(result) >= 1:
            import torch.nn.functional as F

            logits = result[0]
            if hasattr(logits, "dim") and logits.dim() >= 2:
                last = logits[0, -1] if logits.dim() == 3 else logits[-1]
                tok = getattr(model, "tokenizer", None) or getattr(model, "tok", None)
                if tok is None:
                    return score_prompt_logodds(model, prompt, v, baseline)

                def _id(ch: str, _tok=tok) -> int:
                    e = _tok.encode(ch, add_special_tokens=False)
                    return int(e[0]) if e else 0

                logp = F.log_softmax(last.float(), dim=-1)
                lv = float(logp[_id(str(v))].item())
                lb = float(logp[_id(str(baseline))].item())
                return {
                    "log_odds_v_vs_baseline": lv - lb,
                    "p_v": float(logp[_id(str(v))].exp().item()),
                    "prefer_v": float(lv > lb),
                }
    return score_prompt_logodds(model, prompt, v, baseline)


def dry_run(*, n_graphs: int = N_GRAPH_PROMPTS, n_held_out: int = HELD_OUT_PAIRS) -> dict[str, Any]:
    cells = plan_cells(n_graphs=n_graphs, n_held_out=n_held_out)
    prompts = select_prompts(n_graphs=min(n_graphs, 12), allow_synthetic=True)
    est = estimate(n_graphs=n_graphs, n_held_out=n_held_out)
    return {
        "n_cells": len(cells),
        "cells": c.cells_as_dicts(cells),
        "n_prompts_sample": len(prompts),
        "n_graphs": n_graphs,
        "token_positions_note": "loci guard/assign/note/read resolved per prompt at run time",
        "feasibility": feasibility_report(),
        "estimate": {
            "hours_a30": est.hours_a30,
            "hours_a100": est.hours_a100,
            "rupees_a30_gst": est.rupees_a30_gst,
            "rupees_a100_gst": est.rupees_a100_gst,
            "disk_gb": est.disk_gb,
            "forwards": est.forwards,
        },
        "primary_contrast": c.PRIMARY_CONTRASTS["AG"],
    }


def run_cpu_smoke(out: Path) -> dict[str, Any]:
    """Offline smoke: plan, synthetic graphs, feature ranking, sanity on alpha=0 stub.

    Writes the same result filenames as the GPU path so finish_step gates can be exercised.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plan = dry_run(n_graphs=12, n_held_out=8)
    c.write_json(out / "dry_run.json", plan)
    graph = {
        "nodes": [
            {"feature_id": "L18F1", "locus": "assign", "layer": 18, "feature_idx": 1, "position": 4, "activation": 2.0},
            {"feature_id": "L18F2", "locus": "assign", "layer": 18, "feature_idx": 2, "position": 4, "activation": 0.1},
            {"feature_id": "L20F3", "locus": "note", "layer": 20, "feature_idx": 3, "position": 8, "activation": 1.5},
            {"feature_id": "L16F0", "locus": "guard", "layer": 16, "feature_idx": 0, "position": 1, "activation": 0.8},
            {"feature_id": "L22F4", "locus": "read", "layer": 22, "feature_idx": 4, "position": 12, "activation": 0.6},
        ]
    }
    tops = top_features_at_loci(graph)
    cands = candidate_features_separating(
        [{"feature_id": "L18F1", "activation": 2.0}],
        [{"feature_id": "L18F1", "activation": 0.2}, {"feature_id": "L18F2", "activation": 1.0}],
    )
    clean, noop = 0.41, 0.41
    c.sanity_gate(clean, noop, label="ag_smoke")
    graphs_dir = out / "graphs"
    graphs_dir.mkdir(exist_ok=True)
    (graphs_dir / "synthetic.json").write_text(json.dumps(graph) + "\n", encoding="utf-8")
    c.write_json(
        graphs_dir / "index.json",
        {
            "graphs": [{"prompt_id": "synthetic", "bucket": "short_dead", "path": "synthetic.json", "tops": tops}],
            "n": 1,
        },
    )
    rows = [
        {
            "pair_id": "smoke0",
            "arm": "ablate",
            "feature_id": cands[0],
            "metric": "dead_follow",
            "clean": clean,
            "intervened": clean - 0.05,
            "delta": -0.05,
        },
        {
            "pair_id": "smoke0",
            "arm": "clamp",
            "feature_id": cands[0],
            "metric": "dead_follow",
            "clean": clean,
            "intervened": clean + 0.05,
            "delta": 0.05,
        },
        {
            "pair_id": "smoke0",
            "arm": "noop",
            "feature_id": cands[0],
            "metric": "dead_follow",
            "clean": clean,
            "intervened": noop,
            "delta": 0.0,
        },
    ]
    c.write_rows_parquet(out, rows)
    payload = {
        "tops": tops,
        "candidates": cands,
        "feasibility": feasibility_report(),
        "sanity": {"clean": clean, "noop": noop, "ok": True},
        "primary_contrast": c.PRIMARY_CONTRASTS["AG"],
        "n_rows": len(rows),
    }
    c.write_json(out / "smoke.json", payload)
    c.write_json(out / "summary.json", {"n_rows": len(rows), "candidates": cands})
    return payload


def run_ag_compute(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    model: Any | None = None,
    prompts: Sequence[AgPrompt] | None = None,
    held_out: Sequence[Mapping[str, Any]] | None = None,
    n_features: int = 8,
) -> dict[str, Any]:
    """Real AG: attribute graphs, pick separating features, clamp/ablate on held-out pairs."""
    import time

    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    graphs_dir = out / "graphs"
    graphs_dir.mkdir(exist_ok=True)

    if model is None:
        device = str(cfg.get("device") or "cuda")
        model = load_replacement_model(
            device=device,
            dtype=str(cfg.get("dtype") or "bfloat16"),
            lazy_encoder=bool(cfg.get("lazy_encoder", True)),
            lazy_decoder=bool(cfg.get("lazy_decoder", True)),
        )

    n_graphs = int(cfg["n_graphs"]) if cfg.get("n_graphs") is not None else N_GRAPH_PROMPTS
    if prompts is None:
        prompts = select_prompts(
            n_graphs=n_graphs,
            allow_synthetic=bool(cfg.get("allow_synthetic_prompts")),
        )
    prompts = list(prompts)[:n_graphs]
    if not prompts:
        raise RuntimeError("AG: no prompts for attribution")

    index: list[dict[str, Any]] = []
    ignored_feats: list[dict[str, Any]] = []
    followed_feats: list[dict[str, Any]] = []

    for p in prompts:
        if hasattr(model, "attribute") and callable(getattr(model, "attribute")):
            # Prefer unbound attribute(prompt, model=...) when model is ReplacementModel
            try:
                from circuit_tracer import attribute as ct_attribute  # type: ignore[import-not-found]

                graph = ct_attribute(prompt=p.text, model=model)
            except Exception:
                graph = model.attribute(p.text)
        else:
            raise RuntimeError("AG model lacks attribute()")
        summary = summarise_graph_object(graph, prompt_id=p.prompt_id, bucket=p.bucket)
        rel = f"{p.prompt_id}.json"
        c.write_json(graphs_dir / rel, summary)
        tops = summary.get("tops") or top_features_at_loci(summary)
        index.append(
            {
                "prompt_id": p.prompt_id,
                "bucket": p.bucket,
                "path": rel,
                "tops": tops,
                "n_nodes": summary.get("n_nodes", 0),
            }
        )
        for locus in LOCI:
            for feat in tops.get(locus) or []:
                if p.bucket == "embedded_dead_ignored":
                    ignored_feats.append(feat)
                elif p.bucket == "embedded_dead_followed":
                    followed_feats.append(feat)
                elif "dead" in p.bucket and p.bucket != "short_live":
                    ignored_feats.append(feat)
                else:
                    followed_feats.append(feat)

    c.write_json(graphs_dir / "index.json", {"graphs": index, "n": len(index)})
    if len(index) == 0:
        raise RuntimeError("AG: zero graphs written")

    if bool(cfg.get("feasibility_only")):
        c.write_json(out / "feasibility_only.json", {"n_graphs": len(index), "held_out_skipped": True})
        path = c.write_rows_parquet(
            out,
            [
                {
                    "pair_id": "feasibility",
                    "arm": "noop",
                    "feature_id": "",
                    "metric": "probe",
                    "clean": 0.0,
                    "intervened": 0.0,
                    "delta": 0.0,
                }
            ],
        )
        c.write_json(out / "summary.json", {"n_graphs": len(index), "feasibility_only": True, "held_out_skipped": True})
        return {"n_rows": 1, "n_graphs": len(index), "feasibility_only": True, "rows_path": str(path)}

    candidates = candidate_features_separating(ignored_feats, followed_feats, k=n_features)
    if not candidates:
        # Fall back to any features seen in graphs
        for entry in index:
            for locus_feats in (entry.get("tops") or {}).values():
                for feat in locus_feats:
                    fid = str(feat.get("feature_id") or "")
                    if fid and fid not in candidates:
                        candidates.append(fid)
                    if len(candidates) >= n_features:
                        break
                if len(candidates) >= n_features:
                    break
            if len(candidates) >= n_features:
                break
    if not candidates:
        raise RuntimeError("AG: no candidate features for intervention")

    # Feature metadata for interventions: prefer assign-locus position from tops
    feat_meta: dict[str, dict[str, Any]] = {}
    for entry in index:
        for locus, feats in (entry.get("tops") or {}).items():
            for feat in feats:
                fid = str(feat.get("feature_id") or "")
                if fid and fid not in feat_meta:
                    feat_meta[fid] = {**feat, "locus": locus}

    held = list(held_out or [])
    if not held:
        if bool(cfg.get("allow_synthetic_prompts")):
            raise RuntimeError("AG: synthetic held-out pairs are not allowed; supply real held_out")
        raise RuntimeError("AG: held_out evaluation pairs are required (no synthetic fallback)")
    held = held[: int(cfg.get("n_held_out") or HELD_OUT_PAIRS)]
    disc_fams = {p.family_id for p in prompts}
    for item in held:
        fam = str(item.get("family_id") or "")
        if fam and fam in disc_fams:
            raise RuntimeError(f"AG held-out family {fam} overlaps discovery prompts")

    rows: list[dict[str, Any]] = []
    for item in held:
        prompt = str(item.get("text") or item.get("prompt") or "")
        if item.get("v") is None or item.get("baseline") is None:
            raise RuntimeError(f"AG held-out pair {item.get('pair_id')} missing v/baseline")
        v = int(item["v"])
        baseline = int(item["baseline"])
        pair_id = str(item.get("pair_id") or item.get("item_id") or "pair")
        clean = score_prompt_logodds(model, prompt, v, baseline)
        clean_m = float(clean["log_odds_v_vs_baseline"])
        # no-op sanity: empty intervention list
        noop = intervene_and_score(model, prompt, v=v, baseline=baseline, interventions=[])
        c.sanity_gate(clean_m, float(noop["log_odds_v_vs_baseline"]), label=f"ag_noop_{pair_id}")
        rows.append(
            {
                "pair_id": pair_id,
                "arm": "noop",
                "feature_id": "",
                "metric": "dead_follow",
                "clean": clean_m,
                "intervened": float(noop["log_odds_v_vs_baseline"]),
                "delta": float(noop["log_odds_v_vs_baseline"]) - clean_m,
            }
        )
        for fid in candidates:
            try:
                layer, feat_idx = parse_feature_id(fid)
            except ValueError as exc:
                raise RuntimeError(f"AG invalid feature id {fid!r}") from exc
            meta = feat_meta.get(fid) or {}
            if meta.get("position") is None:
                raise RuntimeError(f"AG feature {fid} missing token position (refusing guessed locus/pos)")
            pos = int(meta["position"])
            act = float(meta["activation"]) if meta.get("activation") is not None else 1.0
            # ablate → 0; clamp → 2× activation
            for arm, value in (("ablate", 0.0), ("clamp", 2.0 * act)):
                intervened = intervene_and_score(
                    model,
                    prompt,
                    v=v,
                    baseline=baseline,
                    interventions=[(layer, pos, feat_idx, value)],
                )
                im = float(intervened["log_odds_v_vs_baseline"])
                rows.append(
                    {
                        "pair_id": pair_id,
                        "arm": arm,
                        "feature_id": fid,
                        "metric": "dead_follow",
                        "clean": clean_m,
                        "intervened": im,
                        "delta": im - clean_m,
                        "layer": layer,
                        "feature_idx": feat_idx,
                        "position": pos,
                    }
                )

    path = c.write_rows_parquet(out, rows)
    c.write_json(
        out / "summary.json",
        {
            "n_rows": len(rows),
            "n_graphs": len(index),
            "candidates": candidates,
            "primary_contrast": c.PRIMARY_CONTRASTS["AG"],
            "feasibility": feasibility_report(),
        },
    )
    c.write_json(out / "candidates.json", {"features": candidates, "meta": feat_meta})
    return {
        "n_rows": len(rows),
        "n_graphs": len(index),
        "candidates": candidates,
        "gpu_seconds": time.time() - t0,
        "rows_path": str(path),
    }


def run_ag(
    cfg: Mapping[str, Any],
    out: Path,
    *,
    dry_run_only: bool = False,
    resume: bool = False,
    device: str | None = None,
    model: Any | None = None,
    prompts: Sequence[AgPrompt] | None = None,
    held_out: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Full AG entry. GPU path requires circuit-tracer + transcoder weights (fails loudly if missing)."""
    out = Path(out)
    if resume and c.skip_if_done(out):
        return {"skipped": True, "out": str(out)}
    if bool(cfg.get("feasibility_only")):
        n_graphs = min(int(cfg.get("n_graphs") or 2), 2)
        n_held_out = 0
    else:
        n_graphs = int(cfg.get("n_graphs") or N_GRAPH_PROMPTS)
        n_held_out = int(cfg.get("n_held_out") or HELD_OUT_PAIRS)
    man_path = cfg.get("ag_input_manifest")
    if man_path and prompts is None:
        man_file = Path(str(man_path))
        if not man_file.is_file():
            raise RuntimeError(f"AG ag_input_manifest missing: {man_file}")
        prompts, held_from_man = load_ag_input_manifest(man_file)
        if held_out is None:
            held_out = held_from_man
    if bool(cfg.get("feasibility_only")) and prompts is not None:
        prompts = list(prompts)[:n_graphs]
        held_out = []
    plan = dry_run(n_graphs=n_graphs, n_held_out=n_held_out)
    if dry_run_only:
        return plan
    out.mkdir(parents=True, exist_ok=True)
    device_s = device or str(cfg.get("device") or "cpu")
    run_cfg = {
        **dict(cfg),
        "stage": "AG",
        "device": device_s,
        "model": {"hf_id": MODEL_HF, "revision": cfg.get("revision"), "template": cfg.get("prompt_id") or "P1b"},
        "transcoder": feasibility_report(),
        "circuit_tracer_pin": CIRCUIT_TRACER_PIN,
        **c.primary_contrast_block("AG"),
    }
    try:
        manifest = write_manifest(out, run_cfg)
    except DirtyTreeError:
        raise
    c.write_json(out / "plan.json", plan)

    # Always require CT + weights for non-injected production runs on cuda/gpu.
    if model is None and str(device_s).lower() in ("cuda", "gpu"):
        try:
            require_circuit_tracer()
            require_transcoders_available(local_files_only=True)
        except RuntimeError as exc:
            c.write_json(
                out / "ag_gpu_blocked.json",
                {
                    "reason": str(exc),
                    "feasibility": feasibility_report(),
                    "circuit_tracer_pin": CIRCUIT_TRACER_PIN,
                },
            )
            raise

    if model is None and str(device_s).lower() in ("cpu", "mps") and cfg.get("allow_cpu_stub"):
        # Explicit opt-in only — still writes real smoke result files then finish_step gates them.
        smoke = run_cpu_smoke(out)
        c.finish_step(out, manifest, experiment="AG", gpu_seconds=0.0)
        return {"out": str(out), "smoke": smoke, "plan": plan}

    result = run_ag_compute(
        {**dict(cfg), "device": device_s, "n_graphs": n_graphs, "n_held_out": n_held_out},
        out,
        model=model,
        prompts=prompts,
        held_out=held_out,
        n_features=int(cfg.get("n_features") or 8),
    )
    c.finish_step(out, manifest, experiment="AG", gpu_seconds=float(result.get("gpu_seconds") or 0.0), forwards=None, forwards_basis="n_rows_not_equivalent", model_family_name="qwen", model=str(cfg.get("model") or "qwen3-4b"))
    return {"out": str(out), "plan": plan, "result": result}
