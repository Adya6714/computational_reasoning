"""AG: attribution graphs (circuit-tracer + Qwen3-4B transcoders) and feature interventions.

Graphs for short LIVE/DEAD, embedded DEAD-followed/ignored, E0 PERSIST notes, twin aliasing.
Feature clamp/ablate on candidates that separate DEAD-ignored from DEAD-followed; measure
dead-follow and stale following on held-out pairs.

F5 ``dpo_follow`` labels are **cross-model stratification labels** from historical Olmo Think
DPO-era generation follow. They select which exec_status pairs enter AG buckets / held-out;
they are **not** observed Qwen3-4B behavioural measurements. Interventions run on Qwen3-4B.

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
# Program.lines tags that realise each AG semantic locus (exec_status layout).
LOCUS_LINE_CANDIDATES: dict[str, tuple[str, ...]] = {
    "guard": ("condition", "guard"),
    "assign": ("assign",),
    "note": ("note_1", "note", "note_0"),
    "read": ("read",),
}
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


def _as_int(value: Any, *, field: str) -> int:
    """Convert to int while preserving valid zero (never ``x or -1``)."""
    if value is None:
        raise ValueError(f"missing {field}")
    return int(value)


def _program_lines_from_rec(rec: Any) -> dict[str, int] | None:
    if isinstance(rec, dict):
        prog = (rec.get("item") or {}).get("program") or rec.get("program") or {}
        raw = prog.get("lines") if isinstance(prog, dict) else getattr(prog, "lines", None)
    else:
        prog = getattr(rec, "program", None) or getattr(getattr(rec, "item", None), "program", None)
        raw = getattr(prog, "lines", None) if prog is not None else None
        if raw is None and isinstance(prog, dict):
            raw = prog.get("lines")
    if not raw:
        return None
    return {str(k): int(v) for k, v in dict(raw).items()}


def locus_line_tags(lines: Mapping[str, int]) -> dict[str, str]:
    """Map AG locus name → concrete ``program.lines`` tag present on this program."""
    out: dict[str, str] = {}
    for locus, cands in LOCUS_LINE_CANDIDATES.items():
        for tag in cands:
            if tag in lines:
                out[locus] = tag
                break
        if locus == "note" and locus not in out:
            for key in sorted(lines):
                if key.startswith("note"):
                    out[locus] = key
                    break
    return out


def prepare_ag_input(
    tok: Any,
    program_text: str,
    *,
    prompt_id: str = "P1b",
    model: Any | None = None,
) -> dict[str, Any]:
    """Render + tokenize once for attribution, locus mapping, scoring, and intervention.

    Returns the exact rendered string and token ids used as model input. Detects BOS
    prepending via ``model.ensure_tokenized`` when available (circuit-tracer ReplacementModel).
    """
    from rc.run.prompts import encode, render

    rendered = render(tok, program_text, prompt_id=prompt_id)
    ids = list(encode(tok, rendered))
    bos_offset = 0
    model_ids: list[int] | None = None
    if model is not None and hasattr(model, "ensure_tokenized"):
        te = model.ensure_tokenized(rendered)
        if hasattr(te, "detach"):
            te = te.detach().cpu()
        if hasattr(te, "tolist"):
            flat = te.tolist()
            model_ids = flat[0] if flat and isinstance(flat[0], list) else list(flat)
        else:
            model_ids = [int(x) for x in te]
        if model_ids is not None and len(model_ids) == len(ids) + 1 and model_ids[1:] == ids:
            bos_offset = 1
        elif model_ids is not None and model_ids != ids:
            raise RuntimeError(
                "AG prepare_ag_input: model.ensure_tokenized ids disagree with render/encode "
                f"(len_model={len(model_ids)} len_encode={len(ids)} bos_candidate="
                f"{len(model_ids) == len(ids) + 1})"
            )
    final_ids = ([model_ids[0]] + ids) if bos_offset and model_ids else list(ids)
    return {
        "program_text": program_text,
        "rendered": rendered,
        "ids": final_ids,
        "ids_no_bos": ids,
        "bos_offset": bos_offset,
        "prompt_id": prompt_id,
    }


def resolve_locus_token_sets(
    tok: Any,
    program_text: str,
    lines: Mapping[str, int],
    *,
    prompt_id: str = "P1b",
    bos_offset: int = 0,
    model: Any | None = None,
) -> dict[str, set[int]]:
    """Token-index sets for each semantic locus in the *actual model input* sequence."""
    from rc.gen.exec_status import line_token_indices
    from rc.gen.schema import Program

    prepared = prepare_ag_input(tok, program_text, prompt_id=prompt_id, model=model)
    off = int(prepared["bos_offset"] if model is not None else bos_offset)
    prog = Program(text=program_text, lines=dict(lines), query_expr="x", answer=0)
    tags = locus_line_tags(lines)
    out: dict[str, set[int]] = {}
    for locus, tag in tags.items():
        idxs = line_token_indices(tok, prog, int(lines[tag]), prompt_id=prompt_id)
        out[locus] = {int(i) + off for i in idxs}
    # Sanity: locus indices must lie in the prepared id sequence.
    n = len(prepared["ids"])
    for locus, span in out.items():
        bad = [i for i in span if not (0 <= i < n)]
        if bad:
            raise RuntimeError(f"AG locus {locus!r} positions {bad[:4]} outside model input length {n}")
    return out


def locus_for_position(pos: int, locus_sets: Mapping[str, set[int]]) -> str | None:
    p = int(pos)
    for locus in LOCI:
        span = locus_sets.get(locus)
        if span is not None and p in span:
            return locus
    return None


def resolve_intervention_position(
    tok: Any,
    item: Mapping[str, Any],
    *,
    preferred_locus: str = "assign",
    prompt_id: str = "P1b",
    model: Any | None = None,
) -> tuple[int, str]:
    """Independently resolve an intervention token position for one held-out prompt.

    Does **not** silently substitute another locus when ``preferred_locus`` is missing.
    """
    text = str(item.get("text") or item.get("prompt") or "")
    lines = item.get("lines")
    if lines is None and isinstance(item.get("program"), Mapping):
        lines = (item.get("program") or {}).get("lines")
    if not text or not lines:
        raise RuntimeError(f"AG held-out {item.get('pair_id')!r} missing text/lines for independent locus resolution")
    sets = resolve_locus_token_sets(tok, text, dict(lines), prompt_id=prompt_id, model=model)
    span = sets.get(preferred_locus) or set()
    if not isinstance(span, set) or not span:
        raise RuntimeError(
            f"AG held-out {item.get('pair_id')!r}: intended locus {preferred_locus!r} "
            f"has no token span (refusing silent locus substitution); available="
            f"{[L for L in LOCI if sets.get(L)]}"
        )
    return sorted(span)[0], preferred_locus


def select_feasibility_prompts(
    prompts: Sequence[AgPrompt],
) -> list[AgPrompt]:
    """Deterministic feasibility discovery set from a production (or test) prompt list.

    Selects exactly one ``embedded_dead_followed`` and one ``embedded_dead_ignored``
    with distinct families, preferring earlier manifest order.
    """
    followed = [p for p in prompts if p.bucket == "embedded_dead_followed"]
    ignored = [p for p in prompts if p.bucket == "embedded_dead_ignored"]
    if not followed or not ignored:
        raise RuntimeError(
            "AG feasibility selection requires both embedded_dead_followed and "
            f"embedded_dead_ignored in the prompt list (followed={len(followed)} "
            f"ignored={len(ignored)})"
        )
    for f in followed:
        for g in ignored:
            if str(f.family_id) != str(g.family_id):
                # Stable order: ignored then followed (contrast groups explicit).
                return [g, f]
    raise RuntimeError(
        "AG feasibility selection: no distinct-family pair across embedded_dead_followed vs embedded_dead_ignored"
    )


def select_feasibility_held_out(
    held_out: Sequence[Mapping[str, Any]],
    discovery: Sequence[AgPrompt],
) -> list[dict[str, Any]]:
    """One family-disjoint held-out fixture with lines for locus-resolved intervention."""
    disc_fams = {str(p.family_id) for p in discovery}
    for h in held_out:
        fam = str(h.get("family_id") or "")
        if fam and fam in disc_fams:
            continue
        if not h.get("lines"):
            continue
        if h.get("v") is None or h.get("baseline") is None:
            continue
        return [dict(h)]
    raise RuntimeError("AG feasibility: no family-disjoint held-out row with lines/v/baseline")


def assert_discovery_heldout_disjoint(
    prompts: Sequence[AgPrompt] | Sequence[Mapping[str, Any]],
    held_out: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Verify family (and item_id when present) disjointness between discovery and held-out."""
    disc_fams: set[str] = set()
    disc_items: set[str] = set()
    for p in prompts:
        if isinstance(p, AgPrompt):
            disc_fams.add(str(p.family_id))
            iid = str((p.meta or {}).get("item_id") or "")
        else:
            disc_fams.add(str(p.get("family_id") or ""))
            iid = str((p.get("meta") or {}).get("item_id") or p.get("item_id") or "")
        if iid:
            disc_items.add(iid)
    held_fams = {str(h.get("family_id") or "") for h in held_out if h.get("family_id")}
    held_items = {str(h.get("item_id") or "") for h in held_out if h.get("item_id")}
    fam_overlap = sorted(disc_fams & held_fams - {""})
    item_overlap = sorted(disc_items & held_items - {""})
    if fam_overlap:
        raise RuntimeError(f"AG discovery/held-out family overlap: {fam_overlap[:8]}")
    if item_overlap:
        raise RuntimeError(f"AG discovery/held-out item_id overlap: {item_overlap[:8]}")
    return {
        "n_discovery_families": len(disc_fams),
        "n_held_out_families": len(held_fams),
        "n_discovery_items": len(disc_items),
        "n_held_out_items": len(held_items),
        "family_overlap": fam_overlap,
        "item_overlap": item_overlap,
    }


def circuit_tracer_api_contract() -> dict[str, Any]:
    """Documented circuit-tracer==CIRCUIT_TRACER_PIN surface (verified against v0.5.5 source)."""
    installed = False
    version = None
    try:
        import circuit_tracer  # type: ignore[import-not-found]

        installed = True
        version = getattr(circuit_tracer, "__version__", None)
    except ImportError:
        pass
    return {
        "pin": CIRCUIT_TRACER_PIN,
        "installed": installed,
        "installed_version": version,
        "attribute": "circuit_tracer.attribute(prompt, model, **kwargs) -> Graph",
        "graph_fields": (
            "active_features [N,3]=(layer,pos,feature_idx)",
            "selected_features = indices into active_features",
            "activation_values = activations for selected features",
        ),
        "intervention_tuple": "(layer, position, feature_idx, value)",
        "feature_intervention": "model.feature_intervention(prompt, interventions) -> (logits, activations)",
        "from_pretrained": (
            "ReplacementModel.from_pretrained(model_name, transcoder_set, "
            "device=..., dtype=..., lazy_encoder=..., lazy_decoder=..., backend='transformerlens')"
        ),
        "transcoder_release": TRANSCODER_HF,
        "transcoder_set_alias": TRANSCODER_SET,
        "model_hf": MODEL_HF,
        "verified_against": "https://github.com/safety-research/circuit-tracer/tree/v0.5.5",
        "gpu_only_uncertainties": [
            "Peak VRAM during attribute() with Qwen3-4B + transcoders-hp not measured on this machine",
            "Lazy encoder/decoder OOM behaviour under long exec_status prompts is GPU-only",
            "Whether Qwen3-4B digit tokenization matches TinyAgModel intervention sensitivity",
        ],
    }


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
    """Print-only install/VRAM recipe plus a 1–2 graph probe. Does not start the campaign.

    Feasibility run must exercise graph extraction, semantic locus mapping, candidate
    selection, and at least one ablate+clamp (not graphs-only).
    """
    return (
        "set -euo pipefail\n"
        "# CPU manifest (real stores, no GPU, no campaign):\n"
        "#   F5_TRAJECTORIES=... uv run rc phase1 ag --prepare-manifest "
        "--config configs/campaigns/phase1_qwen.yaml --out store/ag\n"
        f"uv pip install 'circuit-tracer=={CIRCUIT_TRACER_PIN}'\n"
        'python -c "import circuit_tracer; '
        f"assert circuit_tracer.__version__=='{CIRCUIT_TRACER_PIN}', circuit_tracer.__version__\"\n"
        'python -c "from circuit_tracer import attribute, ReplacementModel; '
        "import inspect; print('attribute', inspect.signature(attribute))\"\n"
        'python -c "import torch; '
        "print('cuda', torch.cuda.is_available(), 'vram_gb', "
        'round(torch.cuda.get_device_properties(0).total_memory/1e9,1) if torch.cuda.is_available() else 0)"\n'
        "nvidia-smi -L || true\n"
        f"# Download transcoders once (~{TRANSCODER_DOWNLOAD_GB:.0f} GB) if missing:\n"
        f"#   huggingface-cli download {TRANSCODER_HF}\n"
        "# 1–2 graph GPU probe + locus/candidate/ablate/clamp fixture — never the 40-graph / 160-held-out campaign:\n"
        "uv run rc phase1 ag --feasibility-run --config configs/campaigns/phase1_qwen.yaml "
        "--out store/runs/phase1_ag_feasibility --device cuda\n"
        "# Expect feasibility_only.json exercised.ablate/clamp == true\n"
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
            baseline = int(rec.get("baseline") if rec.get("baseline") is not None else 1)
        else:
            role = str(getattr(rec, "pair_role", "") or "")
            pid = str(getattr(rec, "pair_id", "") or "")
            fam = str(getattr(rec, "family_id", "") or getattr(getattr(rec, "item", None), "family_id", "") or "")
            prog = getattr(rec, "program", None) or getattr(getattr(rec, "item", None), "program", None)
            text = getattr(prog, "text", "") if prog is not None else ""
            item_id = str(getattr(rec, "item_id", "") or "")
            v_int = int(getattr(rec, "v", 0) or 0)
            baseline = int(getattr(rec, "baseline", 1) if getattr(rec, "baseline", None) is not None else 1)
        if not text or not pid:
            continue
        lines = _program_lines_from_rec(rec)
        row = {
            "pair_id": pid,
            "item_id": item_id,
            "family_id": fam,
            "pair_role": role,
            "text": text,
            "lines": lines,
            "v": v_int,
            "baseline": baseline,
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
                    meta={
                        "pair_id": r["pair_id"],
                        "item_id": r.get("item_id"),
                        "dpo_follow": r.get("dpo_follow"),
                        "role": r["pair_role"],
                        "lines": r.get("lines"),
                        "label_provenance": "f5_olmo_dpo_follow_stratification",
                    },
                )
            )
    if len(prompts) < n_graphs:
        raise RuntimeError(
            f"AG production manifest: only {len(prompts)} real graph prompts < {n_graphs}; refusing synthetic fill"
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
                "item_id": roles["dead"].get("item_id"),
                "family_id": fam,
                "text": roles["dead"]["text"],
                "lines": roles["dead"].get("lines"),
                "v": roles["dead"]["v"],
                "baseline": roles["dead"]["baseline"],
                "dpo_follow": roles["dead"]["dpo_follow"],
                "live_text": roles["live"]["text"],
                "live_lines": roles["live"].get("lines"),
                "label_provenance": "f5_olmo_dpo_follow_stratification",
            }
        )
        if len(held) >= n_held_out:
            break
    if len(held) < n_held_out:
        raise RuntimeError(f"AG production manifest: only {len(held)} family-disjoint held-out pairs < {n_held_out}")
    assert_discovery_heldout_disjoint(prompts, held)
    bucket_counts = {b: sum(1 for p in prompts if p.bucket == b) for b in GRAPH_BUCKETS}
    return {
        "n_graphs": len(prompts),
        "n_held_out": len(held),
        "bucket_counts": bucket_counts,
        "discovery_families": sorted(disc_fams),
        "held_out_families": sorted({h["family_id"] for h in held}),
        "family_overlap": [],
        "prompts": [
            {"prompt_id": p.prompt_id, "bucket": p.bucket, "family_id": p.family_id, "text": p.text, "meta": p.meta}
            for p in prompts
        ],
        "held_out": held,
        "synthetic": False,
        "label_provenance": {
            "field": "dpo_follow",
            "source": "F5 Olmo Think DPO-era generation follow (historical)",
            "role": "cross_model_stratification_only",
            "not": "observed Qwen3-4B behaviour",
            "intervention_model": MODEL_HF,
        },
        "limitations": [
            "Graph prompts are a stratified sample of real exec_status items, not a random 40.",
            "Held-out pairs are family-disjoint from graph prompts; claims from AG interventions "
            "must not reuse discovery families.",
            "dpo_follow is an F5 Olmo DPO-era generation-follow label used only to stratify which "
            "exec_status pairs enter AG buckets/held-out. It is NOT observed Qwen3-4B behaviour; "
            f"feature interventions run on {MODEL_HF}.",
            "LIVE prompts are not labelled followed=True under this stratification scheme.",
        ],
        "circuit_tracer_api": circuit_tracer_api_contract(),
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
    # Inline probe cost (avoid recurse via estimate → feasibility_report).
    probe_forwards = 2 * 3 + 1 * (2 + 2 * 2)
    probe_est = c.cost_from_forwards(
        probe_forwards, model_family_name="qwen", disk_gb=TRANSCODER_DOWNLOAD_GB + 2.0, notes=[]
    )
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
        "peak_vram_gb_estimate": {
            "practical_attribute": MIN_GPU_GB_PRACTICAL,
            "lazy_start": MIN_GPU_GB_LAZY,
            "resident_model_plus_transcoder": MODEL_PLUS_TRANSCODER_GB,
            "note": "Peak during attribute() not measured locally; figures from Neuronpedia/CT notes.",
        },
        "storage_gb": TRANSCODER_DOWNLOAD_GB + 2.0,
        "feasibility_probe_estimate": {
            "forwards": probe_est.forwards,
            "hours_a100": probe_est.hours_a100,
            "hours_a30": probe_est.hours_a30,
            "rupees_a100_gst": probe_est.rupees_a100_gst,
            "rupees_a30_gst": probe_est.rupees_a30_gst,
        },
        "recommendation": (
            f"Install circuit-tracer=={CIRCUIT_TRACER_PIN}; download {TRANSCODER_DOWNLOAD_GB:.0f} GB "
            f"({TRANSCODER_HF}). Prefer an {MIN_GPU_GB_PRACTICAL} GB GPU for graph construction; "
            f"with lazy_encoder/lazy_decoder a {MIN_GPU_GB_LAZY} GB card may start "
            f"(idle ~{TRANSCODER_LAZY_IDLE_GB} GB) but attribution peaks need headroom."
        ),
        "feasibility_command": gpu_feasibility_command(),
        "circuit_tracer_api": circuit_tracer_api_contract(),
        "does_not_start_campaign": True,
        "feasibility_exercises": [
            "graph extraction (active_features + activation_values)",
            "semantic locus mapping from program.lines spans",
            "nonempty separating candidate selection",
            "at least one real ablate and clamp on a small fixture",
        ],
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
    """Extract top-k features per locus from a graph JSON (requires populated locus/token_role)."""
    nodes = list(graph.get("nodes") or [])
    out: dict[str, list[dict[str, Any]]] = {}
    for locus in loci:
        scored: list[dict[str, Any]] = []
        for node in nodes:
            node_locus = node.get("locus")
            token_role = node.get("token_role")
            if (
                str(node_locus if node_locus is not None else "") != locus
                and str(token_role if token_role is not None else "") != locus
            ):
                continue
            raw_act = node.get("activation", node.get("score"))
            if raw_act is None:
                continue
            try:
                layer = _as_int(node.get("layer"), field="layer")
                feat_idx = _as_int(
                    node.get("feature_idx") if node.get("feature_idx") is not None else node.get("idx"),
                    field="feature_idx",
                )
                position = _as_int(
                    node.get("position") if node.get("position") is not None else node.get("pos"),
                    field="position",
                )
            except ValueError:
                continue
            scored.append(
                {
                    "feature_id": str(node.get("feature_id") or node.get("id") or f"L{layer}F{feat_idx}"),
                    "layer": layer,
                    "feature_idx": feat_idx,
                    "position": position,
                    "activation": float(raw_act),
                    "locus": locus,
                }
            )
        scored.sort(key=lambda r: -abs(float(r["activation"])))
        out[locus] = scored[:k]
    return out


def _per_prompt_feature_activation(
    feats: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, float]]:
    """Aggregate repeated feature hits within one prompt: max |activation| with sign of max.

    Returns ``{prompt_id: {feature_id: activation}}``. Missing prompts/features stay absent
    (not zero) so group means can distinguish missing vs true zero.
    """
    by_prompt: dict[str, dict[str, list[float]]] = {}
    for row in feats:
        fid = str(row.get("feature_id") or "")
        if not fid or row.get("activation") is None:
            continue
        pid = str(row.get("prompt_id") or row.get("source_prompt_id") or "_")
        by_prompt.setdefault(pid, {}).setdefault(fid, []).append(float(row["activation"]))
    out: dict[str, dict[str, float]] = {}
    for pid, fmap in by_prompt.items():
        out[pid] = {}
        for fid, vals in fmap.items():
            # Deterministic within-prompt aggregate: value with largest absolute magnitude.
            out[pid][fid] = sorted(vals, key=lambda a: (-abs(a), a))[0]
    return out


def candidate_features_separating(
    ignored_feats: Sequence[Mapping[str, Any]],
    followed_feats: Sequence[Mapping[str, Any]],
    *,
    k: int = 8,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Rank features by mean(ignored) − mean(followed) over prompts with observations.

    Scientific contrast is **embedded_dead_ignored vs embedded_dead_followed** only.
    Do not fold short_live / short_dead / e0_persist / twin_alias into these pools.

    Aggregation (documented):
    1. Within a prompt, repeated hits for the same feature_id → signed max-|activation|.
    2. Across prompts in a group, mean over prompts where the feature was observed.
    3. Missing observations are excluded from the mean (not treated as 0).
    4. Contrast = mean_ignored − mean_followed; require both groups to have support ≥ 1.
    5. Tie-break: larger contrast, then larger ignored mean, then feature_id ascending.
    """
    ign_pp = _per_prompt_feature_activation(ignored_feats)
    fol_pp = _per_prompt_feature_activation(followed_feats)
    if not ign_pp or not fol_pp:
        raise RuntimeError(
            "AG: separating contrast requires nonempty ignored and followed prompt pools "
            f"(ignored_prompts={len(ign_pp)} followed_prompts={len(fol_pp)}); "
            "refusing arbitrary graph-feature fallback"
        )
    all_fids = sorted(
        {fid for fmap in ign_pp.values() for fid in fmap} | {fid for fmap in fol_pp.values() for fid in fmap}
    )
    rows: list[dict[str, Any]] = []
    for fid in all_fids:
        ign_vals = [fmap[fid] for fmap in ign_pp.values() if fid in fmap]
        fol_vals = [fmap[fid] for fmap in fol_pp.values() if fid in fmap]
        n_ign, n_fol = len(ign_vals), len(fol_vals)
        if n_ign == 0 or n_fol == 0:
            # Observed in only one group — not a valid two-group contrast for this feature.
            continue
        mean_ign = sum(ign_vals) / n_ign
        mean_fol = sum(fol_vals) / n_fol
        contrast = mean_ign - mean_fol
        rows.append(
            {
                "feature_id": fid,
                "mean_ignored": mean_ign,
                "mean_followed": mean_fol,
                "contrast": contrast,
                "n_ignored_prompts": n_ign,
                "n_followed_prompts": n_fol,
                "n_ignored_prompts_total": len(ign_pp),
                "n_followed_prompts_total": len(fol_pp),
            }
        )
    positive = [r for r in rows if float(r["contrast"]) > 0.0]
    if not positive:
        raise RuntimeError(
            "AG: separating contrast empty (no feature with mean_ignored > mean_followed "
            "on embedded_dead_ignored vs embedded_dead_followed); "
            "refusing arbitrary graph-feature fallback"
        )
    positive.sort(key=lambda r: (-float(r["contrast"]), -float(r["mean_ignored"]), str(r["feature_id"])))
    ranked = positive[:k]
    return [str(r["feature_id"]) for r in ranked], ranked


def extract_graph_feature_nodes(graph: Any) -> list[dict[str, Any]]:
    """Extract real feature nodes + activations from a circuit-tracer Graph (v0.5.5 layout).

    ``active_features`` is [N,3]=(layer, pos, feature_idx).
    ``selected_features`` indexes into ``active_features``; ``activation_values`` aligns with selection.
    """
    if isinstance(graph, Mapping) and graph.get("nodes"):
        return [dict(n) for n in graph["nodes"]]

    active = getattr(graph, "active_features", None)
    if active is None:
        raise RuntimeError("AG Graph missing active_features; cannot extract feature nodes")
    active_t = active.detach().cpu() if hasattr(active, "detach") else active
    selected = getattr(graph, "selected_features", None)
    acts = getattr(graph, "activation_values", None)

    rows: list[tuple[int, int, int, float]] = []
    try:
        if selected is not None and acts is not None:
            sel = selected.detach().cpu() if hasattr(selected, "detach") else selected
            act_vals = acts.detach().cpu() if hasattr(acts, "detach") else acts
            sel_list = sel.tolist() if hasattr(sel, "tolist") else list(sel)
            act_list = act_vals.tolist() if hasattr(act_vals, "tolist") else list(act_vals)
            if len(sel_list) != len(act_list):
                raise RuntimeError(
                    f"selected_features ({len(sel_list)}) vs activation_values ({len(act_list)}) length mismatch"
                )
            for i, idx in enumerate(sel_list):
                trip = active_t[int(idx)].tolist()
                layer, pos, feat = int(trip[0]), int(trip[1]), int(trip[2])
                rows.append((layer, pos, feat, float(act_list[i])))
        else:
            for trip in active_t.tolist():
                layer, pos, feat = int(trip[0]), int(trip[1]), int(trip[2])
                rows.append((layer, pos, feat, 1.0))
    except Exception as exc:
        raise RuntimeError(f"AG graph node extraction failed: {exc}") from exc

    nodes: list[dict[str, Any]] = []
    for layer, pos, feat, act in rows:
        nodes.append(
            {
                "feature_id": f"L{layer}F{feat}",
                "layer": layer,
                "position": pos,
                "feature_idx": feat,
                "activation": act,
                "locus": None,
                "token_role": None,
            }
        )
    return nodes


def annotate_nodes_with_loci(
    nodes: Sequence[Mapping[str, Any]],
    locus_sets: Mapping[str, set[int]],
) -> list[dict[str, Any]]:
    """Attach semantic locus from tokenized program spans; drop nodes outside known loci."""
    out: list[dict[str, Any]] = []
    for node in nodes:
        try:
            pos = _as_int(
                node.get("position") if node.get("position") is not None else node.get("pos"),
                field="position",
            )
        except ValueError:
            continue
        locus = locus_for_position(pos, locus_sets)
        if locus is None:
            # Keep pre-annotated locus/token_role when already valid.
            existing = node.get("locus") if node.get("locus") is not None else node.get("token_role")
            if existing in LOCI:
                locus = str(existing)
            else:
                continue
        row = dict(node)
        row["locus"] = locus
        row["token_role"] = locus
        row["position"] = pos
        out.append(row)
    return out


def summarise_graph_object(
    graph: Any,
    *,
    prompt_id: str,
    bucket: str,
    tok: Any | None = None,
    program_text: str | None = None,
    lines: Mapping[str, int] | None = None,
    prompt_render_id: str = "P1b",
    loci: Sequence[str] = LOCI,
    model: Any | None = None,
) -> dict[str, Any]:
    """Convert a circuit-tracer Graph (or dict) into a JSON summary with semantic-locus tops."""
    nodes = extract_graph_feature_nodes(graph)
    if not nodes:
        raise RuntimeError(f"AG graph for {prompt_id} ({bucket}) has no parsed nodes; refusing placeholder features")

    already_loci = any(n.get("locus") in LOCI or n.get("token_role") in LOCI for n in nodes)
    if lines and tok is not None and program_text:
        locus_sets = resolve_locus_token_sets(tok, program_text, lines, prompt_id=prompt_render_id, model=model)
        nodes = annotate_nodes_with_loci(nodes, locus_sets)
        if not nodes:
            raise RuntimeError(
                f"AG graph for {prompt_id}: zero nodes mapped onto semantic loci {list(loci)} "
                f"from program.lines={dict(lines)}"
            )
    elif not already_loci:
        raise RuntimeError(
            f"AG graph for {prompt_id}: nodes lack locus/token_role and no program lines/tok "
            "were provided for semantic span mapping"
        )

    summary: dict[str, Any] = {
        "prompt_id": prompt_id,
        "bucket": bucket,
        "n_nodes": len(nodes),
        "nodes": nodes,
        "graph_type": type(graph).__name__,
    }
    if isinstance(graph, Mapping):
        for key, val in graph.items():
            if key not in summary and key != "nodes":
                summary[key] = val
    summary["tops"] = top_features_at_loci(summary, loci=loci)
    if not any(summary["tops"].get(L) for L in loci):
        raise RuntimeError(
            f"AG graph for {prompt_id}: top_features_at_loci empty after locus mapping "
            "(nodes cannot enter feature ranking)"
        )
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


def attribute_graph(model: Any, rendered_prompt: str) -> Any:
    """Run attribution on the exact rendered model input string.

    Prefer package-level ``circuit_tracer.attribute(prompt, model)`` — ReplacementModel
    need not expose ``model.attribute``. Fall back to ``model.attribute`` for test
    doubles (and when the package is absent). Never gate solely on ``hasattr(model,
    \"attribute\")`` for the real CT path.
    """
    try:
        from circuit_tracer import attribute as ct_attribute  # type: ignore[import-not-found]
    except ImportError:
        ct_attribute = None
    # Test doubles: honour model.attribute when CT is not installed, or when the model
    # is not a ReplacementModel (no transcoder / TL backend surface).
    is_replacement = hasattr(model, "feature_intervention") and (
        hasattr(model, "transcoder_set")
        or type(model).__name__ == "ReplacementModel"
        or getattr(type(model), "__module__", "").startswith("circuit_tracer")
    )
    if ct_attribute is not None and is_replacement:
        return ct_attribute(rendered_prompt, model)
    if hasattr(model, "attribute") and callable(getattr(model, "attribute")):
        return model.attribute(rendered_prompt)
    if ct_attribute is not None:
        # Real model without a local attribute method — package-level only.
        return ct_attribute(rendered_prompt, model)
    raise RuntimeError("AG: neither circuit_tracer.attribute nor model.attribute is available")


def score_prompt_logodds(
    model: Any,
    prompt: str,
    v: int,
    baseline: int,
    *,
    input_ids: Sequence[int] | None = None,
) -> dict[str, float]:
    """Log-odds of digit ``v`` vs ``baseline`` at the final position.

    ``prompt`` must be the same rendered string used for attribution/intervention.
    Optional ``input_ids`` must match ``prepare_ag_input(... )['ids']``.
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

        ids = list(input_ids) if input_ids is not None else list(encode(loaded.tok, prompt))
        if input_ids is not None:
            enc = list(encode(loaded.tok, prompt))
            if list(input_ids) != enc and list(input_ids)[1:] != enc:
                raise RuntimeError("AG score_prompt_logodds: input_ids disagree with encode(rendered)")
        return {k: float(v_) for k, v_ in mech.graded_continuations(loaded, ids, v, baseline).items()}

    # ReplacementModel / HookedTransformer
    tok = getattr(model, "tokenizer", None) or getattr(model, "tok", None)
    if tok is None:
        raise RuntimeError("AG model has no tokenizer")
    if input_ids is not None:
        ids = list(input_ids)
    elif hasattr(tok, "encode"):
        ids = list(tok.encode(prompt, add_special_tokens=False))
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
    input_ids: Sequence[int] | None = None,
    clean_logodds: float | None = None,
) -> dict[str, float]:
    """Apply feature interventions then score v-vs-baseline log-odds.

    ``prompt`` / ``input_ids`` must match attribution. Nonempty interventions require
    ``model.feature_intervention``; logits must be rank ≥2. When ``clean_logodds`` is
    provided and interventions are nonempty, records whether the intervened score differs.
    """
    if interventions:
        if not hasattr(model, "feature_intervention"):
            raise RuntimeError(
                "AG: interventions requested but model lacks feature_intervention(); "
                "refusing silent clean-score fallback"
            )
        result = model.feature_intervention(prompt, list(interventions))
        if not (isinstance(result, tuple) and len(result) >= 1):
            raise RuntimeError(
                f"AG: feature_intervention must return (logits, activations[, ...]) tuple; got {type(result).__name__}"
            )
        import torch.nn.functional as F

        logits = result[0]
        if not (hasattr(logits, "dim") and logits.dim() >= 2):
            raise RuntimeError(
                f"AG: feature_intervention logits rank={getattr(logits, 'dim', lambda: None)()} "
                "expected ≥2 (batch, ..., vocab)"
            )
        last = logits[0, -1] if logits.dim() == 3 else logits[-1]
        tok = getattr(model, "tokenizer", None) or getattr(model, "tok", None)
        if tok is None:
            raise RuntimeError("AG: feature_intervention path requires tokenizer")

        def _id(ch: str, _tok=tok) -> int:
            e = _tok.encode(ch, add_special_tokens=False)
            return int(e[0]) if e else 0

        logp = F.log_softmax(last.float(), dim=-1)
        lv = float(logp[_id(str(v))].item())
        lb = float(logp[_id(str(baseline))].item())
        lo = lv - lb
        out = {
            "log_odds_v_vs_baseline": lo,
            "p_v": float(logp[_id(str(v))].exp().item()),
            "prefer_v": float(lv > lb),
            "intervention_applied": True,
            "n_interventions": len(interventions),
            "logits_rank": int(logits.dim()),
        }
        if clean_logodds is not None:
            out["score_changed_vs_clean"] = abs(lo - float(clean_logodds)) > 1e-12
        return out
    scored = score_prompt_logodds(model, prompt, v, baseline, input_ids=input_ids)
    scored["intervention_applied"] = False
    scored["n_interventions"] = 0
    return scored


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
    cands, _audit = candidate_features_separating(
        [{"feature_id": "L18F1", "activation": 2.0, "prompt_id": "ign0"}],
        [
            {"feature_id": "L18F1", "activation": 0.2, "prompt_id": "fol0"},
            {"feature_id": "L18F2", "activation": 1.0, "prompt_id": "fol0"},
        ],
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

    feasibility_only = bool(cfg.get("feasibility_only"))
    n_graphs = int(cfg["n_graphs"]) if cfg.get("n_graphs") is not None else N_GRAPH_PROMPTS
    if prompts is None:
        prompts = select_prompts(
            n_graphs=n_graphs,
            allow_synthetic=bool(cfg.get("allow_synthetic_prompts")),
        )
    prompts = list(prompts)
    if feasibility_only:
        prompts = select_feasibility_prompts(prompts)
    else:
        prompts = prompts[:n_graphs]
    if not prompts:
        raise RuntimeError("AG: no prompts for attribution")

    index: list[dict[str, Any]] = []
    ignored_feats: list[dict[str, Any]] = []
    followed_feats: list[dict[str, Any]] = []
    tok = getattr(model, "tokenizer", None) or getattr(model, "tok", None)
    if tok is None:
        raise RuntimeError("AG model has no tokenizer")
    prompt_render_id = str(cfg.get("prompt_id") or "P1b")

    for p in prompts:
        prepared = prepare_ag_input(tok, p.text, prompt_id=prompt_render_id, model=model)
        graph = attribute_graph(model, prepared["rendered"])
        lines = (p.meta or {}).get("lines")
        summary = summarise_graph_object(
            graph,
            prompt_id=p.prompt_id,
            bucket=p.bucket,
            tok=tok,
            program_text=p.text,
            lines=lines,
            prompt_render_id=prompt_render_id,
            model=model,
        )
        summary["input_token_ids"] = list(prepared["ids"])
        summary["bos_offset"] = int(prepared["bos_offset"])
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
                "family_id": p.family_id,
                "item_id": (p.meta or {}).get("item_id"),
                "bos_offset": int(prepared["bos_offset"]),
                "n_input_tokens": len(prepared["ids"]),
            }
        )
        # Explicit stratification contrast only — never fold other buckets in.
        for locus in LOCI:
            for feat in tops.get(locus) or []:
                row = {**feat, "prompt_id": p.prompt_id, "bucket": p.bucket, "locus": locus}
                if p.bucket == "embedded_dead_ignored":
                    ignored_feats.append(row)
                elif p.bucket == "embedded_dead_followed":
                    followed_feats.append(row)

    c.write_json(graphs_dir / "index.json", {"graphs": index, "n": len(index)})
    if len(index) == 0:
        raise RuntimeError("AG: zero graphs written")

    held = list(held_out or [])
    if not feasibility_only and not held:
        raise RuntimeError("AG: held_out evaluation pairs are required (no synthetic fallback)")

    candidates, contrast_audit = candidate_features_separating(ignored_feats, followed_feats, k=n_features)

    # Feature metadata from discovery tops (activation/layer/idx); positions resolved per held-out.
    feat_meta: dict[str, dict[str, Any]] = {}
    for entry in index:
        for locus, feats in (entry.get("tops") or {}).items():
            for feat in feats:
                fid = str(feat.get("feature_id") or "")
                if fid and fid not in feat_meta:
                    feat_meta[fid] = {**feat, "locus": locus, "discovery_position": feat.get("position")}

    if feasibility_only:
        if held:
            held = select_feasibility_held_out(held, prompts)
        else:
            # Build fixture from a discovery prompt that carries lines (family remapped).
            fixture = None
            for p in prompts:
                lines = (p.meta or {}).get("lines")
                if not lines:
                    continue
                fixture = {
                    "pair_id": f"feasibility_{p.prompt_id}",
                    "family_id": f"feasibility_{p.family_id}",
                    "item_id": (p.meta or {}).get("item_id"),
                    "text": p.text,
                    "lines": lines,
                    "v": int((p.meta or {}).get("v") if (p.meta or {}).get("v") is not None else 7),
                    "baseline": int(
                        (p.meta or {}).get("baseline") if (p.meta or {}).get("baseline") is not None else 1
                    ),
                    "feasibility_fixture": True,
                }
                break
            if fixture is None:
                raise RuntimeError("AG feasibility_only requires held_out or discovery prompts with program.lines")
            held = [fixture]
    else:
        held = held[: int(cfg.get("n_held_out") or HELD_OUT_PAIRS)]
        assert_discovery_heldout_disjoint(prompts, held)

    rows: list[dict[str, Any]] = []
    for item in held:
        program_text = str(item.get("text") or item.get("prompt") or "")
        if item.get("v") is None or item.get("baseline") is None:
            raise RuntimeError(f"AG held-out pair {item.get('pair_id')} missing v/baseline")
        v = int(item["v"])
        baseline = int(item["baseline"])
        pair_id = str(item.get("pair_id") or item.get("item_id") or "pair")
        prepared = prepare_ag_input(tok, program_text, prompt_id=prompt_render_id, model=model)
        rendered = prepared["rendered"]
        input_ids = prepared["ids"]
        clean = score_prompt_logodds(model, rendered, v, baseline, input_ids=input_ids)
        clean_m = float(clean["log_odds_v_vs_baseline"])
        noop = intervene_and_score(model, rendered, v=v, baseline=baseline, interventions=[], input_ids=input_ids)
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
                "intervention_applied": bool(noop.get("intervention_applied")),
                "n_input_tokens": len(input_ids),
                "bos_offset": int(prepared["bos_offset"]),
            }
        )
        pos, pos_locus = resolve_intervention_position(
            tok,
            item,
            preferred_locus="assign",
            prompt_id=prompt_render_id,
            model=model,
        )
        if not (0 <= pos < len(input_ids)):
            raise RuntimeError(f"AG intervention position {pos} outside input length {len(input_ids)} for {pair_id}")
        for fid in candidates:
            try:
                layer, feat_idx = parse_feature_id(fid)
            except ValueError as exc:
                raise RuntimeError(f"AG invalid feature id {fid!r}") from exc
            meta = feat_meta.get(fid) or {}
            act = float(meta["activation"]) if meta.get("activation") is not None else 1.0
            for arm, value in (("ablate", 0.0), ("clamp", 2.0 * act)):
                intervened = intervene_and_score(
                    model,
                    rendered,
                    v=v,
                    baseline=baseline,
                    interventions=[(layer, pos, feat_idx, value)],
                    input_ids=input_ids,
                    clean_logodds=clean_m,
                )
                if not intervened.get("intervention_applied"):
                    raise RuntimeError(f"AG intervention not applied for {pair_id} arm={arm} feature={fid}")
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
                        "position_locus": pos_locus,
                        "discovery_position": meta.get("discovery_position"),
                        "intervention_applied": True,
                        "score_changed_vs_clean": intervened.get("score_changed_vs_clean"),
                        "logits_rank": intervened.get("logits_rank"),
                        "n_input_tokens": len(input_ids),
                        "bos_offset": int(prepared["bos_offset"]),
                    }
                )

    path = c.write_rows_parquet(out, rows)
    summary_payload = {
        "n_rows": len(rows),
        "n_graphs": len(index),
        "candidates": candidates,
        "contrast_audit": contrast_audit,
        "contrast_definition": "embedded_dead_ignored − embedded_dead_followed (group means)",
        "discovery_buckets": [p.bucket for p in prompts],
        "primary_contrast": c.PRIMARY_CONTRASTS["AG"],
        "feasibility": feasibility_report(),
        "circuit_tracer_api": circuit_tracer_api_contract(),
        "label_provenance": {
            "dpo_follow": "F5 Olmo DPO-era generation follow — cross-model stratification only",
            "not": "observed Qwen3-4B behaviour",
            "intervention_model": MODEL_HF,
        },
    }
    if feasibility_only:
        arms = {str(r.get("arm")) for r in rows}
        summary_payload.update(
            {
                "feasibility_only": True,
                "held_out_skipped": False,
                "exercised": {
                    "graph_extraction": True,
                    "semantic_locus_mapping": True,
                    "candidate_selection": True,
                    "embedded_dead_followed": any(p.bucket == "embedded_dead_followed" for p in prompts),
                    "embedded_dead_ignored": any(p.bucket == "embedded_dead_ignored" for p in prompts),
                    "ablate": "ablate" in arms,
                    "clamp": "clamp" in arms,
                    "n_fixture_pairs": len(held),
                    "discovery_prompt_ids": [p.prompt_id for p in prompts],
                },
            }
        )
        if "ablate" not in arms or "clamp" not in arms:
            raise RuntimeError("AG feasibility_only must exercise at least one ablate and one clamp")
        if not (
            summary_payload["exercised"]["embedded_dead_followed"]
            and summary_payload["exercised"]["embedded_dead_ignored"]
        ):
            raise RuntimeError("AG feasibility_only must include both embedded discovery classes")
        c.write_json(out / "feasibility_only.json", summary_payload)
    c.write_json(out / "summary.json", summary_payload)
    c.write_json(
        out / "candidates.json",
        {"features": candidates, "meta": feat_meta, "contrast_audit": contrast_audit},
    )
    return {
        "n_rows": len(rows),
        "n_graphs": len(index),
        "candidates": candidates,
        "feasibility_only": feasibility_only,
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
        # Deterministic embedded pair — never prompts[:2] (manifest starts with short_live×2).
        prompts = select_feasibility_prompts(list(prompts))
        n_graphs = len(prompts)
        # Keep full held_out for family-disjoint fixture selection in run_ag_compute.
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
    c.finish_step(
        out,
        manifest,
        experiment="AG",
        gpu_seconds=float(result.get("gpu_seconds") or 0.0),
        forwards=None,
        forwards_basis="n_rows_not_equivalent",
        model_family_name="qwen",
        model=str(cfg.get("model") or "qwen3-4b"),
    )
    return {"out": str(out), "plan": plan, "result": result}
