"""L1 per-transition persistence, alignment preflight, and donor-cache reuse."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rc.exp.phase1 import common as c
from rc.exp.phase1 import l1_pipeline as pipe
from rc.exp.phase1 import tokenizer_align as talign

# Scientific coverage (production Olmo L1): 320 pairs × 2 roles = 640 units.
N_UNITS_PRODUCTION = 640
N_RESID_LAYERS = 16
N_FETCH_ROWS_PER_TRANSITION = N_UNITS_PRODUCTION  # one fetch-head arm row per unit
N_RESID_ROWS_PER_TRANSITION = N_UNITS_PRODUCTION * N_RESID_LAYERS
N_INTERVENTION_ROWS_PER_TRANSITION = N_RESID_ROWS_PER_TRANSITION + N_FETCH_ROWS_PER_TRANSITION  # 10880
N_INTERVENTION_ROWS_ALL = N_INTERVENTION_ROWS_PER_TRANSITION * 3  # 32640

TRANSITION_SLUG = {
    ("olmo3-7b-think-dpo", "olmo3-7b-think-rlvr-step_0825"): "dpo_to_rlvr0825",
    ("olmo3-7b-think-dpo", "olmo3-7b-think"): "dpo_to_final",
    ("olmo3-7b-think-sft", "olmo3-7b-think-dpo"): "sft_to_dpo",
}


def transition_slug(src: str, dst: str) -> str:
    key = (str(src), str(dst))
    if key in TRANSITION_SLUG:
        return TRANSITION_SLUG[key]
    return f"{src}_to_{dst}".replace("/", "_")


def transition_dir(out: Path, src: str, dst: str) -> Path:
    return Path(out) / "transitions" / transition_slug(src, dst)


def expected_intervention_rows(*, n_units: int, n_resid_layers: int) -> int:
    return int(n_units) * int(n_resid_layers) + int(n_units)


def resolve_common_template_for_pair(
    cfg: Mapping[str, Any],
    src: str,
    dst: str,
) -> tuple[str, str | None]:
    """Return (mode, common_template_or_None).

    Production default: SFT→DPO uses DPO chat_template (controlled common-prompt comparison).
    Other pairs default to native full-content fingerprint equality.
    """
    pairs = cfg.get("common_template_pairs") or cfg.get("l1_common_template_pairs")
    forced: set[tuple[str, str]] = set()
    if pairs:
        for item in pairs:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                forced.add((str(item[0]), str(item[1])))
            elif isinstance(item, str) and "→" in item:
                a, b = item.split("→", 1)
                forced.add((a.strip(), b.strip()))
            elif isinstance(item, str) and "_to_" in item:
                a, b = item.split("_to_", 1)
                forced.add((a.strip(), b.strip()))
    default_sft_dpo = bool(cfg.get("sft_dpo_common_template", True))
    use_common = (src, dst) in forced or (
        default_sft_dpo and src == "olmo3-7b-think-sft" and dst == "olmo3-7b-think-dpo"
    )
    if not use_common:
        return "native", None
    from rc.run.prompts import dpo_chat_template

    return "common_template", dpo_chat_template()


def preflight_transition_alignment(
    src: str,
    dst: str,
    units: Sequence[Any],
    *,
    cfg: Mapping[str, Any] | None = None,
    donor_tok=None,
    recip_tok=None,
    allow_download: bool = False,
) -> dict[str, Any]:
    """CPU preflight for one transition: native + optional common-template compatibility."""
    cfg = dict(cfg or {})
    proxy_notes: list[str] = []
    if donor_tok is None:
        donor_tok = talign.load_tokenizer_only(src, allow_download=allow_download)
    if recip_tok is None:
        recip_tok = talign.load_tokenizer_only(dst, allow_download=allow_download)
    for label, tok in (("donor", donor_tok), ("recip", recip_tok)):
        note = getattr(tok, "_tokenizer_proxy_note", None)
        if note:
            proxy_notes.append(f"{label}: {note}")
    mode, common = resolve_common_template_for_pair(cfg, src, dst)
    native = {
        "mode": "native",
        "core": None,
        "alignment": None,
        "compatible": False,
        "error": None,
    }
    try:
        native["core"] = talign.assert_tokenizers_content_compatible(
            donor_tok, recip_tok, error_cls=pipe.L1PipelineError, mode="native"
        )
        native["alignment"] = talign.compare_alignment_units(donor_tok, recip_tok, units)
        native["compatible"] = bool(native["alignment"]["aligned"])
    except Exception as exc:  # noqa: BLE001 — preflight records failures
        native["error"] = str(exc)
        try:
            native["core"] = talign.assert_core_tokenizers_compatible(
                donor_tok, recip_tok, error_cls=pipe.L1PipelineError
            )
        except Exception as core_exc:  # noqa: BLE001
            native["core_error"] = str(core_exc)
        native["alignment"] = talign.compare_alignment_units(donor_tok, recip_tok, units)

    proposed: dict[str, Any] | None = None
    if mode == "common_template" and common:
        proposed = {
            "mode": "common_template",
            "template_source_checkpoint": "olmo3-7b-think-dpo",
            "compatible": False,
            "error": None,
        }
        try:
            proposed["compat"] = talign.assert_tokenizers_content_compatible(
                donor_tok,
                recip_tok,
                error_cls=pipe.L1PipelineError,
                mode="common_template",
                common_template=common,
            )
            proposed["alignment"] = talign.compare_alignment_units(
                donor_tok, recip_tok, units, chat_template=common
            )
            proposed["compatible"] = bool(proposed["alignment"]["aligned"])
        except Exception as exc:  # noqa: BLE001
            proposed["error"] = str(exc)

    selected_ok = native["compatible"] if mode == "native" else bool(proposed and proposed["compatible"])
    return {
        "src": src,
        "dst": dst,
        "slug": transition_slug(src, dst),
        "selected_mode": mode,
        "native": native,
        "proposed_common_template": proposed,
        "selected_compatible": selected_ok,
        "n_units": len(units),
        "tokenizer_proxy_notes": proxy_notes,
    }


def preflight_all_transitions(
    patch_pairs: Sequence[tuple[str, str]],
    units: Sequence[Any],
    *,
    cfg: Mapping[str, Any] | None = None,
    allow_download: bool = False,
) -> dict[str, Any]:
    """Preflight every patch pair before any GPU donor caching."""
    rows = [
        preflight_transition_alignment(src, dst, units, cfg=cfg, allow_download=allow_download)
        for src, dst in patch_pairs
    ]
    ok = all(r["selected_compatible"] for r in rows)
    report = {
        "n_transitions": len(rows),
        "all_selected_compatible": ok,
        "transitions": rows,
        "coverage": {
            "n_units": len(units),
            "expected_resid_rows_per_transition": len(units) * N_RESID_LAYERS,
            "expected_fetch_rows_per_transition": len(units),
            "expected_intervention_rows_per_transition": expected_intervention_rows(
                n_units=len(units), n_resid_layers=N_RESID_LAYERS
            ),
            "expected_intervention_rows_all_transitions": expected_intervention_rows(
                n_units=len(units), n_resid_layers=N_RESID_LAYERS
            )
            * len(patch_pairs),
        },
    }
    if not ok:
        bad = [f"{r['src']}→{r['dst']} mode={r['selected_mode']}" for r in rows if not r["selected_compatible"]]
        raise pipe.L1PipelineError(
            "L1 tokenizer alignment preflight failed before GPU execution: " + "; ".join(bad)
        )
    return report


def write_transition_rows(
    out: Path,
    src: str,
    dst: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically persist one transition's intervention rows + checksum (not final SHA256SUMS)."""
    import hashlib
    import os
    import tempfile

    tdir = transition_dir(out, src, dst)
    tdir.mkdir(parents=True, exist_ok=True)
    path = c.write_rows_parquet(tdir, rows, name="rows.parquet")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    sums_path = tdir / "ROWS.sha256"
    tmp = tempfile.NamedTemporaryFile("w", delete=False, dir=tdir, suffix=".tmp")
    try:
        tmp.write(f"{digest}  rows.parquet\n")
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp.close()
        Path(tmp.name).replace(sums_path)
    finally:
        if Path(tmp.name).exists():
            Path(tmp.name).unlink(missing_ok=True)
    payload = {
        "src": src,
        "dst": dst,
        "slug": transition_slug(src, dst),
        "n_rows": len(rows),
        "rows_path": str(path.relative_to(out)) if path.is_relative_to(out) else str(path),
        "rows_sha256": digest,
        "status": "ok",
        **dict(meta or {}),
    }
    c.write_json(tdir / "status.json", payload)
    return payload


def transition_complete(out: Path, src: str, dst: str) -> bool:
    tdir = transition_dir(out, src, dst)
    status = tdir / "status.json"
    rows = tdir / "rows.parquet"
    sums = tdir / "ROWS.sha256"
    if not (status.is_file() and rows.is_file() and sums.is_file()):
        return False
    import hashlib

    listed = sums.read_text(encoding="utf-8").strip().split()
    if len(listed) < 1:
        return False
    got = hashlib.sha256(rows.read_bytes()).hexdigest()
    if got != listed[0]:
        return False
    meta = json.loads(status.read_text(encoding="utf-8"))
    return meta.get("status") == "ok" and int(meta.get("n_rows") or 0) > 0


def load_transition_rows(out: Path, src: str, dst: str) -> list[dict[str, Any]]:
    import pandas as pd

    path = transition_dir(out, src, dst) / "rows.parquet"
    return pd.read_parquet(path).to_dict(orient="records")


def audit_donor_cache_reuse(
    cache_dir: Path,
    *,
    src: str,
    dst: str,
    units: Sequence[Any],
    layers: Sequence[int],
    heads: Sequence[tuple[int, int]],
    d_model: int,
    recip_tok,
    chat_template: str | None = None,
    mode: str = "native",
) -> dict[str, Any]:
    """Assess whether an existing donor cache can be reused without regenerating activations."""
    cache_dir = Path(cache_dir)
    man_path = cache_dir / "donor_cache_manifest.json"
    report: dict[str, Any] = {
        "cache_dir": str(cache_dir),
        "src": src,
        "dst": dst,
        "reusable": False,
        "n_npz": len(list(cache_dir.glob("*.npz"))) if cache_dir.is_dir() else 0,
        "manifest_present": man_path.is_file(),
    }
    if not cache_dir.is_dir():
        report["reason"] = "cache directory missing"
        return report
    if not man_path.is_file():
        report["reason"] = "donor_cache_manifest.json missing; refusing to fabricate metadata"
        return report
    try:
        pipe.assert_donor_cache_complete(
            cache_dir,
            units,
            layers=layers,
            head_layers=sorted({L for L, _ in heads}),
            heads=heads,
            d_model=d_model,
            tok=recip_tok,
            chat_template=chat_template,
            mode=mode,
        )
        report["reusable"] = True
        report["reason"] = "manifest + npz alignment/provenance verified against recipient tokenizer"
        slug_cache = cache_dir.name
        report["reuse_command"] = (
            f'OUT="${{OUT:-store/runs/phase1_l1_resume}}"; mkdir -p "$OUT/donor_cache"; '
            f'rsync -a "{cache_dir}/" "$OUT/donor_cache/{slug_cache}/"'
        )
    except Exception as exc:  # noqa: BLE001
        report["reason"] = f"not reusable: {exc}"
    return report
