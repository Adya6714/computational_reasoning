"""Tokenizer content fingerprints and per-item intervention alignment for L1 donor cache."""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from typing import Any, Iterator, Mapping, Sequence

ALIGNMENT_SCHEMA = 1
# Fingerprint components that must match for any patching mode (native or common-template).
CORE_COMPAT_KEYS = (
    "vocab",
    "special_token_ids",
    "added_vocab",
    "backend_tokenizer",
    "model_max_length",
    "clean_up_tokenization_spaces",
    "do_lower_case",
    "init_tokenizer_class",
    "init_auto_map",
    "init_use_fast",
)
TOKENIZER_ONLY_PATTERNS: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "chat_template.jinja",
)


def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _sha256_json(obj: Any) -> str:
    return _sha256_text(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str))


def _special_token_ids(tok) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in (
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
        "unk_token_id",
        "sep_token_id",
        "cls_token_id",
        "mask_token_id",
    ):
        if hasattr(tok, name):
            out[name] = getattr(tok, name)
    if hasattr(tok, "additional_special_tokens_ids"):
        out["additional_special_tokens_ids"] = list(tok.additional_special_tokens_ids)
    return out


def _vocab_fingerprint(tok) -> str:
    if hasattr(tok, "get_vocab"):
        vocab = tok.get_vocab()
        pairs = sorted((str(k), int(v)) for k, v in vocab.items())
        return _sha256_json(pairs)
    vs = int(getattr(tok, "vocab_size", 0) or 0)
    if vs > 0:
        return _sha256_json({"synthetic_char_vocab": vs})
    return _sha256_json({"no_vocab": True})


def tokenizer_content_fingerprint(tok) -> dict[str, Any]:
    """Hash tokenizer *content* (vocab, backend, specials, template), not ``name_or_path``."""
    prov: dict[str, Any] = {
        "name_or_path": getattr(tok, "name_or_path", None),
        "revision": getattr(tok, "revision", None),
        "tokenizer_revision": getattr(tok, "tokenizer_revision", None),
    }
    components: dict[str, Any] = {
        "vocab": _vocab_fingerprint(tok),
        "special_token_ids": _special_token_ids(tok),
    }
    if hasattr(tok, "get_added_vocab"):
        added = tok.get_added_vocab()
        if added:
            components["added_vocab"] = _sha256_json(sorted((str(k), int(v)) for k, v in added.items()))
    if getattr(tok, "chat_template", None):
        components["chat_template"] = _sha256_text(str(tok.chat_template))
    backend = getattr(tok, "backend_tokenizer", None)
    if backend is not None:
        components["backend_tokenizer"] = _sha256_text(backend.to_str())
    for attr in ("model_max_length", "clean_up_tokenization_spaces", "do_lower_case"):
        if hasattr(tok, attr):
            components[attr] = getattr(tok, attr)
    if hasattr(tok, "init_kwargs") and isinstance(tok.init_kwargs, dict):
        for key in ("tokenizer_class", "auto_map", "use_fast"):
            if key in tok.init_kwargs:
                components[f"init_{key}"] = tok.init_kwargs[key]
    content_fp = _sha256_json({"components": components, "schema": 1})
    core = {k: components[k] for k in CORE_COMPAT_KEYS if k in components}
    return {
        "content_fingerprint": content_fp,
        "core_fingerprint": _sha256_json({"components": core, "schema": 1}),
        "provenance": prov,
        "components": components,
    }


@contextmanager
def temporary_chat_template(tok, template: str | None) -> Iterator[Any]:
    """Temporarily set ``tok.chat_template`` (for span/render paths that read the attribute)."""
    old = getattr(tok, "chat_template", None)
    try:
        if template is not None:
            tok.chat_template = template
        yield tok
    finally:
        tok.chat_template = old


def item_alignment_payload(tok, unit, *, chat_template: str | None = None) -> dict[str, Any]:
    # Import line_token_indices from gen (not exec_status_repr) to avoid e2 circular imports.
    from rc.gen.exec_status import line_token_indices
    from rc.run.prompts import encode, render
    from rc.run.score import rival_ids

    prompt_id = str(unit.prompt_id)
    with temporary_chat_template(tok, chat_template):
        text = render(tok, unit.program.text, prompt_id=prompt_id, chat_template=chat_template)
        ids = list(encode(tok, text))
        prog = unit.program
        if "assign" not in prog.lines:
            raise ValueError(f"empty assign span for item={getattr(unit, 'item_id', '?')}")
        assign = list(line_token_indices(tok, prog, int(prog.lines["assign"]), prompt_id=prompt_id))
        if not assign:
            raise ValueError(f"empty assign span for item={getattr(unit, 'item_id', '?')}")
        answer = [len(ids) - 1]
        cont = rival_ids(tok, {"assigned": int(unit.v), "baseline": int(unit.baseline)})
        return {
            "schema": ALIGNMENT_SCHEMA,
            "prompt_id": prompt_id,
            "prompt_token_ids": ids,
            "assign_positions": [int(x) for x in assign],
            "answer_positions": [int(x) for x in answer],
            "continuation_token_ids": {
                "assigned": [int(x) for x in cont["assigned"]],
                "baseline": [int(x) for x in cont["baseline"]],
            },
            "v": int(unit.v),
            "baseline": int(unit.baseline),
            "effective_chat_template_fp": _sha256_text(str(getattr(tok, "chat_template", "") or "")),
        }


# When a revision-pinned intermediate (e.g. RLVR step) is not in the local HF cache,
# allow an explicit same-repo sibling proxy only for CPU preflight / alignment audits.
_TOKENIZER_PROXY: dict[str, str] = {
    "olmo3-7b-think-rlvr-step_0825": "olmo3-7b-think",
}


def load_tokenizer_only(
    model_name: str,
    *,
    allow_download: bool = False,
    allow_proxy: bool = True,
):
    """Load the pinned tokenizer without model weights (no 7B RAM).

    Prefers a tokenizer-only HF snapshot (weights not required). Never loads 7B tensors.
    If the exact revision is missing and ``allow_proxy``, may load a documented sibling
    checkpoint tokenizer and attach ``._tokenizer_proxy_from`` / ``._tokenizer_proxy_note``.
    """
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    from rc.run.model import load_cfg

    cfg = load_cfg(model_name)
    try:
        root = snapshot_download(
            repo_id=cfg.hf_id,
            revision=cfg.tokenizer_revision,
            allow_patterns=list(TOKENIZER_ONLY_PATTERNS),
            local_files_only=not allow_download,
        )
        return AutoTokenizer.from_pretrained(root, local_files_only=True)
    except Exception as exc:
        proxy = _TOKENIZER_PROXY.get(model_name) if allow_proxy else None
        if proxy and proxy != model_name:
            tok = load_tokenizer_only(proxy, allow_download=allow_download, allow_proxy=False)
            tok._tokenizer_proxy_from = model_name  # type: ignore[attr-defined]
            tok._tokenizer_proxy_note = (  # type: ignore[attr-defined]
                f"{model_name}@{cfg.tokenizer_revision} not in local HF cache; "
                f"using {proxy} tokenizer as CPU-only proxy (same hub repo family)."
            )
            return tok
        raise RuntimeError(
            f"tokenizer-only load failed for {model_name} "
            f"({cfg.hf_id}@{cfg.tokenizer_revision}); refusing to load 7B weights as a substitute. {exc}"
        ) from exc


def assert_core_tokenizers_compatible(donor_tok, recip_tok, *, error_cls: type[Exception]) -> dict[str, Any]:
    """Require vocab/specials/backend equality; chat_template may still differ."""
    a = tokenizer_content_fingerprint(donor_tok)
    b = tokenizer_content_fingerprint(recip_tok)
    if a["core_fingerprint"] != b["core_fingerprint"]:
        diffs = sorted(
            k
            for k in set(a["components"]) | set(b["components"])
            if k in CORE_COMPAT_KEYS and a["components"].get(k) != b["components"].get(k)
        )
        raise error_cls(
            "donor/recipient tokenizer core fingerprints differ "
            f"(diffs={diffs}; donor provenance={a['provenance']}, recipient provenance={b['provenance']})"
        )
    return {
        "core_equal": True,
        "native_content_equal": a["content_fingerprint"] == b["content_fingerprint"],
        "donor_template_fp": a["components"].get("chat_template"),
        "recip_template_fp": b["components"].get("chat_template"),
        "donor_provenance": a["provenance"],
        "recip_provenance": b["provenance"],
    }


def assert_tokenizers_content_compatible(
    donor_tok,
    recip_tok,
    *,
    error_cls: type[Exception],
    mode: str = "native",
    common_template: str | None = None,
) -> dict[str, Any]:
    """Native mode: full content fingerprints must match.

    ``common_template`` mode: core fingerprints must match, then both sides must produce
    identical alignments under the shared effective template (controlled common-prompt comparison).
    """
    mode = str(mode or "native").lower()
    core = assert_core_tokenizers_compatible(donor_tok, recip_tok, error_cls=error_cls)
    a = tokenizer_content_fingerprint(donor_tok)
    b = tokenizer_content_fingerprint(recip_tok)
    if mode == "native":
        if a["content_fingerprint"] != b["content_fingerprint"]:
            diffs = sorted(
                k
                for k in set(a["components"]) | set(b["components"])
                if a["components"].get(k) != b["components"].get(k)
            )
            raise error_cls(
                "donor/recipient tokenizer content fingerprints differ "
                f"(diffs={diffs}; donor provenance={a['provenance']}, recipient provenance={b['provenance']})"
            )
        return {**core, "mode": "native", "effective_template_fp": a["components"].get("chat_template")}
    if mode in {"common_template", "common_dpo_template"}:
        if not common_template:
            raise error_cls("common_template mode requires a non-empty common_template string")
        eff = _sha256_text(str(common_template))
        return {
            **core,
            "mode": "common_template",
            "effective_template_fp": eff,
            "original_donor_template_fp": a["components"].get("chat_template"),
            "original_recip_template_fp": b["components"].get("chat_template"),
            "template_source": "shared_override",
            "scientific_note": (
                "Controlled common-prompt comparison: both checkpoints render with the same "
                "effective chat_template. Native-template comparisons remain separate."
            ),
        }
    raise error_cls(f"unknown tokenizer compatibility mode={mode!r}")


def item_alignment_fingerprint(tok, unit, *, chat_template: str | None = None) -> str:
    payload = item_alignment_payload(tok, unit, chat_template=chat_template)
    canonical = {
        "schema": payload["schema"],
        "prompt_id": payload["prompt_id"],
        "prompt_token_ids": payload["prompt_token_ids"],
        "assign_positions": payload["assign_positions"],
        "answer_positions": payload["answer_positions"],
        "continuation_token_ids": payload["continuation_token_ids"],
        "v": payload["v"],
        "baseline": payload["baseline"],
    }
    return _sha256_json(canonical)


def compare_alignment_units(
    donor_tok,
    recip_tok,
    units: Sequence[Any],
    *,
    chat_template: str | None = None,
) -> dict[str, Any]:
    """Count per-field alignment mismatches across units (CPU, no model weights)."""
    n = 0
    mism = {
        "prompt_token_ids": 0,
        "assign_positions": 0,
        "answer_positions": 0,
        "continuation_token_ids": 0,
    }
    for unit in units:
        n += 1
        a = item_alignment_payload(donor_tok, unit, chat_template=chat_template)
        b = item_alignment_payload(recip_tok, unit, chat_template=chat_template)
        for key in mism:
            if a[key] != b[key]:
                mism[key] += 1
    return {
        "n_units": n,
        "mismatches": mism,
        "aligned": all(v == 0 for v in mism.values()),
        "effective_chat_template_fp": _sha256_text(str(chat_template)) if chat_template is not None else None,
    }


def assert_recipient_alignments(
    manifest_alignments: Mapping[str, str],
    tok,
    units: Sequence[Any],
    *,
    cache_dir: Any | None = None,
    error_cls: type[Exception],
    chat_template: str | None = None,
) -> None:
    from pathlib import Path

    import numpy as np

    for unit in units:
        iid = str(unit.item_id)
        expected = manifest_alignments.get(iid)
        if expected is None:
            raise error_cls(f"donor cache manifest missing alignment fingerprint for item {iid}")
        got = item_alignment_fingerprint(tok, unit, chat_template=chat_template)
        if got != expected:
            raise error_cls(
                f"donor/recipient alignment mismatch for item {iid}: "
                "prompt tokens or patch positions differ (fail closed)"
            )
        if cache_dir is not None:
            path = Path(cache_dir) / f"{iid}.npz"
            if not path.is_file():
                continue
            blob = np.load(path)
            align = item_alignment_payload(tok, unit, chat_template=chat_template)
            np_assign = [int(x) for x in blob["assign"]]
            np_answer = [int(x) for x in blob["answer"]]
            if np_assign != align["assign_positions"]:
                raise error_cls(
                    f"donor cache assign positions in npz disagree with recipient tokenization "
                    f"for {iid}: npz={np_assign} recipient={align['assign_positions']}"
                )
            if np_answer != align["answer_positions"]:
                raise error_cls(
                    f"donor cache answer positions in npz disagree with recipient tokenization "
                    f"for {iid}: npz={np_answer} recipient={align['answer_positions']}"
                )