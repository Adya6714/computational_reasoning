"""Tokenizer content fingerprints and per-item intervention alignment for L1 donor cache."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

ALIGNMENT_SCHEMA = 1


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
    return {
        "content_fingerprint": content_fp,
        "provenance": prov,
        "components": components,
    }


def item_alignment_payload(tok, unit) -> dict[str, Any]:
    from rc.exp.exec_status_repr import span_positions
    from rc.run.prompts import encode, render
    from rc.run.score import rival_ids

    prompt_id = str(unit.prompt_id)
    text = render(tok, unit.program.text, prompt_id=prompt_id)
    ids = list(encode(tok, text))
    assign = list(span_positions(tok, unit, "assign"))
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
    }


def load_tokenizer_only(model_name: str, *, allow_download: bool = False):
    """Load the pinned tokenizer without model weights (no 7B RAM)."""
    from transformers import AutoTokenizer

    from rc.run.model import load_cfg

    cfg = load_cfg(model_name)
    try:
        return AutoTokenizer.from_pretrained(
            cfg.hf_id,
            revision=cfg.tokenizer_revision,
            local_files_only=not allow_download,
        )
    except Exception as exc:
        raise RuntimeError(
            f"tokenizer-only load failed for {model_name} "
            f"({cfg.hf_id}@{cfg.tokenizer_revision}); refusing to load 7B weights as a substitute. {exc}"
        ) from exc


def assert_tokenizers_content_compatible(donor_tok, recip_tok, *, error_cls: type[Exception]) -> None:
    a = tokenizer_content_fingerprint(donor_tok)
    b = tokenizer_content_fingerprint(recip_tok)
    if a["content_fingerprint"] != b["content_fingerprint"]:
        raise error_cls(
            "donor/recipient tokenizer content fingerprints differ "
            f"(donor provenance={a['provenance']}, recipient provenance={b['provenance']})"
        )


def item_alignment_fingerprint(tok, unit) -> str:
    payload = item_alignment_payload(tok, unit)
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


def assert_recipient_alignments(
    manifest_alignments: Mapping[str, str],
    tok,
    units: Sequence[Any],
    *,
    cache_dir: Any | None = None,
    error_cls: type[Exception],
) -> None:
    from pathlib import Path

    import numpy as np

    for unit in units:
        iid = str(unit.item_id)
        expected = manifest_alignments.get(iid)
        if expected is None:
            raise error_cls(f"donor cache manifest missing alignment fingerprint for item {iid}")
        got = item_alignment_fingerprint(tok, unit)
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
            align = item_alignment_payload(tok, unit)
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