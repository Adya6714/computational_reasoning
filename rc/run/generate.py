"""Greedy generation and answer labelling.

Decoding is greedy (argmax of float32 logits) for at most ``max_new_tokens`` (from the model config),
stopping at an end-of-sequence token. Every step re-runs the full sequence without a KV cache, so hooks
from rc.run.hooks see the prompt at the same absolute positions on every step and a patch means the same
thing in generation as in scoring.

The first integer in the decoded text (optional minus sign, then digits) is the answer. It is labelled
with the name of the rival whose value it equals, ``other_integer`` if it matches no rival, or
``format_failure`` if the text holds no integer.

Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

INT_RE = re.compile(r"-?\d+")
STRICT_INT_RE = re.compile(r"-?\d+")
OTHER_INTEGER = "other_integer"
FORMAT_FAILURE = "format_failure"


@dataclass(frozen=True)
class Generation:
    """Greedy output for one prompt: new token ids, decoded text, parsed integer, strict flag and label."""

    token_ids: list[int]
    text: str
    value: int | None
    label: str
    strict: bool = False


def parse_int(text: str) -> int | None:
    """The first integer in ``text``, or None."""
    m = INT_RE.search(text)
    return int(m.group()) if m else None


def is_strict_int(text: str) -> bool:
    """True when an integer is the entire first line of ``text`` (ignoring surrounding whitespace)."""
    lines = text.splitlines()
    if not lines:
        return False
    return bool(STRICT_INT_RE.fullmatch(lines[0].strip()))


def label(value: int | None, rivals: dict[str, int]) -> str:
    """Rival name whose value equals ``value``, else ``other_integer``; ``format_failure`` for None."""
    if value is None:
        return FORMAT_FAILURE
    names = [name for name, v in rivals.items() if int(v) == value]
    if len(names) > 1:
        raise ValueError(f"rival values must be distinct: {rivals}")
    return names[0] if names else OTHER_INTEGER


def stop_ids(loaded) -> set[int]:
    """End-of-sequence ids from the tokenizer and the model's generation config."""
    ids: set[int] = set()
    gen_cfg = getattr(loaded.model, "generation_config", None)
    for src in (loaded.tok.eos_token_id, getattr(gen_cfg, "eos_token_id", None)):
        if src is None:
            continue
        ids.update([src] if isinstance(src, int) else list(src))
    return ids


def greedy(loaded, prompt_ids: Sequence[int], max_new_tokens: int | None = None) -> list[int]:
    """Greedy new token ids after ``prompt_ids`` (stop token included if one was produced)."""
    import torch

    n = loaded.cfg.max_new_tokens if max_new_tokens is None else max_new_tokens
    stops = stop_ids(loaded)
    seq = list(prompt_ids)
    new: list[int] = []
    with torch.no_grad():
        for _ in range(n):
            ids = torch.tensor([seq], device=loaded.device)
            logits = loaded.model(input_ids=ids, use_cache=False, logits_to_keep=1).logits
            nxt = int(logits[0, -1].float().argmax())
            new.append(nxt)
            seq.append(nxt)
            if nxt in stops:
                break
    return new


def generate(loaded, prompt_ids: Sequence[int], rivals: dict[str, int], max_new_tokens: int | None = None) -> Generation:
    """Greedy-decode, parse the first integer and label it against ``rivals``."""
    new = greedy(loaded, prompt_ids, max_new_tokens)
    text = loaded.tok.decode(new, skip_special_tokens=True)
    value = parse_int(text)
    return Generation(
        token_ids=new,
        text=text,
        value=value,
        label=label(value, rivals),
        strict=is_strict_int(text),
    )
