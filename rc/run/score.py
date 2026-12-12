"""Teacher-forced log-probability of each rival answer string after a prompt, all rivals in one batch.

For a rival answer a with tokens a_1..a_n: logP(a) = sum_t log P(a_t | prompt, a_<t). The answer string is
``str(value)`` tokenised on its own and appended to the prompt ids, so the boundary is fixed. Rows are
right-padded, so every row shares the prompt's token positions and position-indexed hooks hit the same
tokens in every row. Only the logits at answer positions are computed, and log-softmax runs in float32.

Hooks are applied by wrapping a call in a context manager from rc.run.hooks. ``score_groups`` repeats
the rival batch for batched controls such as ``hooks.random_control``.

Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rc.run.prompts import encode

_SPECIAL_TOKEN_PREFIX_RE = re.compile(r"^(<\|[^|>\s]+\|>|<[^>\s]+>)")


def end_of_turn_token(tok) -> str:
    """Assistant end-of-turn token from the chat template (e.g. ``<|im_end|>``), or ``tok.eos_token`` if none."""
    if getattr(tok, "chat_template", None):
        marker = "__RC_ANSWER__"
        messages = [{"role": "user", "content": "x"}, {"role": "assistant", "content": marker}]
        try:
            rendered = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
            )
        except TypeError:
            rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        if marker in rendered:
            after = rendered.split(marker, 1)[1].strip()
            specials = sorted(getattr(tok, "all_special_tokens", ()) or (), key=len, reverse=True)
            for sp in specials:
                if sp and after.startswith(sp):
                    return sp
            m = _SPECIAL_TOKEN_PREFIX_RE.match(after)
            if m:
                return m.group(1)
            if after:
                return after.splitlines()[0].strip()
        if "<|im_end|>" in str(tok.chat_template):
            return "<|im_end|>"
    eos = getattr(tok, "eos_token", None)
    if eos:
        return str(eos)
    eos_id = getattr(tok, "eos_token_id", None)
    if eos_id is not None and hasattr(tok, "decode"):
        return str(tok.decode([int(eos_id)]))
    return ""


def end_of_turn_id(tok) -> int | None:
    """Token id for ``end_of_turn_token(tok)``, or None if unavailable."""
    token = end_of_turn_token(tok)
    if token and hasattr(tok, "convert_tokens_to_ids"):
        tid = tok.convert_tokens_to_ids(token)
        unk = getattr(tok, "unk_token_id", None)
        if isinstance(tid, int) and tid >= 0 and tid != unk:
            return tid
    if token:
        ids = encode(tok, token)
        if len(ids) == 1:
            return int(ids[0])
    if not getattr(tok, "chat_template", None) and getattr(tok, "eos_token_id", None) is not None:
        return int(tok.eos_token_id)
    return None


def end_of_turn_info(tok) -> dict[str, Any]:
    """Metadata describing the end-of-turn terminator used by ``rival_ids`` / ``score``."""
    return {
        "score_end_of_turn_token": end_of_turn_token(tok),
        "score_end_of_turn_token_id": end_of_turn_id(tok),
        "score_end_of_turn_source": "chat_template" if getattr(tok, "chat_template", None) else "eos_token",
    }


def record_score_token(manifest_path: str | Path, tok) -> dict[str, Any]:
    """Record the scoring end-of-turn token in an existing ``manifest.json`` and return the metadata."""
    p = Path(manifest_path)
    manifest = json.loads(p.read_text(encoding="utf-8"))
    info = end_of_turn_info(tok)
    manifest.update(info)
    p.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return info


def answer_text(value: int | str, tok=None) -> str:
    """The exact continuation string scored for a rival value (with end-of-turn token when ``tok`` is given)."""
    if tok is None:
        return str(value)
    return f"{value}{end_of_turn_token(tok)}"


def rival_ids(tok, rivals: dict[str, int]) -> dict[str, list[int]]:
    """Token ids of each rival's answer string followed by the end-of-turn token. Rival values must be distinct."""
    texts = {name: answer_text(v) for name, v in rivals.items()}
    if len(set(texts.values())) != len(texts):
        raise ValueError(f"rival values must be distinct: {rivals}")
    eot_id = end_of_turn_id(tok)
    if eot_id is not None:
        eot_ids = [eot_id]
    else:
        eot = end_of_turn_token(tok)
        eot_ids = encode(tok, eot) if eot else []
    return {name: encode(tok, t) + eot_ids for name, t in texts.items()}


def pad_id(tok) -> int:
    for tid in (tok.pad_token_id, tok.eos_token_id):
        if tid is not None:
            return int(tid)
    return 0


def continuation_logprobs(loaded, prompt_ids: Sequence[int], conts: Sequence[Sequence[int]]):
    """Tensor [len(conts)] of sum log P(cont | prompt), one right-padded forward pass, gradients allowed."""
    import torch

    P = len(prompt_ids)
    n = max(len(c) for c in conts)
    if min(len(c) for c in conts) == 0:
        raise ValueError("empty continuation")
    T = P + n
    pid = pad_id(loaded.tok)
    ids = torch.full((len(conts), T), pid, dtype=torch.long)
    mask = torch.zeros((len(conts), T), dtype=torch.long)
    for i, c in enumerate(conts):
        row = list(prompt_ids) + list(c)
        ids[i, : len(row)] = torch.tensor(row)
        mask[i, : len(row)] = 1
    dev = loaded.device
    keep = n + 1
    logits = loaded.model(input_ids=ids.to(dev), attention_mask=mask.to(dev), logits_to_keep=keep).logits
    lp = torch.log_softmax(logits.float(), dim=-1)
    out = []
    for i, c in enumerate(conts):
        tgt = torch.tensor(list(c), device=lp.device)
        steps = torch.arange(len(c), device=lp.device)
        out.append(lp[i, steps, tgt].sum())
    return torch.stack(out)


def score_groups(
    loaded,
    prompt_ids: Sequence[int],
    rivals: dict[str, int],
    groups: int = 1,
    manifest_path: str | Path | None = None,
) -> list[dict[str, float]]:
    """Score every rival in one batch of ``groups`` seed-major copies; one {name: logP} dict per group."""
    import torch

    if manifest_path is not None:
        record_score_token(manifest_path, loaded.tok)
    ids = rival_ids(loaded.tok, rivals)
    names = list(ids)
    conts = [ids[n] for n in names] * groups
    with torch.no_grad():
        lp = continuation_logprobs(loaded, prompt_ids, conts).tolist()
    k = len(names)
    return [dict(zip(names, lp[g * k : (g + 1) * k])) for g in range(groups)]


def score(
    loaded,
    prompt_ids: Sequence[int],
    rivals: dict[str, int],
    manifest_path: str | Path | None = None,
) -> dict[str, float]:
    """Log-probability of each rival's answer string after ``prompt_ids``, all rivals in one batch."""
    return score_groups(loaded, prompt_ids, rivals, groups=1, manifest_path=manifest_path)[0]


def top(scores: dict[str, float]) -> str:
    """Name of the highest-scoring rival (first listed wins an exact tie)."""
    return max(scores, key=lambda k: scores[k])
