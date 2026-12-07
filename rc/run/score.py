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

from collections.abc import Sequence

from rc.run.prompts import encode


def answer_text(value: int | str) -> str:
    """The exact continuation string scored and parsed for a rival value."""
    return str(value)


def rival_ids(tok, rivals: dict[str, int]) -> dict[str, list[int]]:
    """Token ids of each rival's answer string. Rival values must be distinct."""
    texts = {name: answer_text(v) for name, v in rivals.items()}
    if len(set(texts.values())) != len(texts):
        raise ValueError(f"rival values must be distinct: {rivals}")
    return {name: encode(tok, t) for name, t in texts.items()}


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


def score_groups(loaded, prompt_ids: Sequence[int], rivals: dict[str, int], groups: int = 1) -> list[dict[str, float]]:
    """Score every rival in one batch of ``groups`` seed-major copies; one {name: logP} dict per group."""
    import torch

    ids = rival_ids(loaded.tok, rivals)
    names = list(ids)
    conts = [ids[n] for n in names] * groups
    with torch.no_grad():
        lp = continuation_logprobs(loaded, prompt_ids, conts).tolist()
    k = len(names)
    return [dict(zip(names, lp[g * k : (g + 1) * k])) for g in range(groups)]


def score(loaded, prompt_ids: Sequence[int], rivals: dict[str, int]) -> dict[str, float]:
    """Log-probability of each rival's answer string after ``prompt_ids``, all rivals in one batch."""
    return score_groups(loaded, prompt_ids, rivals, groups=1)[0]


def top(scores: dict[str, float]) -> str:
    """Name of the highest-scoring rival (first listed wins an exact tie)."""
    return max(scores, key=lambda k: scores[k])
