"""SWARM-GENERATED | role=pipeline | item=2.3 | date=2026-12-04

Teacher-forced log-probability of complete continuation strings: sum_t log P(token_t | prefix, tokens_<t).
Continuations are scored as token ids appended to the prompt ids (tokenised separately, fixed boundary).
Primary metric m = logP(target) - logP(rival) is built from these sums; temperature never enters.

GPU notes: bf16 -> compute log-softmax in float32 (done here); Qwen3 -> prompts rendered through the
chat template upstream, scorer is template-agnostic.
Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations


def encode(tok, text: str) -> list[int]:
    return tok(text, add_special_tokens=False).input_ids


def sequence_logprobs(model, prompt_ids: list[int], conts: list[list[int]], hooks=None, device="cpu"):
    """Return list of float: sum log P(cont | prompt) per continuation. ``hooks`` is an optional context manager."""
    import contextlib

    import torch
    seqs = [prompt_ids + c for c in conts]
    T = max(len(s) for s in seqs)
    pad = 0
    ids = torch.tensor([s + [pad] * (T - len(s)) for s in seqs], device=device)
    mask = torch.tensor([[1] * len(s) + [0] * (T - len(s)) for s in seqs], device=device)
    with torch.no_grad(), (hooks or contextlib.nullcontext()):
        logits = model(input_ids=ids, attention_mask=mask).logits.float()
    lp = torch.log_softmax(logits, -1)
    out = []
    P = len(prompt_ids)
    for i, c in enumerate(conts):
        pos = torch.arange(P - 1, P - 1 + len(c))
        tgt = torch.tensor(c)
        out.append(lp[i, pos, tgt].sum().item())
    return out


def score_strings(loaded, prompt: str, continuations: list[str], hooks=None):
    """Tokenise prompt and continuations with the loaded tokenizer; return (prompt_ids, conts, logprobs)."""
    p = encode(loaded.tok, prompt)
    cs = [encode(loaded.tok, c) for c in continuations]
    return p, cs, sequence_logprobs(loaded.model, p, cs, hooks, loaded.cfg.device)


def class_logprob(per_string: dict[str, list[float]]) -> dict[str, float]:
    """logsumexp over equivalent strings of a class."""
    import math
    out = {}
    for k, v in per_string.items():
        m = max(v)
        out[k] = m + math.log(sum(math.exp(x - m) for x in v))
    return out


def sequence_logprobs_cached(model, prompt_ids: list[int], conts: list[list[int]], hooks=None, device="cpu"):
    """Same quantity as ``sequence_logprobs`` but runs the prompt once (hooks active) and scores each
    continuation from a copy of the KV cache. ~2-3x cheaper for E2A sweeps. Equality is tested."""
    import contextlib
    import copy

    import torch
    ids = torch.tensor([prompt_ids], device=device)
    with torch.no_grad(), (hooks or contextlib.nullcontext()):
        out = model(input_ids=ids, use_cache=True)
    last = torch.log_softmax(out.logits[0, -1].float(), -1)
    res = []
    for c in conts:
        total = last[c[0]].item()
        if len(c) > 1:
            kv = copy.deepcopy(out.past_key_values)
            cid = torch.tensor([c[:-1]], device=device)
            with torch.no_grad():
                lg = model(input_ids=cid, past_key_values=kv, use_cache=True).logits[0].float()
            lp = torch.log_softmax(lg, -1)
            total += sum(lp[i, t].item() for i, t in enumerate(c[1:]))
        res.append(total)
    return res
