"""SWARM-GENERATED | role=pipeline | item=2.3 | date=2026-12-04

Score one rendered item. Takes only VISIBLE fields (prompt text, option texts); gold labels are
joined by the caller afterwards. Two modes:
  string: full action strings under teacher forcing (primary), continuation = " <action>\\n"
  letter: next-token logprob of " A"/" B"/" C" (legacy format, prompt-following behaviour)
"""
from __future__ import annotations

from rc.score.logprob import encode, sequence_logprobs

TERMINATOR = "\n"


def continuations(mode: str, options: list[str]) -> list[str]:
    if mode == "string":
        return [" " + o + TERMINATOR for o in options]
    if mode == "letter":
        return [" A", " B", " C"]
    raise ValueError(mode)


def score_item(loaded, prompt: str, options: list[str], mode: str = "string", hooks=None) -> dict:
    p = encode(loaded.tok, prompt)
    cs = [encode(loaded.tok, c) for c in continuations(mode, options)]
    lps = sequence_logprobs(loaded.model, p, cs, hooks, loaded.cfg.device)
    best = max(range(3), key=lambda i: lps[i])
    return dict(prompt_ids=p, cont_ids=cs, logprobs=lps, winner=best)


def greedy_continuation(loaded, prompt: str, max_new_tokens: int = 60, stop: str | None = None) -> dict:
    """Greedy decode (do_sample=False, num_beams=1). Records the full generation config."""
    import torch
    ids = torch.tensor([encode(loaded.tok, prompt)], device=loaded.cfg.device)
    gen_cfg = dict(do_sample=False, num_beams=1, max_new_tokens=max_new_tokens, use_cache=True)
    with torch.no_grad():
        out = loaded.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                    pad_token_id=loaded.tok.eos_token_id or 0, **gen_cfg)
    new = out[0, ids.shape[1]:].tolist()
    text = loaded.tok.decode(new, skip_special_tokens=True)
    return dict(text=text, token_ids=new, gen_config=gen_cfg)
