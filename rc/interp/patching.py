"""SWARM-GENERATED | role=interp | item=5.2 | date=2026-12-04

E2A-style interchange patching with controls. Works on token ids and plain ints only (no labels):
callers pass ``i_up`` / ``i_down`` = indices of the two continuations whose log-odds m = lp[i_up]-lp[i_down] is measured.

Controls implemented here: targeted donor patch, reverse (caller swaps donor/recipient), self patch,
unrelated-entity donor (caller supplies), norm-matched random displacement, other layer / position (caller loops),
interpolation scale.

GPU notes: bf16 hidden states are cast inside ``position_patch``; give self-patch a looser tolerance.
Must never import rc.grading.
"""
from __future__ import annotations

import hashlib

from rc.model.hooks import capture_residual, patch_residual, position_patch
from rc.score.logprob import sequence_logprobs_cached


def positions_by_name(tok, prompt: str, obs_entity: str, value: str | None = None) -> dict:
    """Token indices (into add_special_tokens=False ids) of semantic sites, via char offsets.
    entity: tokens covering the observed-entity string in the observation sentence ('... on <E> returned')
    obs_end: the last token of the observation sentence (the token containing the '.\\n' after the value)
    last: final prompt token."""
    enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    off = enc["offset_mapping"]
    s = prompt.index(" on " + obs_entity + " returned") + 4
    e = s + len(obs_entity)
    ent = [i for i, (a, b) in enumerate(off) if b > s and a < e]
    obs_end_char = prompt.index("\n", e)
    oe = [i for i, (a, b) in enumerate(off) if a < obs_end_char <= b or b == obs_end_char][-1]
    out = dict(entity=ent, obs_end=[oe], last=[len(off) - 1], n=len(off))
    if value is not None:
        vs = prompt.index("returned '" + value + "'") + len("returned '")
        ve = vs + len(value)
        out["value"] = [i for i, (a, b) in enumerate(off) if b > vs and a < ve]
    return out


class Cache:
    """Per-prompt cache of baseline scores and residuals at requested positions, all layers."""

    def __init__(self, model, layers_path, n_layers, device="cpu"):
        self.model, self.path, self.n, self.device = model, layers_path, n_layers, device

    def residuals(self, prompt_ids, positions: list[int]):
        import torch
        store = {}
        with torch.no_grad(), capture_residual(self.model, self.path, [-1] + list(range(self.n)), store, positions=positions):
            self.model(input_ids=torch.tensor([prompt_ids], device=self.device))
        return {L: v[0] for L, v in store.items()}  # [len(pos), H]

    def m(self, prompt_ids, conts, i_up, i_down, patches=None):
        hooks = patch_residual(self.model, self.path, patches) if patches else None
        lps = sequence_logprobs_cached(self.model, prompt_ids, conts, hooks, self.device)
        return lps[i_up] - lps[i_down], lps


def seed_for(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def norm_matched_random(diff, seed):
    import torch
    g = torch.Generator().manual_seed(seed)
    r = torch.randn(diff.shape, generator=g)
    return r / r.norm().clamp_min(1e-12) * diff.norm()


def patch_effects(cache: Cache, rec, donor_res: dict, rec_res: dict, layer: int, positions: list[int], i_up, i_down,
                  base_m: float, n_random: int, tag: str, scale: float = 1.0):
    """Effects (m_patched - m_base) at one (layer, positions) site for one recipient.
    rec = (prompt_ids, conts). donor_res/rec_res: layer -> [len(pos),H] at the SAME positions list."""
    ids, conts = rec
    d, r = donor_res[layer], rec_res[layer]
    out = {}
    m, _ = cache.m(ids, conts, i_up, i_down, {layer: position_patch(positions, d, scale)})
    out["targeted"] = m - base_m
    m, _ = cache.m(ids, conts, i_up, i_down, {layer: position_patch(positions, r, scale)})
    out["self"] = m - base_m
    diff = d - r
    rand = []
    for k in range(n_random):
        v = r + norm_matched_random(diff, seed_for(tag, layer, k))
        m, _ = cache.m(ids, conts, i_up, i_down, {layer: position_patch(positions, v)})
        rand.append(m - base_m)
    out["random"] = rand
    return out
