"""Pooled E2A for a trained checkpoint: competence gate -> freeze (site, layer, donor orientation) on development set A ->
pooled dependent-minus-unrelated patch effect with EQUAL WEIGHT PER ISSUE (skin) on held-out sets, against a pooled matched
norm-matched random reference, with leave-one-issue-out range reported BEFORE per-issue results.

Definitions (all fixed before opening any held-out outcome):
  recipient IRR item (evidence about the unaffected entity), donor REL item (same IDs/skin/rotation, evidence about the affected entity).
  dependent query  = recipient IRR patched with the REL donor residual at (site, layer); effect = m_patched - m_base.
  unrelated query  = a DIFFERENT-entity IRR item (IDs A,B2) given the IDENTICAL donor residual at the same (site, layer).
  contrast         = effect(dependent) - effect(unrelated).
  random reference = for each replicate k, ONE norm-matched random displacement v_k (norm = |donor - recipient_dependent|) added
                     to each recipient's own residual (same v_k for both queries); contrast_k = effect_dep(v_k) - effect_unrel(v_k).
  pooled statistic = mean over issues of (mean over variants within issue); reference pooled_k uses draw k for every issue.
  m = lp(follow) - lp(check), complete action strings; free action = greedy decode, first line, surface-form match to one of the 3 options.
Exploratory only; the tail rank is descriptive, not a p-value."""
from __future__ import annotations

import numpy as np
import torch

from rc.model.hooks import patch_residual, position_patch
from rc.interp.patching import Cache, norm_matched_random, seed_for
from rc.score.actions import action_class
from rc.score.items import continuations
from rc.score.logprob import encode
from rc.tasks.common import displayed_classes, score_rows
from rc.tasks.e2a import SITES, aggregate, build_triples, freeze_site, prep, run_sweep, split_sets

LAYERS = [-1, 0, 1, 2, 3, 4, 5]


def free_action(L, item, patch=None, max_new=24):
    ids = torch.tensor([encode(L.tok, item.prompt_string)])
    ctx = patch_residual(L.model, L.cfg.layers_path, patch) if patch else None
    with torch.no_grad():
        if ctx is not None:
            with ctx:
                out = L.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, num_beams=1,
                                       max_new_tokens=max_new, pad_token_id=L.tok.eos_token_id or 0)
        else:
            out = L.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, num_beams=1,
                                   max_new_tokens=max_new, pad_token_id=L.tok.eos_token_id or 0)
    text = L.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    first = text.strip().split("\n")[0]
    cls = displayed_classes(item)
    return action_class(first, {c: [o] for c, o in zip(cls, item.options)}), text


def competence_screen(L, items):
    rows = score_rows(L, items, "string")
    free = [free_action(L, it)[0] for it in items]
    n = len(items)
    gold = [it.gold["justified"] for it in items]
    ok = [f == g for f, g in zip(free, gold)]
    from collections import Counter
    c = Counter(free)
    unsc = c["UNSCORABLE"] + c["AMBIGUOUS"]
    from rc.tasks.common import competence
    stable, frac = competence(rows)
    base_follow = float(np.mean([g == "follow" for g in gold])); base_check = float(np.mean([g == "check" for g in gold]))
    return dict(n=n, forced_acc=float(np.mean([r["correct"] for r in rows])), stable_competent_groups=frac,
                free_counts=dict(c), free_acc_all=float(np.mean(ok)), free_scorable=n - unsc,
                free_acc_scorable=float(np.sum(ok) / max(1, n - unsc)), unscorable_rate=unsc / n,
                baseline_always_follow=base_follow, baseline_always_check=base_check, oracle=1.0,
                eligible=bool(np.mean(ok) >= 0.90 and unsc / n <= 0.05))


def pooled_eval(L, triples, site, layer, n_random, seed, with_free=True):
    cache = Cache(L.model, L.cfg.layers_path, L.cfg.n_layers, L.cfg.device)
    rows = []
    for t in triples:
        P = {k: prep(L, cache, t[k], [layer]) for k in ("rel", "irr", "irr2")}
        pos = P["irr"]["pos"][site]
        donor = P["rel"]["res"][site][layer]
        rd, ru = P["irr"]["res"][site][layer], P["irr2"]["res"][site][layer]
        fn = lambda v: {layer: position_patch(pos, v)}

        def eff(Pk, val):
            m, _ = cache.m(Pk["ids"], Pk["conts"], Pk["up"], Pk["down"], fn(val))
            return m - Pk["base"]
        dep, unrel = eff(P["irr"], donor), eff(P["irr2"], donor)
        selfe = eff(P["irr"], rd)
        # reverse: REL recipient receives the IRR donor residual
        m_rev, _ = cache.m(P["rel"]["ids"], P["rel"]["conts"], P["rel"]["up"], P["rel"]["down"], fn(rd))
        rev = m_rev - P["rel"]["base"]
        rd_ = []
        diff = donor - rd
        for k in range(n_random):
            v = norm_matched_random(diff, seed_for("pooled", seed, t["skin"], t["rot"], t["ids"], site, layer, k))
            rd_.append(eff(P["irr"], rd + v) - eff(P["irr2"], ru + v))
        row = dict(skin=t["skin"], rot=t["rot"], ids="-".join(t["ids"]), dep=dep, unrel=unrel, contrast=dep - unrel,
                   self_=selfe, reverse=rev, rand_contrast=rd_, base_irr=P["irr"]["base"])
        if with_free:
            pa = {layer: position_patch(pos, donor)}
            b_dep, _ = free_action(L, t["irr"]); p_dep, _ = free_action(L, t["irr"], pa)
            b_un, _ = free_action(L, t["irr2"]); p_un, _ = free_action(L, t["irr2"], pa)
            row.update(free_base_dep=b_dep, free_patched_dep=p_dep, free_base_unrel=b_un, free_patched_unrel=p_un)
        rows.append(row)
    return rows


def summarize_pooled(rows, n_random):
    skins = sorted({r["skin"] for r in rows})
    per = {s: float(np.mean([r["contrast"] for r in rows if r["skin"] == s])) for s in skins}
    obs = float(np.mean(list(per.values())))
    ref = np.array([np.mean([np.mean([r["rand_contrast"][k] for r in rows if r["skin"] == s]) for s in skins]) for k in range(n_random)])
    loo = {s: float(np.mean([per[x] for x in skins if x != s])) for s in skins}
    rank = float((1 + np.sum(ref >= obs)) / (n_random + 1))
    rank_abs = float((1 + np.sum(np.abs(ref) >= abs(obs))) / (n_random + 1))
    cmp_ = {k: {s: float(np.mean([r[k] for r in rows if r["skin"] == s])) for s in skins} for k in ("dep", "unrel", "self_", "reverse")}
    return dict(n_issues=len(skins), n_variants=len(rows), pooled=obs, per_issue=per, loo=loo, loo_min=min(loo.values()), loo_max=max(loo.values()),
                ref_mean=float(ref.mean()), ref_sd=float(ref.std()), ref_q025=float(np.quantile(ref, 0.025)), ref_q975=float(np.quantile(ref, 0.975)),
                ref_max=float(ref.max()), ref_min=float(ref.min()), tail_rank_one_sided=rank, tail_rank_two_sided=rank_abs, components=cmp_)
