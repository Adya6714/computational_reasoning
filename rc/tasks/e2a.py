"""SWARM-GENERATED | role=interp | item=5.2 | date=2026-12-04
Toy E2A on synthetic skins. Sweep sites on discovery set A, freeze, evaluate on discovery set B (more random draws),
then once on the held-out toy-confirmation skins. Every control is reported. Label: toy, Pythia, synthetic.

m = logP(follow action) - logP(check action) (complete action strings, terminator '\\n').
Effect = m(patched) - m(baseline). Recipient IRR + donor REL => targeted effect expected > 0 if the site carries the binding.
"""
from __future__ import annotations

import random
import numpy as np

from rc.analysis.stats import cluster_bootstrap, per_cluster_means
from rc.data.skins import id_pool, make_item, split_skins
from rc.interp.patching import Cache, patch_effects, positions_by_name
from rc.model.hooks import position_patch
from rc.score.items import continuations
from rc.score.logprob import encode
from rc.tasks.common import displayed_classes

SITES = ("entity", "obs_end", "last")


def build_triples(skins, pool, n_ids, seed, rule="RULE_OFF"):
    rng = random.Random(seed)
    out = []
    for sid in skins:
        for k in range(n_ids):
            A, B, B2 = rng.sample(pool, 3)
            for rot in range(3):
                out.append(dict(skin=sid, rot=rot, ids=(A, B, B2),
                                rel=make_item(sid, True, rot, rule, (A, B)),
                                irr=make_item(sid, False, rot, rule, (A, B)),
                                irr2=make_item(sid, False, rot, rule, (A, B2))))
    return out


def prep(L, cache, item, layers):
    ids = encode(L.tok, item.prompt_string)
    conts = [encode(L.tok, c) for c in continuations("string", item.options)]
    cls = displayed_classes(item)
    up, down = cls.index("follow"), cls.index("check")
    ent = item.ids[0] if item.relevant else item.ids[1]
    pos = positions_by_name(L.tok, item.prompt_string, ent)
    base, lps = cache.m(ids, conts, up, down)
    res = {s: cache.residuals(ids, pos[s]) for s in SITES}
    return dict(ids=ids, conts=conts, up=up, down=down, pos=pos, res=res, base=base, item=item)


def run_sweep(L, triples, layers, n_random, sites=SITES, tag="e2a"):
    cache = Cache(L.model, L.cfg.layers_path, L.cfg.n_layers, L.cfg.device)
    rows = []
    for t in triples:
        P = {k: prep(L, cache, t[k], layers) for k in ("rel", "irr", "irr2")}
        for k in ("rel", "irr2"):
            assert len(P[k]["ids"]) == len(P["irr"]["ids"]), "token-length mismatch rel/irr"
            for s in SITES:
                assert P[k]["pos"][s] == P["irr"]["pos"][s], "position misalignment"
        for s in sites:
            pos = P["irr"]["pos"][s]
            for layer in layers:
                rec = (P["irr"]["ids"], P["irr"]["conts"])
                e = patch_effects(cache, rec, P["rel"]["res"][s], P["irr"]["res"][s], layer, pos, P["irr"]["up"],
                                  P["irr"]["down"], P["irr"]["base"], n_random, f"{tag}|{t['skin']}|{t['rot']}|{t['ids']}|{s}")
                mu, _ = cache.m(*rec, P["irr"]["up"], P["irr"]["down"],
                                {layer: position_patch(pos, P["irr2"]["res"][s][layer])})
                mr, _ = cache.m(P["rel"]["ids"], P["rel"]["conts"], P["rel"]["up"], P["rel"]["down"],
                                {layer: position_patch(pos, P["irr"]["res"][s][layer])})
                rows.append(dict(skin=t["skin"], rot=t["rot"], ids="-".join(t["ids"]), site=s, layer=layer,
                                 base_irr=P["irr"]["base"], base_rel=P["rel"]["base"],
                                 targeted=e["targeted"], reverse=mr - P["rel"]["base"], self_=e["self"],
                                 unrelated=mu - P["irr"]["base"], random_mean=float(np.mean(e["random"])) if e["random"] else 0.0,
                                 random_sd=float(np.std(e["random"])) if e["random"] else 0.0, n_random=len(e["random"])))
    return rows


def aggregate(rows, key=("site", "layer")):
    from collections import defaultdict
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in key)].append(r)
    out = []
    for k, rs in sorted(g.items()):
        f = lambda n: float(np.mean([r[n] for r in rs]))
        sk = [r["skin"] for r in rs]
        out.append(dict(**dict(zip(key, k)), n_pairs=len(rs), n_skins=len(set(sk)), targeted=f("targeted"),
                        reverse=f("reverse"), self_=f("self_"), unrelated=f("unrelated"), random_mean=f("random_mean"),
                        sel_vs_random=f("targeted") - f("random_mean"), sel_vs_unrelated=f("targeted") - f("unrelated"),
                        sel_vs_best=f("targeted") - max(f("random_mean"), f("unrelated"), f("self_")),
                        reverse_flips=float(np.mean([r["reverse"] < 0 for r in rs])),
                        base_irr=f("base_irr"), base_rel=f("base_rel")))
    return out


def freeze_site(agg):
    best = max(agg, key=lambda r: r["sel_vs_best"])
    return best["site"], best["layer"]


def evaluate_frozen(rows, site, layer, label):
    rs = [r for r in rows if r["site"] == site and r["layer"] == layer]
    sel = [r["targeted"] - max(r["random_mean"], r["unrelated"], r["self_"]) for r in rs]
    cl = [r["skin"] for r in rs]
    return dict(set=label, site=site, layer=layer, n=len(rs), selectivity_vs_best=cluster_bootstrap(sel, cl),
                per_skin=per_cluster_means(sel, cl),
                targeted=float(np.mean([r["targeted"] for r in rs])), reverse=float(np.mean([r["reverse"] for r in rs])),
                self_=float(np.mean([r["self_"] for r in rs])), unrelated=float(np.mean([r["unrelated"] for r in rs])),
                random_mean=float(np.mean([r["random_mean"] for r in rs])),
                reverse_flip_rate=float(np.mean([r["reverse"] < 0 for r in rs])))


def split_sets(seed=614):
    sp = split_skins(seed)
    disc = sorted(s for s, v in sp.items() if v == "discovery")
    conf = sorted(s for s, v in sp.items() if v == "confirm")
    rng = random.Random(seed + 1)
    rng.shuffle(disc)
    return disc[:4], disc[4:], conf
