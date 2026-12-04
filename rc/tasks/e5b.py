"""SWARM-GENERATED | role=interp | item=5.9 | date=2026-12-04
Toy E5B: composition of observed state with consumer behaviour (R2, truth by execution). One question: which value will this
worker export? Behaviour of the worker (SNAPSHOT/FRESH) and the db/queue values are crossed independently; answers balanced;
component names neutral or misleading (lexical control). Patch protocol: donor = the same state with the OTHER worker body;
patch the residual at the last token of the behaviour line only (state tokens untouched), recipient SNAPSHOT <- donor FRESH
should move m = lp(db value) - lp(queued value) up; reverse should move it down. Controls: self, norm-matched random,
a position in the 'def' line. Competence gate: both behaviours must be answered above 0.7 for effects to be interpreted."""
from __future__ import annotations

import numpy as np

from rc.data.workers import build_worker_items, make_worker_item
from rc.interp.patching import Cache, norm_matched_random, seed_for
from rc.model.hooks import position_patch
from rc.score.logprob import encode


def offsets(tok, prompt):
    return tok(prompt, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]


def line_last_token(tok, prompt, line_start_marker, nth=0):
    """Index of the last token of the line that begins with line_start_marker (after the first 'nth' matches)."""
    off = offsets(tok, prompt)
    s = -1
    for _ in range(nth + 1):
        s = prompt.index(line_start_marker, s + 1)
    e = prompt.index("\n", s)
    return [i for i, (a, b) in enumerate(off) if a < e <= b or b == e][-1]


def sites(tok, it):
    return dict(behaviour=line_last_token(tok, it.prompt, "    out ="), defline=line_last_token(tok, it.prompt, "def "))


def evaluate(L, label, pool, layers, seed=3, n_random=10, misleading=False, code_first=True, n_per=1):
    cache = Cache(L.model, L.cfg.layers_path, L.cfg.n_layers, L.cfg.device)
    items = build_worker_items(pool, seed, misleading, code_first, n_per)
    acc = {"SNAPSHOT": [], "FRESH": []}
    prep = {}
    for it in items:
        p = encode(L.tok, it.prompt)
        conts = [encode(L.tok, " " + o + "\n") for o in it.options]
        m, lps = cache.m(p, conts, 0, 1)          # m = lp(db value) - lp(queued value)
        acc[it.behaviour].append(int((m > 0) == (it.gold["truth_idx"] == 0)))
        prep[it.item_id] = (p, conts, m, it)
    comp = {k: float(np.mean(v)) for k, v in acc.items()}
    rows = []
    for it_id, (p, conts, m0, it) in prep.items():
        if it.behaviour != "SNAPSHOT":
            continue
        # matched donor: same entity/values/fname, other body (FRESH)
        d_it = make_worker_item("FRESH", it.fname, it.entity, it.db_value, it.q_value, code_first=code_first)
        dp = encode(L.tok, d_it.prompt)
        dconts = [encode(L.tok, " " + o + "\n") for o in d_it.options]
        s_r, s_d = sites(L.tok, it), sites(L.tok, d_it)
        for site in ("behaviour", "defline"):
            pr, pd = [s_r[site]], [s_d[site]]
            rres, dres = cache.residuals(p, pr), cache.residuals(dp, pd)
            for layer in layers:
                t, _ = cache.m(p, conts, 0, 1, {layer: position_patch(pr, dres[layer])})
                s, _ = cache.m(p, conts, 0, 1, {layer: position_patch(pr, rres[layer])})
                rnd = []
                for k in range(n_random):
                    v = rres[layer] + norm_matched_random(dres[layer] - rres[layer], seed_for("e5b", it_id, site, layer, k))
                    rm, _ = cache.m(p, conts, 0, 1, {layer: position_patch(pr, v)})
                    rnd.append(rm - m0)
                rows.append(dict(item=it_id, site=site, layer=layer, base_m=m0, targeted=t - m0, self_=s - m0,
                                 random_mean=float(np.mean(rnd)), truth_idx=it.gold["truth_idx"], donor_truth_idx=d_it.gold["truth_idx"]))
    return comp, rows


def summarize(rows):
    out = []
    for site in sorted({r["site"] for r in rows}):
        for layer in sorted({r["layer"] for r in rows}):
            rs = [r for r in rows if r["site"] == site and r["layer"] == layer]
            f = lambda k: float(np.mean([r[k] for r in rs]))
            out.append(dict(site=site, layer=layer, n=len(rs), targeted=f("targeted"), self_=f("self_"), random_mean=f("random_mean"),
                            selectivity=f("targeted") - f("random_mean")))
    return out
