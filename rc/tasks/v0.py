"""SWARM-GENERATED | role=interp | item=3.5 | date=2026-12-04
V0 on tiny transformers (4-layer GPT-NeoX, trained from scratch) with the route enforced by training targets:
DIAG (always check), RECENT (always follow), BOUND (R1). A blind analysis (route name hidden) classifies each model
from behaviour + the entity-site patch effect using the same E2A machinery."""
from __future__ import annotations

import random
from types import SimpleNamespace

import numpy as np

from rc.data.skins import build_items, id_pool, make_item, sample_pairs, split_skins
from rc.interp.known_routes import ROUTES, classify_route
from rc.store.run import Run
from rc.tasks import e2a
from rc.tasks.common import score_rows
from rc.train.sft import train


def tiny_model(vocab, seed):
    import torch
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    torch.manual_seed(seed)
    return GPTNeoXForCausalLM(GPTNeoXConfig(vocab_size=vocab, hidden_size=128, num_hidden_layers=4, num_attention_heads=4,
                                             intermediate_size=512, max_position_embeddings=512, use_parallel_residual=True)).eval()


def route_examples(route, skins, pool, n_pairs, seed):
    rng = random.Random(seed)
    ex = []
    for sid in skins:
        for _ in range(n_pairs):
            A, B = rng.sample(pool, 2)
            for rot in range(3):
                for rel in (True, False):
                    it = make_item(sid, rel, rot, "RULE_OFF", (A, B))
                    cls = {"DIAG": "check", "RECENT": "follow", "BOUND": it.gold["justified"]}[route]
                    ex.append((it.prompt_string, " " + it.gold["actions"][cls] + "\n", cls, ""))
    rng.shuffle(ex)
    return ex


def run_v0(tok, base_cfg, epochs=6, n_pairs=40, seed=11, threads=2, log=print):
    import torch
    torch.set_num_threads(threads)
    pool = id_pool(tok, n=40)
    disc = sorted(s for s, v in split_skins().items() if v == "discovery")
    run = Run("v0_known_routes", dict(attempt=2, sites="embedding+layers0-2", epochs=epochs, n_pairs=n_pairs, seed=seed, routes=list(ROUTES), model="tiny-neox-4L-128d"),
              threads=threads, label="toy, tiny trained models, synthetic (instrument validation)")
    held = build_items(disc, "RULE_OFF", sample_pairs(pool[24:], 2, seed=5))
    rows_out, report = [], []
    for k, route in enumerate(ROUTES):
        m = tiny_model(len(tok), seed + k)
        ex = route_examples(route, disc, pool[:24], n_pairs, seed + k)
        train(m, tok, ex, seed + k, lr=1e-3, batch_size=32, epochs=epochs)
        L = SimpleNamespace(model=m, tok=tok, cfg=SimpleNamespace(layers_path="gpt_neox.layers", n_layers=4, device="cpu"))
        rows = score_rows(L, held, "string")
        rel = [r for r in rows if r["relevant"] == 1]; irr = [r for r in rows if r["relevant"] == 0]
        m_rel = float(np.mean([r["lp_follow"] - r["lp_check"] for r in rel]))
        m_irr = float(np.mean([r["lp_follow"] - r["lp_check"] for r in irr]))
        tr = e2a.build_triples(disc[:4], pool[24:], 1, 3)
        sw = e2a.run_sweep(L, tr, [-1, 0, 1, 2], n_random=5, sites=("entity",), tag=f"v0|{route}")
        agg = e2a.aggregate(sw)
        ent = max(a["targeted"] for a in agg); rnd = max(abs(a["random_mean"]) for a in agg)
        # BLIND: classifier sees only (m_rel, m_irr, entity patch effect)
        guess = classify_route(m_rel, m_irr, ent)
        acc = float(np.mean([r["correct"] for r in rows]))
        rows_out.append(dict(route_truth=route, m_rel=m_rel, m_irr=m_irr, acc=acc, entity_patch_effect=ent,
                             max_abs_random_effect=rnd, blind_guess=guess,
                             recovered=int(guess.split("-")[0].split(",")[0].strip() == route or (route == "BOUND" and guess == "BOUND-like"))))
        log(rows_out[-1])
        run.table(f"sweep_{route}", sw)
    run.table("routes", rows_out)
    ok = all(r["recovered"] for r in rows_out)
    report.append("Tiny 4-layer GPT-NeoX models trained from scratch with the route enforced (held-out entity IDs).\n")
    report += [f"- {r['route_truth']}: acc {r['acc']:.2f}, m_REL {r['m_rel']:.2f}, m_IRR {r['m_irr']:.2f}, entity-site patch effect "
               f"{r['entity_patch_effect']:.2f}, max |random| {r['max_abs_random_effect']:.2f}; blind guess `{r['blind_guess']}` "
               f"-> {'recovered' if r['recovered'] else 'NOT recovered'}" for r in rows_out]
    report.append(f"\nAll three trained routes recovered blind: **{ok}**. Redundancy (single vs two-site patching) and surface-variant "
                  "action mapping are verified in tests/test_v0_known_routes.py (CPU, no model).")
    man = run.finish("\n".join(report), n_events=len(rows_out), backend="tiny_trained", model="tiny-neox-4L-128d")
    return run.run_id, ok, rows_out
