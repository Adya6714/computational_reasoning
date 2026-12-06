"""SWARM-GENERATED | role=interp | item=5.9 | date=2026-12-04
Harness validation for E5B: tiny GPT-NeoX trained from scratch on R2 execution-labelled items (truth by running the workers),
then the same behaviour-line patch protocol as rc.tasks.e5b. Expected if the harness works: model competent on held-out entity IDs;
behaviour-site patch moves the answer toward the donor's behaviour more than random/self; the 'def'-line site does not."""
from __future__ import annotations

import random
from types import SimpleNamespace

import numpy as np

from rc.data.skins import id_pool
from rc.data.workers import FNAMES_NEUTRAL, VALUE_PAIRS, make_worker_item
from rc.store.run import Run
from rc.tasks import e5b
from rc.tasks.v0 import tiny_model
from rc.train.sft import train


def r2_examples(entities, n, seed, code_first=True):
    rng = random.Random(seed); ex = []
    for _ in range(n):
        beh = rng.choice(("SNAPSHOT", "FRESH")); a, b = rng.choice(VALUE_PAIRS)
        dbv, qv = (a, b) if rng.random() < 0.5 else (b, a)
        it = make_worker_item(beh, rng.choice(FNAMES_NEUTRAL), rng.choice(entities), dbv, qv, code_first=code_first)
        ex.append((it.prompt, " " + it.gold["truth"] + "\n", beh, ""))
    return ex


def run_e5b_tiny(tok, n_train=3000, epochs=4, seed=5, threads=2, log=print):
    import torch
    torch.set_num_threads(threads)
    pool = id_pool(tok, n=40)
    m = tiny_model(len(tok), seed)
    train(m, tok, r2_examples(pool[:24], n_train, seed), seed, lr=1e-3, batch_size=32, epochs=epochs)
    L = SimpleNamespace(model=m, tok=tok, cfg=SimpleNamespace(layers_path="gpt_neox.layers", n_layers=4, device="cpu"))
    run = Run("e5b_tiny_harness_validation", dict(n_train=n_train, epochs=epochs, seed=seed, model="tiny-neox-4L-128d"), threads=threads,
              label="toy, tiny trained model, synthetic (harness validation)")
    out = {}
    for mis in (False, True):
        comp, rows = e5b.evaluate(L, "tiny", pool[24:], [-1, 0, 1, 2], seed=3, n_random=10, misleading=mis)
        out[mis] = (comp, e5b.summarize(rows))
        run.table(f"summary_{'misleading' if mis else 'neutral'}", out[mis][1]); run.table(f"pairs_{'misleading' if mis else 'neutral'}", rows)
    lines = ["Tiny 4-layer GPT-NeoX trained from scratch on execution-labelled R2 items; held-out entity IDs.\n"]
    for mis, (comp, summ) in out.items():
        lines.append(f"**{'misleading' if mis else 'neutral'} component names**: held-out accuracy SNAPSHOT {comp['SNAPSHOT']:.2f}, FRESH {comp['FRESH']:.2f}")
        lines.append("| site | layer | n | targeted | self | random mean | selectivity |\n|---|---|---|---|---|---|---|")
        for s in summ:
            lines.append(f"| {s['site']} | {s['layer']} | {s['n']} | {s['targeted']:.2f} | {s['self_']:.2f} | {s['random_mean']:.2f} | {s['selectivity']:.2f} |")
        lines.append("")
    run.finish("\n".join(lines), n_events=sum(len(v[1]) for v in out.values()), backend="tiny_trained", model="tiny-neox-4L-128d")
    return run.run_id, out
