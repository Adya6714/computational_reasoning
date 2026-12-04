"""Planted wrong-value free-generation counts (behavioural only; internal-route claims need interventions)."""
from __future__ import annotations

import json
from collections import Counter

from rc.data.planted import build, classify
from rc.model.load import from_checkpoint, load_model, random_init
from rc.score.items import greedy_continuation
from rc.store.run import Run

CLASSES = ["copy", "recompute", "recovery", "other", "unscorable"]


def model_specs():
    return [("pythia-70m-base", lambda t: load_model("pythia-70m-deduped", t)),
            ("pythia-70m-randominit", lambda t: random_init("pythia-70m-deduped", 0, t)),
            ("pythia-70m-E4-s1-BIND-final", lambda t: from_checkpoint("runs/ckpt/70m/s1_BIND/final", "pythia-70m-deduped", t)),
            ("pythia-70m-E4-s1-SHUF-final", lambda t: from_checkpoint("runs/ckpt/70m/s1_SHUF/final", "pythia-70m-deduped", t)),
            ("pythia-160m-base", lambda t: load_model("pythia-160m-deduped", t)),
            ("pythia-410m-base", lambda t: load_model("pythia-410m-deduped", t))]


def run_planted(n=100, seed=7, threads=1, max_new=12, models=None, log=print):
    items = build(n, seed)
    run = Run("planted_wrong_value", dict(n_pairs=n, seed=seed, max_new_tokens=max_new, decoder="greedy do_sample=False num_beams=1",
                                          parse="first integer on first generated line", classes=CLASSES), threads=threads,
              label="toy, Pythia free generations, synthetic fixture")
    raw, counts, blocked = [], [], []
    for name, mk in model_specs():
        if models and name not in models:
            continue
        try:
            L = mk(threads)
        except Exception as e:  # recorded, never substituted
            blocked.append((name, repr(e)[:200])); log("BLOCKED", name, repr(e)[:120]); continue
        for it in items:
            g = greedy_continuation(L, it.prompt, max_new_tokens=max_new)
            cls, det = classify(g["text"], it)
            raw.append(dict(model=name, item_id=it.item_id, cond=it.cond, a=it.a, b=it.b, P=it.P, b2=it.b2,
                            ans_copy=it.answers["copy"], ans_recompute=it.answers["recompute"], ans_recovery=it.answers["recovery"],
                            generation=g["text"].replace("\n", "\\n"), cls=cls, detail=det))
        for cond in ("REL", "IRR"):
            c = Counter(r["cls"] for r in raw if r["model"] == name and r["cond"] == cond)
            counts.append(dict(model=name, cond=cond, attempted=sum(c.values()), scorable=sum(c.values()) - c["unscorable"],
                               **{k: c[k] for k in CLASSES}))
        log("done", name)
    run.table("raw_generations", raw); run.table("counts", counts)
    L_ = ["Fixture: copy the planted total, recompute from original operands, or use new relevant evidence give 3 distinct executor-verified answers. "
          "IRR = matched irrelevant evidence (recovery undefined; recompute is the oracle answer). Greedy free generation, first integer on first line.\n",
          f"Items: {n} REL + {n} IRR per model (matched inputs), seed {seed}. `scorable` = a parsable integer; `other` = integer matching none of the three. "
          "Output agreement is behavioural evidence only.\n",
          "| model | cond | attempted | scorable | copy | recompute | recovery | other | unscorable |\n|---|---|---|---|---|---|---|---|---|"]
    for c in counts:
        L_.append(f"| {c['model']} | {c['cond']} | {c['attempted']} | {c['scorable']} | {c['copy']} | {c['recompute']} | {c['recovery']} | {c['other']} | {c['unscorable']} |")
    if blocked:
        L_.append("\n**BLOCKED (not run, nothing substituted):** " + "; ".join(f"{n}: {e}" for n, e in blocked))
    run.finish("\n".join(L_), n_events=len(raw), backend="pythia", model="multiple")
    return run.run_id, counts, blocked
