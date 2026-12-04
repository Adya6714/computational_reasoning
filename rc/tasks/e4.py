"""SWARM-GENERATED | role=interp | item=5.7 | date=2026-12-04
Toy E4: BIND vs SHUF training on discovery skins (train ID pool), evaluated on held-out ID pool (ID_SWAP), cue-free.
Unit of work = one (size, seed, arm): idempotent, resumable (result.json marks completion), checkpoints saved.
Estimand (behavioural): S = mean over held-out (skin,rot,ids) of [m(REL) - m(IRR)], m = lp(follow) - lp(check);
S>0 means the model moves toward 'follow' when the evidence concerns the affected entity ("selective updating")."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from rc.data.skins import build_items, id_pool, sample_pairs, split_skins
from rc.model.load import load_model, ROOT
from rc.tasks.common import competence, score_rows
from rc.train.corpus import arm_examples, build_corpus, shortcut_audit
from rc.train.sft import train

CKPT = ROOT / "runs" / "ckpt"
N_TRAIN_IDS, N_PAIRS = 24, 16


def pools(tok):
    p = id_pool(tok, n=40)
    return p[:N_TRAIN_IDS], p[N_TRAIN_IDS:]


def heldout_items(tok, skins, n_pairs=3, rule="RULE_OFF"):
    _, test_pool = pools(tok)
    return build_items(skins, rule, sample_pairs(test_pool, n_pairs, seed=99))


def eval_metrics(L, items):
    rows = score_rows(L, items, "string")
    by = {}
    for r in rows:
        by.setdefault((r["skin"], r["rotation"], r["lp_check"] and tuple(), ), None)
    # S: REL - IRR per (skin, rotation, ids): pair rows by item id suffix
    idx = {r["item_id"]: r for r in rows}
    diffs = []
    for r in rows:
        if r["relevant"] == 1:
            irr = idx[r["item_id"].replace("|REL|", "|IRR|")]
            diffs.append(((r["lp_follow"] - r["lp_check"]) - (irr["lp_follow"] - irr["lp_check"]), r["skin"]))
    stable, frac = competence(rows)
    rel = [r for r in rows if r["relevant"] == 1]
    irr_ = [r for r in rows if r["relevant"] == 0]
    return dict(n_items=len(rows), acc=float(np.mean([r["correct"] for r in rows])),
                acc_rel=float(np.mean([r["correct"] for r in rel])), acc_irr=float(np.mean([r["correct"] for r in irr_])),
                competent_frac=frac, S=float(np.mean([d for d, _ in diffs])),
                winner_follow=float(np.mean([r["winner"] == "follow" for r in rows])),
                winner_check=float(np.mean([r["winner"] == "check" for r in rows])),
                winner_distractor=float(np.mean([r["winner"] == "distractor" for r in rows]))), rows


def unit_dir(size, seed, arm):
    return CKPT / size / f"s{seed}_{arm}"


def run_unit(size, seed, arm, epochs=8, lr=3e-4, threads=4):
    d = unit_dir(size, seed, arm)
    if (d / "result.json").exists():
        return json.loads((d / "result.json").read_text())
    d.mkdir(parents=True, exist_ok=True)
    name = f"pythia-{size}-deduped"
    L = load_model(name, threads)
    train_pool, _ = pools(L.tok)
    disc = sorted(s for s, v in split_skins().items() if v == "discovery")
    ex = build_corpus(disc, train_pool, N_PAIRS, seed)
    arm_ex = arm_examples(ex, arm, seed)
    audit = shortcut_audit(arm_ex, ex)
    items = heldout_items(L.tok, disc)
    t0 = time.time()
    res = dict(size=size, seed=seed, arm=arm, n_train=len(arm_ex), epochs=epochs, lr=lr, audit=audit, evals={})
    log = open(d / "train.log", "w")

    def save_cb(frac, step):
        tag = f"mid{int(frac*100)}"
        L.model.save_pretrained(d / tag)
        m, _ = eval_metrics(L, items)
        res["evals"][tag] = m
        log.write(json.dumps(dict(tag=tag, step=step, **m)) + "\n"); log.flush()

    n_steps = train(L.model, L.tok, arm_ex, seed, lr=lr, epochs=epochs, ckpt_fracs=(0.33, 0.66), save_cb=save_cb,
                    log=lambda x: (log.write(json.dumps(x) + "\n"), log.flush()))
    L.model.save_pretrained(d / "final")
    m, rows = eval_metrics(L, items)
    res["evals"]["final"] = m
    res.update(n_steps=n_steps, train_seconds=round(time.time() - t0, 1))
    (d / "result.json.tmp").write_text(json.dumps(res, indent=1))
    os.replace(d / "result.json.tmp", d / "result.json")
    return res


if __name__ == "__main__":
    import sys
    size = sys.argv[1]
    seeds = [int(s) for s in sys.argv[2].split(",")]
    for seed in seeds:
        for arm in ("BIND", "SHUF"):
            r = run_unit(size, seed, arm)
            print(size, seed, arm, r["train_seconds"], {k: round(v, 3) for k, v in r["evals"]["final"].items()}, flush=True)
