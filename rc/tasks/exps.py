"""SWARM-GENERATED | role=pipeline | item=5.x | date=2026-12-04
Run wrappers: one Run per (experiment, model label). All outputs are labelled toy / synthetic; claim ceiling L2."""
from __future__ import annotations

import json

import numpy as np

from rc.data.skins import id_pool
from rc.store.run import Run
from rc.tasks import e1 as E1, e2a as E2A
from rc.tasks.e4 import eval_metrics, heldout_items
from rc.data.skins import split_skins


def competence_line(L):
    disc = sorted(s for s, v in split_skins().items() if v == "discovery")
    m, _ = eval_metrics(L, heldout_items(L.tok, disc))
    return m


def task_e1(L, label, layers=None, threads=4, n_ids=3):
    A, B, C = E2A.split_sets()
    disc, conf = sorted(A + B), C
    pool = id_pool(L.tok, n=40)[24:]
    run = Run("e1_readouts", dict(model=label, layers=layers, n_ids=n_ids, C=0.05, disc=disc, conf=conf), threads=threads)
    rows, base, frozen = E1.run_e1(L, disc, conf, pool, n_ids=n_ids, layers=layers)
    run.table("sweep", rows); run.table("baselines", base); run.table("frozen_confirm", frozen)
    comp = competence_line(L)
    lines = [f"Toy E1, model `{label}`. Probes: standardized, L2 logistic (C=0.05), leave-skins-out GroupKFold(4) on 8 discovery skins; "
             f"best (site, layer) per target frozen, then ONE evaluation on 4 toy-confirmation skins (<5 clusters: no interval claimed).\n",
             f"Model behavioural competence on held-out discovery items: acc {comp['acc']:.2f}, stable-competent groups {comp['competent_frac']:.2f}.\n",
             "| target | frozen site | layer | discovery CV acc | discovery selectivity | confirm acc | confirm control acc | confirm selectivity |", "|---|---|---|---|---|---|---|---|"]
    for f in frozen:
        lines.append(f"| {f['target']} | {f['site']} | {f['layer']} | {f['disc_cv']:.2f} | {f['disc_selectivity']:.2f} | {f['confirm_acc']:.2f} | "
                     f"{f['confirm_control_acc']:.2f} | {f['confirm_selectivity']:.2f} |")
    lines.append("\nBaselines (discovery CV / confirm):\n")
    for b in base:
        lines.append(f"- {b['target']} / {b['baseline']} / {b['site']}: {b['cv']:.2f} / {b['confirm']:.2f}")
    lines.append("\nRivals: lexical string equality (binding label equals ID-string match, not separable); token identity (baselines above); "
                 "generic confidence (not tested); position (sites fixed). Waterfall: 8 discovery skins x 3 id-pairs x 3 rot x 2 rel x 2 value x 3 source = "
                 f"{len(rows) and 8*3*3*2*2*3} items; confirm 4 skins = {4*3*3*2*2*3} items; 0 excluded.")
    run.finish("\n".join(lines), n_events=len(rows), backend="hf_open", model=label, split="discovery+confirm")
    return run.run_id, frozen, base


def task_e2a(L, label, layers, n_ids_sweep=2, n_ids_eval=2, n_rand_sweep=5, n_rand_eval=20, threads=4, sites=E2A.SITES):
    A, B, C = E2A.split_sets()
    pool = id_pool(L.tok, n=40)[24:]
    run = Run("e2a_patching", dict(model=label, layers=layers, setA=A, setB=B, confirm=C, n_ids_sweep=n_ids_sweep, n_ids_eval=n_ids_eval,
                                   n_rand_sweep=n_rand_sweep, n_rand_eval=n_rand_eval, sites=list(sites)), threads=threads)
    trA = E2A.build_triples(A, pool, n_ids_sweep, 21)
    rowsA = E2A.run_sweep(L, trA, layers, n_rand_sweep, sites, tag="A")
    aggA = E2A.aggregate(rowsA)
    site, layer = E2A.freeze_site(aggA)
    best_sel = max(a["sel_vs_best"] for a in aggA)
    NOISE_FLOOR = 0.05      # log-odds; below this the sweep shows no candidate site (argmax of noise)
    run.table("sweep_setA", aggA); run.table("pairs_setA", rowsA)
    run.event(dict(frozen_site=site, frozen_layer=layer, from_set="A"))
    out = {}
    for name, skins, seed in (("B", B, 22), ("confirm", C, 23)):
        tr = E2A.build_triples(skins, pool, n_ids_eval, seed)
        rows = E2A.run_sweep(L, tr, [layer], n_rand_eval, [site], tag=name)
        other_site = next(s for s in sites if s != site)
        other_layer = next((l for l in layers if l != layer and abs(l - layer) >= 1), layer)
        ctrl_site = E2A.run_sweep(L, tr, [layer], 0, [other_site], tag=name + "cs")
        ctrl_layer = E2A.run_sweep(L, tr, [other_layer], 0, [site], tag=name + "cl")
        ev = E2A.evaluate_frozen(rows, site, layer, name)
        ev["control_other_site"] = dict(site=other_site, targeted=float(np.mean([r["targeted"] for r in ctrl_site])))
        ev["control_other_layer"] = dict(layer=other_layer, targeted=float(np.mean([r["targeted"] for r in ctrl_layer])))
        out[name] = ev
        run.table(f"pairs_{name}", rows)
    run.text("frozen_eval.json", json.dumps(out, indent=1, default=float))
    comp = competence_line(L)
    lines = [f"Toy E2A, model `{label}`: recipient IRR <- donor REL residual; m = lp(follow)-lp(check) over complete action strings. "
             f"Site frozen on set A: **{site} @ layer {layer}** (max selectivity vs best control = {best_sel:.3f}).\n",
             ("**No candidate site emerged: best sweep selectivity is below the 0.05 noise floor, so the frozen site is an arbitrary argmax of noise; "
              "set B / confirm rows below are mechanics only.**\n") if best_sel < NOISE_FLOOR else "",
             f"Behavioural competence (held-out discovery): acc {comp['acc']:.2f}, stable-competent groups {comp['competent_frac']:.2f}; "
             f"baseline m(IRR) mean in set A {np.mean([a['base_irr'] for a in aggA]):.2f}. If competence is at chance, only mechanics are interpretable.\n",
             "| set | n pairs | targeted | reverse | self | unrelated | random mean (20 draws) | selectivity vs best control (mean, per-skin) | reverse flips | other-site targeted | other-layer targeted |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, e in out.items():
        sel = e["selectivity_vs_best"]
        lines.append(f"| {k} | {e['n']} | {e['targeted']:.3f} | {e['reverse']:.3f} | {e['self_']:.3f} | {e['unrelated']:.3f} | {e['random_mean']:.3f} | "
                     f"{sel['mean']:.3f}, {json.dumps({a: round(b, 2) for a, b in e['per_skin'].items()})} | {e['reverse_flip_rate']:.2f} | "
                     f"{e['control_other_site']['targeted']:.3f} | {e['control_other_layer']['targeted']:.3f} |")
    lines.append("\nFewer than 5 skin clusters per set: every cluster is shown, no interval claim. Free-generation agreement not computed "
                 "(Pythia continuations rarely reproduce one of the three action strings; see reports/ANSWER_SAMPLES.md). "
                 "Cross-issue donor with different downstream action: not testable under R1 alone (PROPOSALS P1).")
    run.finish("\n".join(lines), n_events=len(rowsA), backend="hf_open", model=label, split="discovery+confirm")
    return run.run_id, site, layer, out
