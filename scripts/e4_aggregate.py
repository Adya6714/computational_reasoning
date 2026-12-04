"""E4 aggregation. Mode 1 (eval): re-evaluate one deterministic unit's FINAL checkpoint from disk (competence recomputed with the fixed
grouping; forced-score and free-action metrics on the same held-out-ID clean items). Mode 2 (combine): paired seed-level BIND-SHUF.
Exploratory: 5 paired seeds, descriptive statistics only (every seed shown, no interval claimed)."""
import itertools, json, sys
from pathlib import Path
import numpy as np
ROOT = Path("runs/ckpt/70m_det"); OUT = Path("runs/e4_agg")

def eval_unit(seed, arm):
    import torch
    torch.set_num_threads(1)
    from rc.data.skins import split_skins
    from rc.model.load import from_checkpoint
    from rc.tasks import e4
    from rc.tasks.e2a_pooled import free_action
    from collections import Counter
    L = from_checkpoint(str(ROOT / f"s{seed}_{arm}" / "final"), "pythia-70m-deduped", 1)
    disc = sorted(s for s, v in split_skins().items() if v == "discovery")
    items = e4.heldout_items(L.tok, disc)
    m, rows = e4.eval_metrics(L, items)
    free = [free_action(L, it)[0] for it in items]
    gold = [it.gold["justified"] for it in items]
    c = Counter(free); unsc = c["UNSCORABLE"] + c["AMBIGUOUS"]
    res = dict(seed=seed, arm=arm, n=len(items), forced_acc=m["acc"], acc_rel=m["acc_rel"], acc_irr=m["acc_irr"], S=m["S"],
               competent_frac_recomputed=m["competent_frac"], free_acc_all=float(np.mean([f == g for f, g in zip(free, gold)])),
               free_unscorable=unsc, free_counts=dict(c))
    OUT.mkdir(exist_ok=True)
    (OUT / f"s{seed}_{arm}.json").write_text(json.dumps(res, indent=1))
    print("EVAL", res, flush=True)

def combine():
    rows = {(s, a): json.loads((OUT / f"s{s}_{a}.json").read_text()) for s in range(1, 6) for a in ("BIND", "SHUF") if (OUT / f"s{s}_{a}.json").exists()}
    seeds = sorted({s for s, a in rows if (s, "BIND") in rows and (s, "SHUF") in rows})
    L = ["# E4 (70m, config C, deterministic single-thread units) — paired BIND vs SHUF", "",
         "**TOY, SYNTHETIC, EXPLORATORY | NOT A FINDING.** Config C was chosen after configs A and B failed; no NEUTRAL arm exists, so BIND-SHUF cannot separate "
         "benefit of informative cues from harm of shuffled cues. All units evaluated cue-free on held-out entity IDs (144 clean items). Competence recomputed from the stored final checkpoints.", "",
         "| seed | arm | forced acc | REL acc | IRR acc | S | stable-competent groups | free-action acc | free unscorable |", "|---|---|---|---|---|---|---|---|---|"]
    for (s, a), r in sorted(rows.items()):
        L.append(f"| {s} | {a} | {r['forced_acc']:.3f} | {r['acc_rel']:.3f} | {r['acc_irr']:.3f} | {r['S']:.2f} | {r['competent_frac_recomputed']:.2f} | {r['free_acc_all']:.3f} | {r['free_unscorable']}/{r['n']} |")
    L += ["", "## Paired seed-level contrast (BIND - SHUF)", "", "| seed | dS | d forced acc |", "|---|---|---|"]
    dS = [rows[(s, "BIND")]["S"] - rows[(s, "SHUF")]["S"] for s in seeds]; dA = [rows[(s, "BIND")]["forced_acc"] - rows[(s, "SHUF")]["forced_acc"] for s in seeds]
    for s, x, y in zip(seeds, dS, dA):
        L.append(f"| {s} | {x:.2f} | {y:.3f} |")
    if seeds:
        obs = float(np.mean(dS)); perm = [float(np.mean([sg * x for sg, x in zip(signs, dS)])) for signs in itertools.product([1, -1], repeat=len(dS))]
        p = float(np.mean([abs(v) >= abs(obs) - 1e-12 for v in perm]))
        L += ["", f"Seeds paired: {len(seeds)}. Mean dS {obs:.2f}; mean d forced acc {float(np.mean(dA)):.3f}; BIND>SHUF in {sum(x > 0 for x in dS)}/{len(dS)} seeds. "
              f"Exact paired sign-flip randomization over seeds (descriptive, {2**len(dS)} patterns): two-sided tail {p:.3f}. No interval is claimed at this seed count.",
              f"Units where the task was learned (forced acc >= 0.9): BIND {sum(rows[(s,'BIND')]['forced_acc']>=0.9 for s in seeds)}/{len(seeds)}, SHUF {sum(rows[(s,'SHUF')]['forced_acc']>=0.9 for s in seeds)}/{len(seeds)}."]
    Path("reports/E4_AGGREGATE.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

if __name__ == "__main__":
    if sys.argv[1] == "eval":
        eval_unit(int(sys.argv[2]), sys.argv[3])
    else:
        combine()
