"""Driver: pooled E2A on trained E4 checkpoints behind a competence gate. Nothing is substituted when the gate fails."""
from __future__ import annotations

import json
from pathlib import Path

from rc.model.load import from_checkpoint
from rc.store.run import Run
from rc.tasks import e4
from rc.tasks.e2a import aggregate, build_triples, freeze_site, run_sweep, split_sets
from rc.tasks.e2a_pooled import LAYERS, competence_screen, pooled_eval, summarize_pooled

# det_s1_BIND / s1_SHUF failed the free-action gate in run 20261204-1245-e2a_pooled-a6ea18b9 (BLOCKED, not rerun).
# legacy_s1_BIND = first E4 unit (4 threads, NOT bit-reproducible) which passed the same gate in the earlier (killed) attempt.
UNITS = [("legacy_s1_BIND", "runs/ckpt/70m/s1_BIND/final")]

CACHE = Path("runs/cache/e2a_pooled")


def chunked(name, items, fn, size=4):
    """Chunk-level cache: fn(list_of_items)->list_of_rows; each chunk is cached so restarts lose at most one chunk."""
    out = []
    for i in range(0, len(items), size):
        out += cached(f"{name}_c{i // size:03d}", lambda i=i: fn(items[i:i + size]))
    return out


def cached(name, fn):
    """Stage cache so a killed process resumes after the last finished stage (stage outputs are deterministic given their inputs)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{name}.json"
    if p.exists():
        return json.loads(p.read_text())
    v = fn()
    p.write_text(json.dumps(v))
    return v


def run_pooled(n_ids=4, n_random=100, threads=1, units=UNITS, log=print):
    A, B, conf = split_sets()
    run = Run("e2a_pooled", dict(n_ids=n_ids, n_random=n_random, layers=LAYERS, units=[u for u, _ in units], setA=A, setB=B, confirm=conf,
                                 gate="free-action acc>=0.90 and unscorable<=0.05 on clean dev cases (EXPLORATORY, not frozen: see PROPOSALS)"),
              threads=threads, label="toy, Pythia 70m E4 checkpoints, synthetic, EXPLORATORY")
    out, lines, tables = {}, [], 0
    lines.append(f"Issue = skin. Set A (freeze) = {A}; set B (held-out IDs, trained skins) = {B}; confirm (UNSEEN skins, split EXPOSED earlier to untrained-model E1/E2A reads) = {conf}.\n")
    for unit, path in units:
        L = from_checkpoint(path, "pythia-70m-deduped", threads)
        _, test_pool = e4.pools(L.tok)
        dev = e4.heldout_items(L.tok, A + B)
        cs = cached(f"{unit}_screen", lambda: competence_screen(L, dev))
        out[unit] = dict(screen=cs)
        log(unit, "screen", {k: v for k, v in cs.items() if k != "free_counts"}, cs["free_counts"])
        lines.append(f"## {unit}\n\nCompetence screen on {cs['n']} clean dev items (held-out IDs, RULE_OFF): forced-score acc {cs['forced_acc']:.3f}; "
                     f"free-action counts {cs['free_counts']}; free acc {cs['free_acc_all']:.3f} (scorable {cs['free_scorable']}/{cs['n']}, "
                     f"unscorable rate {cs['unscorable_rate']:.3f}); baselines always-follow {cs['baseline_always_follow']:.2f}, always-check {cs['baseline_always_check']:.2f}, "
                     f"oracle 1.00; stable-competent groups {cs['stable_competent_groups']:.2f}. **Eligible: {cs['eligible']}**\n")
        if not cs["eligible"]:
            lines.append("**BLOCKED**: competence gate failed; patch results would be diagnostics only and are not computed here.\n")
            continue
        trA = build_triples(A, test_pool, n_ids, seed=21)
        sweep = chunked(f"{unit}_sweepA", trA, lambda ch: run_sweep(L, ch, LAYERS, n_random=5, tag=f"pooled|{unit}"))
        agg = aggregate(sweep)
        site, layer = freeze_site(agg)
        run.table(f"{unit}_sweepA_agg", agg)
        out[unit]["frozen"] = (site, layer)
        lines.append(f"Frozen on set A (max selectivity vs best control): site **{site}**, layer **{layer}**; donor REL -> recipient IRR; direction = full donor-minus-recipient residual.\n")
        for label, skins, seed in (("B", B, 22), ("confirm", conf, 23)):
            tr = build_triples(skins, test_pool, n_ids, seed=seed)
            rows = chunked(f"{unit}_{label}_{site}_{layer}", tr, lambda ch: pooled_eval(L, ch, site, layer, n_random, seed=seed))
            s = summarize_pooled(rows, n_random)
            out[unit][label] = s
            flat = [dict({k: v for k, v in r.items() if k != "rand_contrast"}, rand_contrast_mean=sum(r["rand_contrast"]) / len(r["rand_contrast"])) for r in rows]
            run.table(f"{unit}_{label}_variants", flat)
            lines.append(f"### {unit} pooled, set {label} ({s['n_issues']} independent issues, {s['n_variants']} variants)\n\n"
                         f"| pooled contrast (dep - unrel) | random-ref mean / sd | random-ref 2.5-97.5% | ref min..max | one-sided tail rank | leave-one-issue-out range |\n|---|---|---|---|---|---|\n"
                         f"| {s['pooled']:.4f} | {s['ref_mean']:.4f} / {s['ref_sd']:.4f} | {s['ref_q025']:.4f}..{s['ref_q975']:.4f} | {s['ref_min']:.4f}..{s['ref_max']:.4f} | {s['tail_rank_one_sided']:.3f} (R={n_random}) | {s['loo_min']:.4f}..{s['loo_max']:.4f} |\n")
            lines.append("Per issue (shown after the pooled result):\n\n| issue | contrast | dependent | unrelated | self/sham | reverse | free action dep base -> patched | free action unrel base -> patched |\n|---|---|---|---|---|---|---|---|")
            from collections import Counter
            for sk in sorted(s["per_issue"]):
                rs = [r for r in rows if r["skin"] == sk]
                fb = Counter(r["free_base_dep"] for r in rs); fp = Counter(r["free_patched_dep"] for r in rs)
                ub = Counter(r["free_base_unrel"] for r in rs); up = Counter(r["free_patched_unrel"] for r in rs)
                lines.append(f"| {sk} | {s['per_issue'][sk]:.4f} | {s['components']['dep'][sk]:.4f} | {s['components']['unrel'][sk]:.4f} | {s['components']['self_'][sk]:.4f} | "
                             f"{s['components']['reverse'][sk]:.4f} | {dict(fb)} -> {dict(fp)} | {dict(ub)} -> {dict(up)} |")
            lines.append("")
    run.table("summary", [dict(unit=u, **{k: v for k, v in d["screen"].items() if k != "free_counts"}, free_counts=json.dumps(d["screen"]["free_counts"])) for u, d in out.items()])
    run.text("results.json", json.dumps(out, indent=1, default=str))
    run.finish("\n".join(lines), n_events=len(out), backend="pythia70m_e4", model="pythia-70m-deduped E4 checkpoints")
    return run.run_id, out
