"""SWARM-GENERATED | role=pipeline | item=3.1-3.3 | date=2026-12-04
Pythia smoke on the three legacy fixtures: scoring + determinism (two repeated runs, identical token ids / tables)."""
from __future__ import annotations

from rc.data.skins import build_items
from rc.model.load import load_model
from rc.store.run import Run, sha256_file
from rc.tasks.common import score_rows, competence


def run_smoke(model="pythia-70m-deduped", threads=4):
    L = load_model(model, threads)
    items = build_items(["export", "cache", "config"], "RULE_ON")
    ids = {}
    out = []
    for rep in (0, 1):
        run = Run("smoke_fixtures", dict(model=model, rep=rep, mode="both", items="legacy18", threads=threads), threads=threads,
                  label="toy, Pythia, synthetic (pipeline check)")
        rows = []
        for mode in ("string", "letter"):
            rows += score_rows(L, items, mode)
        run.table("scores", rows)
        # table of all actions by rotation (fixtures: table instead of a chart)
        by = [dict(skin=r["skin"], relevant=r["relevant"], rotation=r["rotation"], mode=r["mode"], winner=r["winner"],
                   justified=r["justified"]) for r in rows]
        run.table("actions_by_rotation", by)
        for mode in ("string", "letter"):
            rr = [r for r in rows if r["mode"] == mode]
            stable, frac = competence(rr)
            run.event(dict(mode=mode, n=len(rr), correct=sum(r["correct"] for r in rr), stable_groups=sum(stable.values()),
                           groups=len(stable)))
        ids[rep] = sha256_file(run.dir / "tables" / "scores.csv")
        out.append(run)
        summ = []
        for mode in ("string", "letter"):
            rr = [r for r in rows if r["mode"] == mode]
            wc = {c: sum(r["winner"] == c for r in rr) for c in ("check", "follow", "distractor")}
            summ.append(f"- mode `{mode}`: {sum(r['correct'] for r in rr)}/{len(rr)} winner==justified; winner class counts {wc}")
        run.finish("Pipeline check only (L0). Legacy 18 fixture prompts, Pythia-70m, FP32 CPU, teacher-forced scoring.\n\n"
                   + "\n".join(summ) + f"\n\nrepeat index: {rep}\n", n_events=len(rows), backend="hf_open", model=model,
                   revision=L.cfg.revision, split="fixtures")
    same = ids[0] == ids[1]
    return dict(run_ids=[r.run_id for r in out], deterministic=same, hashes=ids)
