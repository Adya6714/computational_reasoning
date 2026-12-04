"""SWARM-GENERATED | role=data | item=1.3/1.4 | date=2026-12-04
Keyword screen against configs/screen.yaml: a SHORTLIST for the PI, never a label. Also writes the manual screening
table with mechanical columns filled and every judgment column blank (hard rule 1)."""
from __future__ import annotations

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JUDGMENT_COLS = ["benign", "reproducible", "state_dependency", "two_explanations", "diagnostic_decision", "oracle", "excerptable",
                 "family", "decision", "notes"]


def screen_candidates(df, inventory_rows):
    import yaml
    cfg = yaml.safe_load((ROOT / "configs" / "screen.yaml").read_text())
    w = cfg["score_weights"]; sp = cfg["small_patch"]
    inv = {r["instance_id"]: r for r in inventory_rows}
    out = []
    for r in df.itertuples():
        hits = {}
        for fam, kws in cfg["families"].items():
            h = 0
            for k in kws:
                pat = re.compile(r"\b" + re.escape(k) + r"\w*", re.I)
                h += w["problem_statement"] * len(pat.findall(r.problem_statement)) + w["patch"] * len(pat.findall(r.patch))
            hits[fam] = h
        i = inv[r.instance_id]
        small = int(i["patch_files"] <= sp["max_files"] and i["patch_lines"] <= sp["max_lines"])
        out.append(dict(instance_id=r.instance_id, repo=r.repo, patch_files=i["patch_files"], patch_lines=i["patch_lines"],
                        small_patch=small, **{f"hits_{k}": v for k, v in hits.items()}, total_hits=sum(hits.values())))
    out.sort(key=lambda x: (-x["small_patch"], -x["total_hits"]))
    return out


def write_tables(cands, top_n=60):
    p = ROOT / "manifests"
    with open(p / "screen_candidates.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cands[0])); w.writeheader(); w.writerows(cands)
    with open(p / "screening_table.csv", "w", newline="") as f:
        cols = ["instance_id", "repo", "patch_files", "patch_lines", "total_hits"] + JUDGMENT_COLS
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for c in cands[:top_n]:
            w.writerow({**{k: c[k] for k in cols[:5]}, **{k: "" for k in JUDGMENT_COLS}})
