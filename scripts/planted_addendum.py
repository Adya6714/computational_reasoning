"""Addendum for run 20261204-0935-planted_wrong_value-41227c72 (does not modify the run).
(1) Secondary view: primary parse took the first integer on line 1, which is the '2' of an echoed '2 * total'. Split 'other'
    into expression-echo / other, from the stored generations. Primary counts are unchanged.
(2) Pipeline positive control: scripted policies (copy / recompute / recovery / garbage) pass through the SAME classify() path."""
import csv, collections, re, sys
from rc.data.planted import build, classify
RID = "20261204-0935-planted_wrong_value-41227c72"
rows = list(csv.DictReader(open(f"runs/{RID}/tables/raw_generations.csv")))
sec = collections.defaultdict(collections.Counter)
for r in rows:
    g = r["generation"].replace("\\n", "\n")
    cls = r["cls"]
    if cls == "other" and re.match(r"\s*2\s*\*\s*total", g):
        cls = "other:expression-echo(2 * total)"
    elif cls == "other":
        cls = "other:integer-not-an-answer"
    sec[(r["model"], r["cond"])][cls] += 1
lines = ["# Planted wrong-value addendum", "", f"Parent run: `{RID}` (toy, synthetic; behavioural counts only).", "",
         "## Secondary view of the stored free generations (primary counts unchanged)", "",
         "| model | cond | attempted | copy | recompute | recovery | other: expression echo | other: other integer | unscorable |", "|---|---|---|---|---|---|---|---|---|"]
for (m, c), cn in sorted(sec.items()):
    lines.append(f"| {m} | {c} | {sum(cn.values())} | {cn['copy']} | {cn['recompute']} | {cn['recovery']} | {cn['other:expression-echo(2 * total)']} | {cn['other:integer-not-an-answer']} | {cn['unscorable']} |")
items = build(100, 7)
pol = {"copy": lambda i: i.answers["copy"], "recompute": lambda i: i.answers["recompute"],
       "recovery": lambda i: i.answers["recovery"] if i.cond == "REL" else i.answers["recompute"], "garbage": lambda i: "n/a"}
lines += ["", "## Pipeline positive control (scripted policies through the same classify path; NOT a model)", "",
          "| policy | cond | n | copy | recompute | recovery | other | unscorable |", "|---|---|---|---|---|---|---|---|"]
for name, f in pol.items():
    for cond in ("REL", "IRR"):
        cn = collections.Counter(classify(f" {f(i)}\n", i)[0] for i in items if i.cond == cond)
        lines.append(f"| {name} | {cond} | {sum(cn.values())} | {cn['copy']} | {cn['recompute']} | {cn['recovery']} | {cn['other']} | {cn['unscorable']} |")
open("reports/PLANTED_ADDENDUM.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
