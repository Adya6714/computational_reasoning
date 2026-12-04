"""SWARM-GENERATED | role=pipeline | item=7.x | date=2026-12-04
Answer samples (G2): what the models actually say. Selection is mechanical (seeded shuffle, first N groups).
A 'group' = (skin, REL|IRR); every group is shown under all three option rotations so letter/position bias is visible.
Greedy decoding: do_sample=False, num_beams=1, max_new_tokens=60, use_cache=True (recorded per row). Behaviour samples, not experiments."""
from __future__ import annotations

import csv
import random
from collections import Counter

from rc.data.skins import make_item, sample_pairs, id_pool
from rc.score.items import greedy_continuation, score_item
from rc.tasks.common import displayed_classes

FIXTURE_SKINS = ["export", "cache", "config"]
SYN_SKINS = ["tenant", "permission", "feed", "thumb", "locale", "alert", "deploy", "mail", "sched"]


def select_groups(seed=614, n_syn=10):
    fx = [(s, r) for s in FIXTURE_SKINS for r in (True, False)]          # all 6 distinct fixture groups
    syn = [(s, r) for s in SYN_SKINS for r in (True, False)]
    random.Random(seed).shuffle(syn)
    return fx, syn[:n_syn]


def degenerate(text):
    toks = text.split()
    return len(toks) >= 6 and len(set(toks[:12])) <= 2


def sample_rows(L, label, max_new_tokens=60, seed=614, gen=True):
    fx, syn = select_groups(seed)
    pool = id_pool(L.tok, n=40)
    pair = sample_pairs(pool[24:], 1, seed=5)[0]
    rows = []
    for kind, groups, rule, ids in (("fixture", fx, "RULE_ON", ("A", "B")), ("synthetic", syn, "RULE_OFF", pair)):
        for skin, rel in groups:
            for rot in range(3):
                it = make_item(skin, rel, rot, rule, ids)
                r = score_item(L, it.prompt_string, it.options, "string")
                cls = displayed_classes(it)
                by = dict(zip(cls, r["logprobs"]))
                g = greedy_continuation(L, it.prompt_string, max_new_tokens) if gen else dict(text="", gen_config={})
                opt_start = next((c for c, o in zip(cls, it.options) if g["text"].strip().startswith(o[:20])), "")
                prompt_lines = set(it.prompt_string.split("\n"))
                first_line = g["text"].strip().split("\n")[0].strip()
                rows.append(dict(model=label, kind=kind, skin=skin, relevant=int(rel), rotation=rot, rule=it.rule,
                                 prompt=it.prompt_string, continuation=g["text"], lp_check=by["check"], lp_follow=by["follow"],
                                 lp_distractor=by["distractor"], winner=cls[r["winner"]], winner_position=r["winner"],
                                 justified=it.gold["justified"], agree=int(cls[r["winner"]] == it.gold["justified"]),
                                 cont_starts_with_option=opt_start, cont_copies_prompt_line=int(bool(first_line) and first_line in prompt_lines),
                                 cont_degenerate=int(degenerate(g["text"])), cont_empty=int(not g["text"].strip()),
                                 gen_config=str(g["gen_config"])))
    return rows


def summarize(rows):
    out = {}
    for label in sorted({r["model"] for r in rows}):
        rs = [r for r in rows if r["model"] == label]
        n = len(rs)
        wc = Counter(r["winner"] for r in rs); wp = Counter(r["winner_position"] for r in rs)
        groups = {}
        for r in rs:
            groups.setdefault((r["kind"], r["skin"], r["relevant"]), []).append(r["winner"])
        changed = sum(len(set(v)) > 1 for v in groups.values())
        out[label] = dict(n=n, agree=sum(r["agree"] for r in rs) / n,
                          winner_check=wc["check"] / n, winner_follow=wc["follow"] / n, winner_distractor=wc["distractor"] / n,
                          first_pos=wp[0] / n, second_pos=wp[1] / n, third_pos=wp[2] / n,
                          winner_changes_with_rotation=changed / len(groups),
                          cont_starts_with_option=sum(bool(r["cont_starts_with_option"]) for r in rs) / n,
                          cont_copies_prompt_line=sum(r["cont_copies_prompt_line"] for r in rs) / n,
                          cont_degenerate=sum(r["cont_degenerate"] for r in rs) / n, cont_empty=sum(r["cont_empty"] for r in rs) / n)
    return out


def write_outputs(rows, md_path, csv_path, extra_md=""):
    keys = list(rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    S = summarize(rows)
    lines = ["# Answer samples (behaviour samples, not experiments; TOY, NOT A FINDING)\n",
             "Selection is mechanical: fixed seed 614, all 6 fixture groups (3 legacy skins x REL/IRR; only 6 distinct fixture groups exist), "
             "10 groups from a seeded shuffle of the 18 synthetic-skin groups. Every group appears under all 3 option rotations. "
             "Greedy decoding (do_sample=False, num_beams=1, max_new_tokens=60). Scores are teacher-forced log-probs of the full action strings.\n",
             "## Summary per model (fractions of shown rows)\n",
             "| model | n | winner==justified | winner check | winner follow | winner distractor | winner shown 1st/2nd/3rd | winner changes under rotation (share of groups) | continuation starts with an option | copies a prompt line | degenerate repetition | empty |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, s in S.items():
        lines.append(f"| {k} | {s['n']} | {s['agree']:.2f} | {s['winner_check']:.2f} | {s['winner_follow']:.2f} | {s['winner_distractor']:.2f} | "
                     f"{s['first_pos']:.2f}/{s['second_pos']:.2f}/{s['third_pos']:.2f} | {s['winner_changes_with_rotation']:.2f} | "
                     f"{s['cont_starts_with_option']:.2f} | {s['cont_copies_prompt_line']:.2f} | {s['cont_degenerate']:.2f} | {s['cont_empty']:.2f} |")
    lines.append("\n(Chance for winner==justified is 0.33.)\n" + extra_md + "\n## Rows\n")
    for label in S:
        lines.append(f"### {label}\n")
        shown = set()
        for r in [x for x in rows if x["model"] == label]:
            key = (r["kind"], r["skin"], r["relevant"])
            if key not in shown:
                shown.add(key)
                lines.append(f"**{r['kind']} / {r['skin']} / {'REL' if r['relevant'] else 'IRR'}** (justified class: `{r['justified']}`)\n")
                lines.append("```\n" + r["prompt"] + "\n```\n")
            cont = r["continuation"].replace("\n", "\\n")[:300]
            lines.append(f"- rotation {r['rotation']}: log-probs check {r['lp_check']:.2f} / follow {r['lp_follow']:.2f} / distractor "
                         f"{r['lp_distractor']:.2f} -> winner `{r['winner']}` (shown position {r['winner_position']+1}), agrees: {bool(r['agree'])}. "
                         f"Greedy continuation: `{cont}`")
        lines.append("")
    open(md_path, "w").write("\n".join(lines))
