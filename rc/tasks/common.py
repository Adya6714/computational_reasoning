"""SWARM-GENERATED | role=pipeline | item=2.x | date=2026-12-04
Shared task helpers: score items, join gold AFTER scoring, per-class tables."""
from __future__ import annotations

import hashlib

from rc.score.items import score_item

CLASSES = ("check", "follow", "distractor")


def displayed_classes(item):
    return [item.gold["letters"][k] for k in "ABC"]


def ids_hash(ids) -> str:
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()[:16]


def score_rows(loaded, items, mode="string", hooks_fn=None, assert_retok=True):
    """Score every item; return rows (one per item). Gold joined after scoring."""
    rows = []
    for it in items:
        prompt = it.prompt_string if mode == "string" else it.prompt_letter
        r = score_item(loaded, prompt, it.options if mode == "string" else ["A", "B", "C"], mode,
                       hooks=hooks_fn(it) if hooks_fn else None)
        if assert_retok:
            assert r["prompt_ids"] == loaded.tok(prompt, add_special_tokens=False).input_ids
        cls = displayed_classes(it)
        by = {c: lp for c, lp in zip(cls, r["logprobs"])}
        win = cls[r["winner"]]
        rows.append(dict(item_id=it.item_id, skin=it.skin, relevant=int(it.relevant), rotation=it.rotation,
                         rule=it.rule, ids="-".join(it.ids), mode=mode, lp_check=by["check"], lp_follow=by["follow"],
                         lp_distractor=by["distractor"], winner=win, justified=it.gold["justified"],
                         correct=int(win == it.gold["justified"]), n_prompt_tokens=len(r["prompt_ids"]),
                         prompt_ids_hash=ids_hash(r["prompt_ids"])))
    return rows


def competence(rows):
    """Per (skin,relevant): justified class is top-scoring in ALL 3 rotations => competent item group."""
    from collections import defaultdict
    g = defaultdict(list)
    for r in rows:
        g[(r["skin"], r["relevant"], r["rule"], r.get("ids", ""))].append(r["correct"])
    stable = {k: int(len(v) == 3 and all(v)) for k, v in g.items()}
    return stable, (sum(stable.values()) / max(1, len(stable)))
