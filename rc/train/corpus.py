"""SWARM-GENERATED | role=interp | item=5.7 | date=2026-12-04
BIND vs SHUF corpora for toy E4 (rule R1 only, synthetic skins, discovery skins only).

Each example = RULE_OFF string-mode prompt with an auxiliary cue line "Observation concerns: <E>" inserted before the
candidate list, then the target action string. Targets come only from rc.grading.evaluator (R1).
  BIND: cue entity = the entity the observation actually read.
  SHUF: cue entity permuted among examples of the same (skin, rotation) group (same marginals, wrong binding).
Matched across arms by construction: same prompts, targets, order, token counts (ID pool is token-length filtered).
Shortcut audit: a bag-of-tokens classifier on the cue alone must be at chance for the action class.
"""
from __future__ import annotations

import random

from rc.data.skins import make_item

CUE = "Observation concerns: {E}\n"


def with_cue(prompt: str, entity: str) -> str:
    return prompt.replace("Candidate next checks:", CUE.format(E=entity) + "Candidate next checks:", 1)


def build_corpus(skins, pool, n_pairs, seed):
    """Return list of dict(skin, rot, relevant, ids, prompt, cue_true, target_text, target_class)."""
    rng = random.Random(seed)
    ex = []
    for sid in skins:
        for _ in range(n_pairs):
            A, B = rng.sample(pool, 2)
            for rot in range(3):
                for rel in (True, False):
                    it = make_item(sid, rel, rot, "RULE_OFF", (A, B))
                    tgt = it.gold["actions"][it.gold["justified"]]
                    ex.append(dict(skin=sid, rot=rot, relevant=rel, ids=(A, B), prompt=it.prompt_string,
                                   cue_true=A if rel else B, target_text=" " + tgt + "\n",
                                   target_class=it.gold["justified"]))
    rng.shuffle(ex)
    return ex


def arm_examples(ex, arm, seed):
    """Return list of (prompt_with_cue, target_text, target_class). SHUF permutes cue entities within (skin, rot)."""
    assert arm in ("BIND", "SHUF")
    cues = [e["cue_true"] for e in ex]
    if arm == "SHUF":
        rng = random.Random(seed * 7919 + 13)
        groups = {}
        for i, e in enumerate(ex):
            groups.setdefault((e["skin"], e["rot"]), []).append(i)
        for idx in groups.values():
            vals = [cues[i] for i in idx]
            rng.shuffle(vals)
            for i, v in zip(idx, vals):
                cues[i] = v
    return [(with_cue(e["prompt"], c), e["target_text"], e["target_class"], c) for e, c in zip(ex, cues)]


def shortcut_audit(arm_ex, ex):
    """Cue-only bag-of-tokens classifier -> action class. Grouped CV (by entity pair, and by skin) so pair
    memorisation cannot leak. Returns dict of accuracies; the reference is the majority-class share."""
    import numpy as np
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_score
    cue = [a[3] for a in arm_ex]
    y = np.array([a[2] == "follow" for a in arm_ex])
    X = CountVectorizer(token_pattern=r"\S+").fit_transform(cue)
    out = {"majority": float(max(y.mean(), 1 - y.mean()))}
    for name, g in (("by_pair", ["-".join(sorted(e["ids"])) for e in ex]), ("by_skin", [e["skin"] for e in ex])):
        k = min(5, len(set(g)))
        out[name] = float(cross_val_score(LogisticRegression(max_iter=500), X, y, cv=GroupKFold(n_splits=k), groups=g).mean())
    return out
