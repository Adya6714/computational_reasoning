"""SWARM-GENERATED | role=pipeline | item=2.3 | date=2026-12-04
Action normalisation and class mapping for SURFACE variants only (case, whitespace, trailing punctuation, quotes).
Semantic paraphrases would need a PI-authored rubric (rc.grading.rubric): not invented here (hard rule 1).
"""
from __future__ import annotations

import re


def normalize_action(text: str) -> str:
    t = text.strip().strip("\"'`").lower()
    t = re.sub(r"\s+", " ", t)
    return t.rstrip(".!;:, ")


def action_class(text: str, class_to_strings: dict[str, list[str]]) -> str:
    """Return the class whose canonical string equals the normalised text, else 'UNSCORABLE'."""
    n = normalize_action(text)
    hits = [c for c, ss in class_to_strings.items() if any(normalize_action(s) == n for s in ss)]
    return hits[0] if len(hits) == 1 else ("AMBIGUOUS" if hits else "UNSCORABLE")
