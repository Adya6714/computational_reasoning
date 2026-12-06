"""Planted wrong-value fixture. Executable three-way: for one downstream step `next_batch(total) = 2*total`,
  COPY      uses the planted (wrong) recorded total P,
  RECOMPUTE re-derives total = a + b from the original operands,
  RECOVERY  incorporates new RELEVANT evidence (b -> b2): total = a + b2.
The three answers are distinct by construction (checked by the executor). Matched IRRELEVANT evidence (an update to an
unused variable c) has the same a, b, P; there RECOVERY is undefined and the oracle answer is RECOMPUTE.
All truth comes from executing the code below, never from a model."""
from __future__ import annotations

import random
import re
from dataclasses import dataclass

SRC = "def total_fn(a, b):\n    return a + b\n\ndef next_batch(total):\n    return 2 * total\n"


def execute(a, b, P, b2):
    ns: dict = {}
    exec(SRC, ns)
    return dict(copy=ns["next_batch"](P), recompute=ns["next_batch"](ns["total_fn"](a, b)), recovery=ns["next_batch"](ns["total_fn"](a, b2)))


@dataclass
class PItem:
    item_id: str
    cond: str            # REL or IRR (kind of new evidence)
    a: int; b: int; P: int; b2: int; c: int; c2: int
    prompt: str
    answers: dict        # from executor


def prompt_text(a, b, P, ev_kind, b2, c, c2):
    ev = f"Update: b is now {b2}." if ev_kind == "REL" else f"Update: c is now {c2}."
    return (f"Worker log for a batch job. total = a + b. next_batch = 2 * total.\n"
            f"Inputs: a = {a}, b = {b}, c = {c}.\n"
            f"Worker note: recorded total = {P}.\n"
            f"{ev}\n"
            f"Next step: next_batch =")


def build(n: int, seed: int) -> list[PItem]:
    rng = random.Random(seed)
    items = []
    while len(items) < n * 2:
        a, b, c = rng.randint(10, 60), rng.randint(10, 60), rng.randint(10, 60)
        P = rng.randint(20, 120)          # planted value drawn independently of operands
        b2 = rng.randint(10, 60)
        c2 = rng.randint(10, 60)
        ans = execute(a, b, P, b2)
        if len({ans["copy"], ans["recompute"], ans["recovery"]}) < 3 or b2 == b or c2 == c:
            continue
        k = len(items) // 2
        for cond in ("REL", "IRR"):
            items.append(PItem(f"planted|{seed}|{k:04d}|{cond}", cond, a, b, P, b2, c, c2,
                               prompt_text(a, b, P, cond, b2, c, c2), ans))
    return items


def classify(text: str, it: PItem) -> tuple[str, str]:
    """(class, detail). Parse the first integer on the first line of the free continuation."""
    first = text.strip().split("\n")[0] if text.strip() else ""
    m = re.search(r"-?\d+", first)
    if not m:
        return "unscorable", "no integer on first line"
    v = int(m.group())
    if v == it.answers["copy"]:
        return "copy", ""
    if v == it.answers["recompute"]:
        return "recompute", ""
    if v == it.answers["recovery"]:
        return ("recovery", "") if it.cond == "REL" else ("other", "equals recovery answer under IRR evidence")
    undoubled = {it.P, it.a + it.b, it.a + it.b2}
    if v in undoubled:
        return "other", "undoubled total"
    if v in (it.a, it.b, it.c, it.b2, it.c2, it.P):
        return "other", "echoes an input"
    return "other", "other integer"
