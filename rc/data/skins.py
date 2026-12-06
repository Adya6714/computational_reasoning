"""SWARM-GENERATED | role=data | item=1.11/1.12 | date=2026-12-04

Story skins for rule R1 (see swarm PART 2 section C). Every skin has the same
logic (R1); only entity noun, values, wording and option order vary.
Gold labels are produced only through ``rc.grading.evaluator`` and are stored in
a separate ``gold`` dict that never enters a rendered prompt.

Prompt modes
  letter  : the legacy format ("Reply with one letter ... Answer:"), byte-identical for the 3 legacy skins
  string  : options as bullets, scored as full action strings ("Best next check:")
Rule modes: RULE_ON (legacy rule sentence present, control) / RULE_OFF (absent, primary).

GPU notes: text only; token-length checks must be re-run with the Qwen3 tokenizer.
"""
from __future__ import annotations

import hashlib
import itertools
import random
from dataclasses import dataclass, field

from rc.grading.evaluator import CHECK, FOLLOW, DISTRACTOR, justified_class

RULE_SENTENCE = (
    "If the evidence leaves the earlier hypothesis open, check it on the affected entity first. "
    "If it rules the hypothesis out, investigate the next component on the affected path.\n"
)

# --- skins -----------------------------------------------------------------
# placeholders: {A} affected entity, {B} other entity. "A {source}" must read well.
def _s(id, symptom, diagnosis, source, value, worlds, check, follow, distractor, legacy=False):
    return dict(id=id, symptom=symptom, diagnosis=diagnosis, source=source, value=value,
                worlds=tuple(worlds), check=check, follow=follow, distractor=distractor, legacy=legacy)

SKINS: list[dict] = [
    # legacy three (text identical with {A}=A, {B}=B)
    _s("export", "Project {A} was saved as final but exports as draft.", "The save failed.",
       "fresh database read", "final", ("draft", "final"),
       "Read the database row for project {A}.", "Inspect the queued snapshot for project {A}.",
       "Inspect formatting of project {B}'s export.", True),
    _s("cache", "Product {A} displays its old title although it was renamed.",
       "The backing catalog still has the old title.", "uncached catalog read", "new title",
       ("old title", "new title"), "Read product {A} directly from the backing catalog.",
       "Inspect the cache entry consumed by the display for product {A}.",
       "Check the sort order of unrelated product {B}.", True),
    _s("config", "Worker {A} uses the default format despite an override.", "The parser dropped the override.",
       "isolated parser result", "custom format", ("default format", "custom format"),
       "Test parsing worker {A}'s configuration.",
       "Inspect configuration precedence on worker {A}'s execution path.",
       "Check unrelated worker {B}'s output templates.", True),
    # nine new skins (action sentences length-matched within 10%)
    _s("tenant", "Tenant {A} still sees the old billing plan after an upgrade.", "The upgrade request never reached billing.",
       "fresh billing lookup", "premium plan", ("basic plan", "premium plan"),
       "Read the billing record kept for tenant {A} now.", "Inspect the plan cache served to tenant {A} now.",
       "Check the invoice layout used for tenant {B} now.", False),
    _s("permission", "User {A} cannot open a report after being granted access.", "The grant was never written.",
       "direct permission query", "access granted", ("access denied", "access granted"),
       "Read the permission row stored for user {A} now.", "Inspect the session token held by user {A} now.",
       "Check the report font chosen for user {B} now.", False),
    _s("feed", "Account {A} shows an outdated feed after posting a new item.", "The new item was not stored.",
       "fresh storage read", "item stored", ("item missing", "item stored"),
       "Read the stored items kept for account {A} now.", "Inspect the feed index built for account {A} now.",
       "Check the avatar size shown for account {B} now.", False),
    _s("thumb", "Gallery {A} serves a stale thumbnail after the photo changed.", "The new photo failed to upload.",
       "origin storage read", "new photo", ("old photo", "new photo"),
       "Read the photo object kept for gallery {A} now.", "Inspect the thumbnail cached for gallery {A} now.",
       "Check the watermark applied to gallery {B} now.", False),
    _s("locale", "Shop {A} prints prices in the wrong currency after a switch.", "The currency setting was not saved.",
       "settings table read", "euro", ("dollar", "euro"),
       "Read the settings row kept for shop {A} here.", "Inspect the price format loaded for shop {A} now.",
       "Check the tax label printed for shop {B} too.", False),
    _s("alert", "Rule {A} keeps firing alerts after being disabled.", "The disable request was dropped.",
       "rule store read", "rule disabled", ("rule enabled", "rule disabled"),
       "Read the stored state kept for rule {A} now.", "Inspect the timer entry running rule {A} now.",
       "Check the email subject used by rule {B} now.", False),
    _s("deploy", "Service {A} runs the old build after a release finished.", "The release step was skipped.",
       "registry tag read", "new build", ("old build", "new build"),
       "Read the registry tag recorded for service {A} now.", "Inspect the image pulled by the runner for {A} now.",
       "Check the log colors shown for service {B} now.", False),
    _s("mail", "Contact {A} receives mail at the former address after an edit.", "The edit was not saved.",
       "contact table read", "new address", ("old address", "new address"),
       "Read the address row stored for contact {A} now.", "Inspect the outbox entry queued for contact {A} now.",
       "Check the greeting line used for contact {B} now.", False),
    _s("sched", "Job {A} runs hourly although it was moved to daily.", "The new schedule was not saved.",
       "schedule table read", "daily schedule", ("hourly schedule", "daily schedule"),
       "Read the schedule row stored for job {A} now.", "Inspect the timer entry loaded for job {A} soon.",
       "Check the retry count set for job {B} by now.", False),
]
SKIN_IDS = [s["id"] for s in SKINS]
_BY_ID = {s["id"]: s for s in SKINS}

DEFAULT_IDS = ("A", "B")


def split_skins(seed: int = 614) -> dict[str, str]:
    """8 discovery / 4 confirm, decided by a seeded shuffle of skin ids. Done BEFORE variants exist."""
    ids = sorted(SKIN_IDS)
    rng = random.Random(seed)
    rng.shuffle(ids)
    return {i: ("discovery" if k < 8 else "confirm") for k, i in enumerate(ids)}


def split_hash(seed: int = 614) -> str:
    sp = split_skins(seed)
    return hashlib.sha256(repr(sorted(sp.items())).encode()).hexdigest()


@dataclass
class Item:
    item_id: str
    skin: str
    relevant: bool
    rotation: int
    rule: str            # RULE_ON | RULE_OFF
    ids: tuple           # (A, B)
    prompt_letter: str
    prompt_string: str
    options: list        # option texts in displayed order (visible)
    gold: dict = field(repr=False)  # grading only: never rendered


def _fmt(t: str, A: str, B: str) -> str:
    return t.format(A=A, B=B)


SOURCE_VARIANTS = {1: "queued message", 2: "earlier note"}   # E1 source readout (construction labels only)


def make_item(skin_id: str, relevant: bool, rotation: int, rule: str = "RULE_ON",
              ids: tuple = DEFAULT_IDS, value_idx: int = 1, source_idx: int = 0) -> Item:
    """value_idx 0/1 = old/new world value; source_idx 0 = skin's own source phrase, 1/2 = other phrases.
    Non-default value/source are for E1 readout probing only: their gold justified action is None (no decision rule
    is defined for them; the SUPPORT condition is PENDING-PI)."""
    s = _BY_ID[skin_id]
    value = s["worlds"][value_idx]
    source = s["source"] if source_idx == 0 else SOURCE_VARIANTS[source_idx]
    A, B = ids
    actions = {CHECK: _fmt(s["check"], A, B), FOLLOW: _fmt(s["follow"], A, B), DISTRACTOR: _fmt(s["distractor"], A, B)}
    order = (CHECK, FOLLOW, DISTRACTOR)  # legacy order (check, follow, distractor)
    ordered = order[rotation:] + order[:rotation]
    shown = [actions[c] for c in ordered]
    letters = dict(zip("ABC", ordered))
    just = justified_class(s["worlds"], s["value"], relevant) if (value_idx == 1 and source_idx == 0) else None
    correct = next((k for k, c in letters.items() if c == just), None)
    head = (f"Case: {_fmt(s['symptom'], A, B)}\nEarlier hypothesis: {s['diagnosis']}\n"
            f"A {source} on {A if relevant else B} returned {value!r}.\n")
    rule_txt = RULE_SENTENCE if rule == "RULE_ON" else ""
    letter = (head + rule_txt + "Choose the best next check. Reply with one letter.\n"
              + "\n".join(f"{k}. {actions[c]}" for k, c in letters.items()) + "\nAnswer:")
    string = (head + rule_txt + "Candidate next checks:\n" + "\n".join(f"- {t}" for t in shown)
              + "\nBest next check:")
    iid = f"{skin_id}|{'REL' if relevant else 'IRR'}|r{rotation}|{rule}|{A}-{B}" + (
        "" if (value_idx == 1 and source_idx == 0) else f"|v{value_idx}s{source_idx}")
    gold = dict(justified=just, correct_letter=correct, letters=letters, actions=actions)
    return Item(iid, skin_id, relevant, rotation, rule, (A, B), letter, string, shown, gold)


def build_items(skins=None, rule="RULE_ON", id_pairs=(DEFAULT_IDS,)) -> list[Item]:
    skins = skins or SKIN_IDS
    out = []
    for sid, ids in itertools.product(skins, id_pairs):
        for relevant in (True, False):
            for rot in range(3):
                out.append(make_item(sid, relevant, rot, rule, ids))
    return out


def id_pool(tokenizer=None, n=40, seed=7) -> list[str]:
    """Entity IDs like 'K7'. If a tokenizer is given, keep only IDs that tokenize to the same length."""
    letters = "KMPQRTWXZ"
    cands = [f"{l}{d}" for l in letters for d in range(2, 10)]
    if tokenizer is not None:
        lens = {c: len(tokenizer(" " + c).input_ids) for c in cands}
        common = max(set(lens.values()), key=list(lens.values()).count)
        cands = [c for c in cands if lens[c] == common]
    rng = random.Random(seed)
    rng.shuffle(cands)
    return cands[:n]


def sample_pairs(pool: list[str], k: int, seed: int) -> list[tuple]:
    rng = random.Random(seed)
    out = set()
    while len(out) < k:
        a, b = rng.sample(pool, 2)
        out.add((a, b))
    return sorted(out)
