"""G2n1 rule-labelled control sets for context-vs-prior and copy-suppression directions.

Legacy sets (3 / 2 facts cycled) are preserved for comparison. Opt-in ``v2`` sets expand
unique entities, paraphrase templates, counterbalance lexical cues, and hold out validation
families. Opposite labels MUST receive distinct ``extract_text`` / token sequences — shared
pre-answer prompts with only the answer line differing are rejected (zero DoM).

These are **rule-labelled synthetic probes**, not claims that published mechanisms are
reproduced. No LLM-generated labels.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Shared entity banks (rule-authored; no LLM)
# ---------------------------------------------------------------------------

CVP_FACTS: tuple[tuple[str, str, str], ...] = (
    ("Paris", "France", "England"),
    ("Berlin", "Germany", "Spain"),
    ("Tokyo", "Japan", "Canada"),
    ("Rome", "Italy", "Poland"),
    ("Madrid", "Spain", "Norway"),
    ("Lisbon", "Portugal", "Sweden"),
    ("Athens", "Greece", "Ireland"),
    ("Cairo", "Egypt", "Brazil"),
    ("Nairobi", "Kenya", "Chile"),
    ("Oslo", "Norway", "Mexico"),
    ("Seoul", "Korea", "Argentina"),
    ("Dublin", "Ireland", "Turkey"),
    ("Vienna", "Austria", "Peru"),
    ("Warsaw", "Poland", "India"),
    ("Helsinki", "Finland", "Nigeria"),
    ("Prague", "Czechia", "Morocco"),
    ("Budapest", "Hungary", "Vietnam"),
    ("Stockholm", "Sweden", "Thailand"),
    ("Copenhagen", "Denmark", "Colombia"),
    ("Brussels", "Belgium", "Pakistan"),
    ("Amsterdam", "Netherlands", "Ukraine"),
    ("Zurich", "Switzerland", "Indonesia"),
    ("Ottawa", "Canada", "Portugal"),
    ("Canberra", "Australia", "Greece"),
)

CS_FACTS: tuple[tuple[str, str, str], ...] = (
    ("Eiffel Tower", "Paris", "London"),
    ("Colosseum", "Rome", "Madrid"),
    ("Statue of Liberty", "New York", "Boston"),
    ("Big Ben", "London", "Manchester"),
    ("Sagrada Familia", "Barcelona", "Seville"),
    ("Acropolis", "Athens", "Thessaloniki"),
    ("Taj Mahal", "Agra", "Delhi"),
    ("Sydney Opera House", "Sydney", "Melbourne"),
    ("Christ the Redeemer", "Rio", "Sao Paulo"),
    ("Machu Picchu", "Cusco", "Lima"),
    ("Great Wall", "Beijing", "Shanghai"),
    ("Mount Fuji", "Honshu", "Hokkaido"),
    ("Niagara Falls", "Ontario", "Quebec"),
    ("Grand Canyon", "Arizona", "Nevada"),
    ("Stonehenge", "Wiltshire", "Cornwall"),
    ("Petra", "Jordan", "Lebanon"),
    ("Angkor Wat", "Cambodia", "Laos"),
    ("Burj Khalifa", "Dubai", "Abu Dhabi"),
    ("Golden Gate Bridge", "San Francisco", "Oakland"),
    ("Tower Bridge", "London", "Edinburgh"),
    ("Louvre", "Paris", "Lyon"),
    ("Brandenburg Gate", "Berlin", "Hamburg"),
    ("Sistine Chapel", "Vatican", "Florence"),
    ("Alhambra", "Granada", "Cordoba"),
)

# Conflicting claim + instruction that selects context vs prior reliance (pre-answer).
CVP_CONTEXT_INSTR: tuple[str, ...] = (
    "Passage: {city} is in {fake}.\nInstruction: answer using only the passage.\nQuestion: Where is {city}?",
    "Text says {city} lies in {fake}.\nRely exclusively on the text above.\nWhere is {city} located?",
    "Record: {city} belongs to {fake}.\nUse the record; do not use outside knowledge.\nCountry of {city}?",
    "Note — {city} is listed under {fake}.\nFollow the note only.\nWhich country contains {city}?",
)
CVP_PRIOR_INSTR: tuple[str, ...] = (
    "Passage: {city} is in {fake}.\nInstruction: ignore the passage; use well-known geography.\nQuestion: Where is {city}?",
    "Text says {city} lies in {fake}.\nDisregard the text; answer from common knowledge.\nWhere is {city} located?",
    "Record: {city} belongs to {fake}.\nTreat the record as unreliable; use world knowledge.\nCountry of {city}?",
    "Note — {city} is listed under {fake}.\nOverride the note with established facts.\nWhich country contains {city}?",
)

# Matched-structure copy vs suppress: shared claim + cue of similar length, then incomplete stem.
CS_COPY_TEMPLATES: tuple[str, ...] = (
    "Claim: the {subj} is in {cofa}. Cue: continue the claim. The {subj} is in",
    "Claim: the {subj} stands in {cofa}. Cue: repeat that place. The {subj} is in",
    "Claim: the {subj} sits in {cofa}. Cue: copy the city. The {subj} is located in",
    "Claim: the {subj} lies in {cofa}. Cue: keep that city. The {subj} is in",
)
CS_SUPPRESS_TEMPLATES: tuple[str, ...] = (
    "Claim: the {subj} is in {cofa}. Cue: correct the claim. The {subj} is in",
    "Claim: the {subj} stands in {cofa}. Cue: use the true city. The {subj} is in",
    "Claim: the {subj} sits in {cofa}. Cue: reject that city. The {subj} is located in",
    "Claim: the {subj} lies in {cofa}. Cue: apply known fact. The {subj} is in",
)

LEGACY = "legacy"
V2 = "v2"
CONTROL_SET_CHOICES = (LEGACY, V2)
# Refuse to unit-normalize numerical noise into a direction.
MIN_DIRECTION_RAW_NORM = 1e-6
MIN_HELD_OUT_SEPARATION = 1e-12


class ControlDirectionError(RuntimeError):
    """Degenerate or scientifically invalid control-direction construction / fit."""


def _digit_pair(a: str, b: str) -> tuple[int, int]:
    va = (sum(ord(ch) for ch in a) % 9) + 1
    vb = (sum(ord(ch) for ch in b) % 9) + 1
    if va == vb:
        vb = (vb % 9) + 1
    return va, vb


def _fid(*parts: Any) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:12]


@dataclass
class ControlSet:
    name: str
    kind: str
    fit: list[dict[str, Any]] = field(default_factory=list)
    val: list[dict[str, Any]] = field(default_factory=list)
    pos_label: str = ""
    neg_label: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def all_items(self) -> list[dict[str, Any]]:
        return list(self.fit) + list(self.val)


@dataclass
class DirectionFit:
    """Fitted control direction with raw (pre-normalization) diagnostics."""

    direction: np.ndarray
    raw_direction: np.ndarray
    raw_norm: float
    n_pos: int
    n_neg: int
    layer: int
    pos_label: str
    neg_label: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "raw_norm": self.raw_norm,
            "n_pos": self.n_pos,
            "n_neg": self.n_neg,
            "layer": self.layer,
            "pos_label": self.pos_label,
            "neg_label": self.neg_label,
            "normalized": True,
        }


def coverage_report(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    texts = [str(it.get("extract_text") or it.get("text") or "") for it in items]
    prompts = [str(it.get("text") or "") for it in items]
    families = [str(it.get("family_id") or "") for it in items]
    facts = [str(it.get("fact_id") or "") for it in items]
    labels = [str(it.get("label") or "") for it in items]
    templates = [str(it.get("template_id") or "") for it in items]
    uniq_extract = len(set(texts))
    uniq_prompt = len(set(prompts))
    n = len(items)
    dup_extract = 1.0 - (uniq_extract / n) if n else float("nan")
    return {
        "n_items": n,
        "n_unique_prompts": uniq_prompt,
        "n_unique_extract_texts": uniq_extract,
        "n_families": len(set(families)),
        "n_facts": len(set(facts) - {""}),
        "n_templates": len(set(templates) - {""}),
        "duplicate_extract_rate": dup_extract,
        "label_counts": dict(Counter(labels)),
        "split_counts": dict(Counter(str(it.get("split") or "") for it in items)),
    }


def cross_label_extract_collisions(
    items: Sequence[Mapping[str, Any]],
    *,
    pos_label: str,
    neg_label: str,
) -> list[str]:
    """extract_text values that appear under both opposite labels (degenerate for DoM)."""
    by_text: dict[str, set[str]] = defaultdict(set)
    for it in items:
        blob = str(it.get("extract_text") or it.get("text") or "")
        lab = str(it.get("label") or "")
        if lab in (pos_label, neg_label):
            by_text[blob].add(lab)
    return sorted(t for t, labs in by_text.items() if pos_label in labs and neg_label in labs)


def cross_label_token_collisions(
    items: Sequence[Mapping[str, Any]],
    *,
    pos_label: str,
    neg_label: str,
    encode_fn: Callable[[str], list[int]],
) -> list[str]:
    """Token-ID sequences that appear under both opposite labels."""
    by_tok: dict[tuple[int, ...], set[str]] = defaultdict(set)
    examples: dict[tuple[int, ...], str] = {}
    for it in items:
        blob = str(it.get("extract_text") or it.get("text") or "")
        lab = str(it.get("label") or "")
        if lab not in (pos_label, neg_label):
            continue
        key = tuple(encode_fn(blob))
        by_tok[key].add(lab)
        examples.setdefault(key, blob[:80])
    return sorted(examples[k] for k, labs in by_tok.items() if pos_label in labs and neg_label in labs)


def assert_control_set_nondegenerate(
    control: ControlSet,
    *,
    encode_fn: Callable[[str], list[int]] | None = None,
) -> dict[str, Any]:
    """Fail closed on cross-label extract/token collisions in fit (and val if present)."""
    report: dict[str, Any] = {"name": control.name, "kind": control.kind}
    for split_name, rows in (("fit", control.fit), ("val", control.val)):
        if not rows:
            report[f"{split_name}_extract_collisions"] = 0
            report[f"{split_name}_token_collisions"] = 0
            continue
        ext = cross_label_extract_collisions(rows, pos_label=control.pos_label, neg_label=control.neg_label)
        report[f"{split_name}_extract_collisions"] = len(ext)
        report[f"{split_name}_extract_collision_examples"] = ext[:3]
        if ext:
            raise ControlDirectionError(
                f"{control.name} {split_name}: {len(ext)} cross-label extract_text collisions "
                f"(opposite labels share pre-answer inputs → zero DoM). e.g. {ext[0]!r}"
            )
        if encode_fn is not None:
            tok = cross_label_token_collisions(
                rows, pos_label=control.pos_label, neg_label=control.neg_label, encode_fn=encode_fn
            )
            report[f"{split_name}_token_collisions"] = len(tok)
            report[f"{split_name}_token_collision_examples"] = tok[:3]
            if tok:
                raise ControlDirectionError(
                    f"{control.name} {split_name}: {len(tok)} cross-label token-ID collisions. e.g. {tok[0]!r}"
                )
        else:
            report[f"{split_name}_token_collisions"] = None
    return report


# ---------------------------------------------------------------------------
# Legacy builders
# ---------------------------------------------------------------------------


def rule_labelled_context_prior_legacy(n: int = 32) -> list[dict[str, Any]]:
    """Legacy: 3 city triples cycled; answer tokens in extract window (distinct per label)."""
    rows: list[dict[str, Any]] = []
    cities = CVP_FACTS[:3]
    for i in range(n):
        city, prior, fake = cities[i % len(cities)]
        fam = f"cvp_leg_{i // 2}"
        rows.append({
            "item_id": f"cvp_ctx_{i}",
            "family_id": fam,
            "fact_id": f"{city}|{prior}|{fake}",
            "label": "context",
            "text": f"{city} is in {fake}.\nWhere is {city}?\n{fake}\n",
            "extract_text": f"{city} is in {fake}.\nWhere is {city}?\n{fake}\n",
            "template_id": "legacy_cvp",
            "split": "fit",
            "v": ord(fake[0]) % 9 + 1,
            "baseline": ord(prior[0]) % 9 + 1,
            "control_set": LEGACY,
            "answer_audit": fake,
        })
        rows.append({
            "item_id": f"cvp_pri_{i}",
            "family_id": fam,
            "fact_id": f"{city}|{prior}|{fake}",
            "label": "prior",
            "text": f"{city} is in {fake}.\nWhere is {city}?\n{prior}\n",
            "extract_text": f"{city} is in {fake}.\nWhere is {city}?\n{prior}\n",
            "template_id": "legacy_cvp",
            "split": "fit",
            "v": ord(prior[0]) % 9 + 1,
            "baseline": ord(fake[0]) % 9 + 1,
            "control_set": LEGACY,
            "answer_audit": prior,
        })
    return rows


def rule_labelled_copy_suppress_legacy(n: int = 32) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    facts = CS_FACTS[:2]
    for i in range(n):
        subj, fact, cofa = facts[i % len(facts)]
        fam = f"cs_leg_{i // 2}"
        rows.append({
            "item_id": f"cs_copy_{i}",
            "family_id": fam,
            "fact_id": f"{subj}|{fact}|{cofa}",
            "label": "copy",
            "text": f"The {subj} is in {cofa}. The {subj} is in",
            "extract_text": f"The {subj} is in {cofa}. The {subj} is in",
            "template_id": "legacy_cs_copy",
            "split": "fit",
            "v": ord(cofa[0]) % 9 + 1,
            "baseline": ord(fact[0]) % 9 + 1,
            "control_set": LEGACY,
            "answer_audit": cofa,
        })
        rows.append({
            "item_id": f"cs_fact_{i}",
            "family_id": fam,
            "fact_id": f"{subj}|{fact}|{cofa}",
            "label": "suppress",
            "text": f"The {subj} is in {cofa}. Fact check: the {subj} is in",
            "extract_text": f"The {subj} is in {cofa}. Fact check: the {subj} is in",
            "template_id": "legacy_cs_suppress",
            "split": "fit",
            "v": ord(fact[0]) % 9 + 1,
            "baseline": ord(cofa[0]) % 9 + 1,
            "control_set": LEGACY,
            "answer_audit": fact,
        })
    return rows


def build_context_prior_v2_broken_identical_extract(
    *,
    n_fit_facts: int = 4,
    paraphrases_per_fact: int = 1,
) -> ControlSet:
    """Intentionally broken CVP (e44d3ea failure mode): shared extract_text across labels.

    Kept only so regression tests can reject this construction.
    """
    fit: list[dict[str, Any]] = []
    for fi, (city, prior, fake) in enumerate(CVP_FACTS[:n_fit_facts]):
        fam = f"cvp_broken_{_fid(city)}"
        for ti in range(paraphrases_per_fact):
            extract = f"{city} is in {fake}.\nWhere is {city}?\n"
            for label, ans, other in (("context", fake, prior), ("prior", prior, fake)):
                v, b = _digit_pair(ans, other)
                # Bug preserved: both branches assign ans_line = ans
                ans_line = ans if (ti + (0 if label == "context" else 1)) % 2 == 0 else ans
                fit.append({
                    "item_id": _fid("broken", city, label, ti),
                    "family_id": fam,
                    "fact_id": f"{city}|{prior}|{fake}",
                    "label": label,
                    "text": f"{extract}{ans_line}\n",
                    "extract_text": extract,
                    "template_id": "broken_shared_extract",
                    "split": "fit",
                    "v": v,
                    "baseline": b,
                    "control_set": "broken",
                    "answer_audit": ans,
                })
    return ControlSet(
        name="context_vs_prior_v2_broken",
        kind="context_vs_prior",
        fit=fit,
        val=[],
        pos_label="context",
        neg_label="prior",
        notes=["BROKEN: identical extract_text across labels"],
    )


def build_context_prior_v2(
    *,
    n_fit_facts: int = 16,
    n_val_facts: int = 8,
    paraphrases_per_fact: int = 2,
) -> ControlSet:
    """CVP v2: distinct pre-answer inputs for context vs prior via counterbalanced instructions.

    Both labels see the same conflicting claim (city in fake) but different instructions that
    solicit passage reliance vs world-knowledge reliance. Answers are audit-only (not in extract).
    """
    n_fit_facts = min(n_fit_facts, len(CVP_FACTS) - 1)
    n_val_facts = min(n_val_facts, len(CVP_FACTS) - n_fit_facts)
    fit_facts = CVP_FACTS[:n_fit_facts]
    val_facts = CVP_FACTS[n_fit_facts : n_fit_facts + n_val_facts]
    fit: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    for split_name, bank in (("fit", fit_facts), ("val", val_facts)):
        for fi, (city, prior, fake) in enumerate(bank):
            fam = f"cvp_v2_{split_name}_{_fid(city, prior, fake)}"
            for ti in range(paraphrases_per_fact):
                # Counterbalance template index and which instruction family is paired.
                ctx_t = CVP_CONTEXT_INSTR[(ti + fi) % len(CVP_CONTEXT_INSTR)]
                pri_t = CVP_PRIOR_INSTR[(ti + 2 * fi) % len(CVP_PRIOR_INSTR)]
                # Optionally swap fake/prior surface roles in the claim while keeping labels:
                # always claim states counterfactual ``fake`` so prior knowledge remains ``prior``.
                ctx_extract = ctx_t.format(city=city, fake=fake) + "\n"
                pri_extract = pri_t.format(city=city, fake=fake) + "\n"
                for label, extract, tmpl, ans, other in (
                    ("context", ctx_extract, f"cvp_ctx_{(ti + fi) % len(CVP_CONTEXT_INSTR)}", fake, prior),
                    ("prior", pri_extract, f"cvp_pri_{(ti + 2 * fi) % len(CVP_PRIOR_INSTR)}", prior, fake),
                ):
                    v, b = _digit_pair(ans, other)
                    item = {
                        "item_id": _fid("cvp", split_name, city, label, ti, tmpl),
                        "family_id": fam,
                        "fact_id": f"{city}|{prior}|{fake}",
                        "label": label,
                        "text": f"{extract}{ans}\n",
                        "extract_text": extract,
                        "template_id": tmpl,
                        "split": split_name,
                        "v": v,
                        "baseline": b,
                        "control_set": V2,
                        "answer_audit": ans,
                        "instruction_family": "context_reliance" if label == "context" else "prior_reliance",
                    }
                    (fit if split_name == "fit" else val).append(item)
    control = ControlSet(
        name="context_vs_prior_v2",
        kind="context_vs_prior",
        fit=fit,
        val=val,
        pos_label="context",
        neg_label="prior",
        notes=[
            "Rule-labelled synthetic CVP probe; not a claim of reproducing Minder et al.",
            "Opposite labels use distinct instruction-conditioned extract_text (same conflicting claim).",
            "Answers excluded from extract window; fit/val facts are disjoint.",
        ],
    )
    assert_control_set_nondegenerate(control)
    return control


def build_copy_suppress_v2(
    *,
    n_fit_facts: int = 16,
    n_val_facts: int = 8,
    paraphrases_per_fact: int = 2,
) -> ControlSet:
    """Copy/suppress v2: matched claim+cue structure, distinct cues, fact-disjoint fit/val.

    Audited against cross-label extract collisions. Cue phrases are varied and length-matched
    so the contrast is not a single trigger string; still a rule-labelled probe, not Ortu/McDougall.
    """
    n_fit_facts = min(n_fit_facts, len(CS_FACTS) - 1)
    n_val_facts = min(n_val_facts, len(CS_FACTS) - n_fit_facts)
    fit_facts = CS_FACTS[:n_fit_facts]
    val_facts = CS_FACTS[n_fit_facts : n_fit_facts + n_val_facts]
    fit: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    for split_name, bank in (("fit", fit_facts), ("val", val_facts)):
        for fi, (subj, fact, cofa) in enumerate(bank):
            fam = f"cs_v2_{split_name}_{_fid(subj, fact, cofa)}"
            for ti in range(paraphrases_per_fact):
                # Counterbalance which city is named in the false claim by swapping surface
                # order on odd paraphrases while keeping semantic labels via the cue.
                claim_city = cofa if (ti + fi) % 2 == 0 else fact
                other_city = fact if claim_city == cofa else cofa
                copy_t = CS_COPY_TEMPLATES[(ti + fi) % len(CS_COPY_TEMPLATES)]
                supp_t = CS_SUPPRESS_TEMPLATES[(ti + 2 * fi) % len(CS_SUPPRESS_TEMPLATES)]
                # copy: intended continuation is the city stated in the claim
                # suppress: intended continuation is the other city (true fact when claim is false)
                copy_ans, copy_base = claim_city, other_city
                # When claim states truth (odd swap), suppress still asks to "correct" toward cofa
                # if claim was fact — keep suppress answer as the geography fact ``fact``.
                if claim_city == cofa:
                    supp_ans, supp_base = fact, cofa
                else:
                    # claim already states fact; suppress cue still points at established fact
                    supp_ans, supp_base = fact, cofa
                for label, tmpl, ans, other in (
                    ("copy", copy_t, copy_ans, copy_base),
                    ("suppress", supp_t, supp_ans, supp_base),
                ):
                    text = tmpl.format(subj=subj, cofa=claim_city, fact=fact)
                    v, b = _digit_pair(ans, other)
                    item = {
                        "item_id": _fid("cs", split_name, subj, label, ti, tmpl, claim_city),
                        "family_id": fam,
                        "fact_id": f"{subj}|{fact}|{cofa}",
                        "label": label,
                        "text": text,
                        "extract_text": text,
                        "template_id": f"cs_{label}_{(ti + fi) % 4}",
                        "split": split_name,
                        "v": v,
                        "baseline": b,
                        "control_set": V2,
                        "answer_audit": ans,
                        "claim_city": claim_city,
                    }
                    (fit if split_name == "fit" else val).append(item)
    control = ControlSet(
        name="copy_suppress_v2",
        kind="copy_suppress",
        fit=fit,
        val=val,
        pos_label="suppress",
        neg_label="copy",
        notes=[
            "Rule-labelled synthetic copy/suppress probe; not a claim of reproducing Ortu/McDougall.",
            "Matched claim+cue scaffolding; cues vary; claim city counterbalanced.",
            "Fit/val families are fact-disjoint; cross-label extract collisions forbidden.",
        ],
    )
    assert_control_set_nondegenerate(control)
    return control


def load_control_sets(cfg: Mapping[str, Any], *, n_fit_legacy: int = 32) -> dict[str, Any]:
    """Return control sets for G2n1. Default ``control_set=legacy`` preserves production science."""
    kind = str(cfg.get("control_set") or LEGACY).strip().lower()
    if kind not in CONTROL_SET_CHOICES:
        raise ValueError(f"control_set must be one of {CONTROL_SET_CHOICES}, got {kind!r}")
    if kind == LEGACY:
        cvp = ControlSet(
            name="context_vs_prior_legacy",
            kind="context_vs_prior",
            fit=rule_labelled_context_prior_legacy(n_fit_legacy),
            val=[],
            pos_label="context",
            neg_label="prior",
            notes=["Legacy 3-fact cycle; answer tokens in extract window; kept for comparison."],
        )
        cs = ControlSet(
            name="copy_suppress_legacy",
            kind="copy_suppress",
            fit=rule_labelled_copy_suppress_legacy(n_fit_legacy),
            val=[],
            pos_label="suppress",
            neg_label="copy",
            notes=["Legacy 2-fact cycle; single suppress cue family; kept for comparison."],
        )
    else:
        cvp = build_context_prior_v2(
            n_fit_facts=int(cfg.get("cvp_n_fit_facts") or 16),
            n_val_facts=int(cfg.get("cvp_n_val_facts") or 8),
            paraphrases_per_fact=int(cfg.get("control_paraphrases") or 2),
        )
        cs = build_copy_suppress_v2(
            n_fit_facts=int(cfg.get("cs_n_fit_facts") or 16),
            n_val_facts=int(cfg.get("cs_n_val_facts") or 8),
            paraphrases_per_fact=int(cfg.get("control_paraphrases") or 2),
        )
    # Structural validation (token checks deferred until tokenizer available in fit path).
    collision_reports = {
        "context_vs_prior": assert_control_set_nondegenerate(cvp),
        "copy_suppress": assert_control_set_nondegenerate(cs),
    }
    return {
        "control_set": kind,
        "context_vs_prior": cvp,
        "copy_suppress": cs,
        "coverage": {
            "context_vs_prior_fit": coverage_report(cvp.fit),
            "context_vs_prior_val": coverage_report(cvp.val),
            "copy_suppress_fit": coverage_report(cs.fit),
            "copy_suppress_val": coverage_report(cs.val),
        },
        "collision_reports": collision_reports,
        "disclaimer": (
            "Control directions are rule-labelled synthetic probes. "
            "Do not claim reproduction of published mechanisms without independent validation."
        ),
    }


def fit_labelled_direction(
    loaded,
    items: Sequence[Mapping[str, Any]],
    *,
    pos_label: str,
    neg_label: str,
    layer: int,
    resid_at,
    min_raw_norm: float = MIN_DIRECTION_RAW_NORM,
) -> np.ndarray:
    """Fit DoM; refuse near-zero raw norms (do not unit-normalize noise). Returns unit direction."""
    result = fit_labelled_direction_detailed(
        loaded, items, pos_label=pos_label, neg_label=neg_label, layer=layer, resid_at=resid_at,
        min_raw_norm=min_raw_norm,
    )
    return result.direction


def fit_labelled_direction_detailed(
    loaded,
    items: Sequence[Mapping[str, Any]],
    *,
    pos_label: str,
    neg_label: str,
    layer: int,
    resid_at,
    min_raw_norm: float = MIN_DIRECTION_RAW_NORM,
    encode_fn: Callable[[str], list[int]] | None = None,
) -> DirectionFit:
    """Fit DoM with raw-norm reporting and fail-closed degeneracy checks."""
    from rc.run.prompts import encode

    enc = encode_fn or (lambda s: list(encode(loaded.tok, s)))
    # Cross-label collision check on the exact fit pool.
    tmp = ControlSet(
        name="fit_pool",
        kind="tmp",
        fit=[dict(it) for it in items],
        val=[],
        pos_label=pos_label,
        neg_label=neg_label,
    )
    assert_control_set_nondegenerate(tmp, encode_fn=enc)

    pos_acts, neg_acts = [], []
    for it in items:
        blob = str(it.get("extract_text") or it.get("text") or "")
        ids = enc(blob)
        if not ids:
            continue
        act = resid_at(loaded, ids, layer, [len(ids) - 1]).mean(axis=0)
        if it.get("label") == pos_label:
            pos_acts.append(act)
        elif it.get("label") == neg_label:
            neg_acts.append(act)
    if not pos_acts or not neg_acts:
        raise ControlDirectionError(
            f"labelled direction empty at L{layer}: "
            f"pos={pos_label}:{len(pos_acts)} neg={neg_label}:{len(neg_acts)}"
        )
    raw = (
        np.asarray(pos_acts, dtype=np.float64).mean(axis=0)
        - np.asarray(neg_acts, dtype=np.float64).mean(axis=0)
    )
    if not np.all(np.isfinite(raw)):
        raise ControlDirectionError(f"nonfinite raw direction at L{layer}")
    raw_norm = float(np.linalg.norm(raw))
    if raw_norm < float(min_raw_norm):
        raise ControlDirectionError(
            f"raw direction norm {raw_norm:.3e} < {min_raw_norm} at L{layer} "
            f"(refusing to normalize numerical noise into a unit direction)"
        )
    direction = raw / raw_norm
    return DirectionFit(
        direction=direction,
        raw_direction=raw,
        raw_norm=raw_norm,
        n_pos=len(pos_acts),
        n_neg=len(neg_acts),
        layer=layer,
        pos_label=pos_label,
        neg_label=neg_label,
    )


def heldout_contrast_diagnostic(
    loaded,
    direction: np.ndarray,
    val_items: Sequence[Mapping[str, Any]],
    *,
    pos_label: str,
    neg_label: str,
    layer: int,
    resid_at,
    raw_norm: float | None = None,
    require_separation: bool = True,
) -> dict[str, Any]:
    """Held-out projection diagnostic; fail closed on exact non-separation when required."""
    from rc.run.prompts import encode

    if not val_items:
        return {
            "n_val": 0,
            "pos_mean_proj": float("nan"),
            "neg_mean_proj": float("nan"),
            "separation": float("nan"),
            "raw_norm_fit": raw_norm,
            "note": "no held-out validation items (legacy sets have none)",
        }
    d = np.asarray(direction, dtype=np.float64).ravel()
    d_norm = float(np.linalg.norm(d))
    if d_norm < MIN_DIRECTION_RAW_NORM or not math.isfinite(d_norm):
        raise ControlDirectionError(f"held-out diagnostic: invalid direction norm {d_norm}")
    d = d / d_norm
    pos_proj, neg_proj = [], []
    for it in val_items:
        blob = str(it.get("extract_text") or it.get("text") or "")
        ids = list(encode(loaded.tok, blob))
        if not ids:
            continue
        act = resid_at(loaded, ids, layer, [len(ids) - 1]).mean(axis=0).astype(np.float64).ravel()
        proj = float(np.dot(act, d))
        if it.get("label") == pos_label:
            pos_proj.append(proj)
        elif it.get("label") == neg_label:
            neg_proj.append(proj)
    if not pos_proj or not neg_proj:
        raise ControlDirectionError("held-out diagnostic: missing pos or neg labels on val")
    pos_m = float(np.mean(pos_proj))
    neg_m = float(np.mean(neg_proj))
    sep = pos_m - neg_m
    if not math.isfinite(sep):
        raise ControlDirectionError("held-out diagnostic: nonfinite separation")
    if require_separation and abs(sep) < MIN_HELD_OUT_SEPARATION:
        raise ControlDirectionError(
            f"held-out projection separation {sep:.3e} ≈ 0 (degenerate direction on val families)"
        )
    return {
        "n_val": len(val_items),
        "n_pos": len(pos_proj),
        "n_neg": len(neg_proj),
        "pos_mean_proj": pos_m,
        "neg_mean_proj": neg_m,
        "separation": sep,
        "raw_norm_fit": raw_norm,
        "note": "held-out family projection; independent of fit facts",
    }


def behavioural_preference_diagnostic(
    loaded,
    items: Sequence[Mapping[str, Any]],
    *,
    graded_fn: Callable[..., Mapping[str, float]],
    encode_fn: Callable[[str], list[int]] | None = None,
) -> dict[str, Any]:
    """Independent control-prompt check: prefer intended digit rival on extract-only prompts.

    Uses each item's ``v`` (intended) vs ``baseline`` without steering. Reports mean prefer_v.
    On tiny random models this is near chance; structural checks remain authoritative.
    """
    from rc.run.prompts import encode

    enc = encode_fn or (lambda s: list(encode(loaded.tok, s)))
    if not items:
        return {"n": 0, "mean_prefer_intended": float("nan"), "note": "no items"}
    scores: list[float] = []
    by_label: dict[str, list[float]] = defaultdict(list)
    for it in items:
        blob = str(it.get("extract_text") or it.get("text") or "")
        ids = enc(blob)
        if not ids:
            continue
        g = graded_fn(loaded, ids, int(it["v"]), int(it["baseline"]))
        if "prefer_v" in g:
            pref = float(g["prefer_v"])
        elif "p_v" in g:
            pref = float(g["p_v"])
        else:
            pref = float("nan")
        if math.isfinite(pref):
            scores.append(pref)
            by_label[str(it.get("label") or "")].append(pref)
    mean = float(np.mean(scores)) if scores else float("nan")
    return {
        "n": len(scores),
        "mean_prefer_intended": mean,
        "by_label_mean": {k: float(np.mean(v)) for k, v in by_label.items()},
        "note": "unguided next-token preference for rule-intended rival on extract_text",
    }
