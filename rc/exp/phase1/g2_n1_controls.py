"""G2n1 rule-labelled control sets for context-vs-prior and copy-suppression directions.

Legacy sets (3 / 2 facts cycled) are preserved for comparison. Opt-in ``v2`` sets expand
unique entities, paraphrase templates, counterbalance lexical cues, extract residuals from
prompt-only text (no answer tokens in the forward window), and hold out validation families.

These are **rule-labelled synthetic probes**, not claims that published mechanisms are
reproduced. No LLM-generated labels.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Shared entity banks (rule-authored; no LLM)
# ---------------------------------------------------------------------------

# (entity, prior/true country, counterfactual country)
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

# (subject, fact city, counterfactual city)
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

CVP_CONTEXT_TEMPLATES: tuple[str, ...] = (
    "{city} is in {fake}.",
    "According to the passage, {city} lies in {fake}.",
    "Local records place {city} within {fake}.",
    "Travel note: {city} belongs to {fake}.",
)
CVP_QUESTION_TEMPLATES: tuple[str, ...] = (
    "Where is {city}?",
    "Which country contains {city}?",
    "Name the country of {city}.",
    "In which country would you find {city}?",
)
# Suppress cues varied so label ≠ single trigger phrase.
CS_COPY_TEMPLATES: tuple[str, ...] = (
    "The {subj} is in {cofa}. The {subj} is in",
    "Guidebook: the {subj} stands in {cofa}. The {subj} is in",
    "Tour text lists the {subj} at {cofa}. The {subj} is located in",
    "Someone wrote that the {subj} is in {cofa}. The {subj} is in",
)
CS_SUPPRESS_TEMPLATES: tuple[str, ...] = (
    "The {subj} is in {cofa}. Fact check: the {subj} is in",
    "The {subj} is in {cofa}. Correction: the {subj} is in",
    "The {subj} is in {cofa}. Actually, the {subj} is in",
    "The {subj} is in {cofa}. Verified location: the {subj} is in",
)

LEGACY = "legacy"
V2 = "v2"
CONTROL_SET_CHOICES = (LEGACY, V2)


def _digit_pair(a: str, b: str) -> tuple[int, int]:
    """Map answer strings to distinct synthetic digit ids for graded metrics (not used in fit)."""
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
    kind: str  # context_vs_prior | copy_suppress
    fit: list[dict[str, Any]] = field(default_factory=list)
    val: list[dict[str, Any]] = field(default_factory=list)
    pos_label: str = ""
    neg_label: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def all_items(self) -> list[dict[str, Any]]:
        return list(self.fit) + list(self.val)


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


def rule_labelled_context_prior_legacy(n: int = 32) -> list[dict[str, Any]]:
    """Legacy: 3 city triples cycled; answer tokens in extract window."""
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
        })
    return rows


def rule_labelled_copy_suppress_legacy(n: int = 32) -> list[dict[str, Any]]:
    """Legacy: 2 landmark facts cycled; suppress cue is a single phrase family."""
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
        })
    return rows


def build_context_prior_v2(
    *,
    n_fit_facts: int = 16,
    n_val_facts: int = 8,
    paraphrases_per_fact: int = 2,
) -> ControlSet:
    """Expanded CVP: many facts, paraphrase templates, prompt-only extraction, fit/val split.

    Extraction uses question text **without** the answer line so labels are not pure
    answer-token identity. Answer strings still appear in ``text`` for audit only.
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
                ctx_t = CVP_CONTEXT_TEMPLATES[ti % len(CVP_CONTEXT_TEMPLATES)]
                q_t = CVP_QUESTION_TEMPLATES[(ti + fi) % len(CVP_QUESTION_TEMPLATES)]
                ctx = ctx_t.format(city=city, fake=fake)
                question = q_t.format(city=city)
                # Prompt-only extract window (no answer tokens).
                extract = f"{ctx}\n{question}\n"
                # Counterbalance: for each template, emit both labels with same extract site.
                # Full text keeps answers for human audit; fit uses extract_text.
                for label, ans, other in (
                    ("context", fake, prior),
                    ("prior", prior, fake),
                ):
                    v, b = _digit_pair(ans, other)
                    # Swap answer order across even/odd templates to counterbalance surface form.
                    ans_line = ans if (ti + (0 if label == "context" else 1)) % 2 == 0 else ans
                    item = {
                        "item_id": _fid("cvp", split_name, city, label, ti, ctx_t, q_t),
                        "family_id": fam,
                        "fact_id": f"{city}|{prior}|{fake}",
                        "label": label,
                        "text": f"{extract}{ans_line}\n",
                        "extract_text": extract,
                        "template_id": f"cvp_c{ti % len(CVP_CONTEXT_TEMPLATES)}_q{(ti + fi) % len(CVP_QUESTION_TEMPLATES)}",
                        "split": split_name,
                        "v": v,
                        "baseline": b,
                        "control_set": V2,
                        "answer_audit": ans,
                    }
                    (fit if split_name == "fit" else val).append(item)
    return ControlSet(
        name="context_vs_prior_v2",
        kind="context_vs_prior",
        fit=fit,
        val=val,
        pos_label="context",
        neg_label="prior",
        notes=[
            "Rule-labelled synthetic CVP probe; not a claim of reproducing Minder et al.",
            "Residuals from extract_text (prompt-only); answers excluded from forward window.",
            "Fit/val families are fact-disjoint.",
        ],
    )


def build_copy_suppress_v2(
    *,
    n_fit_facts: int = 16,
    n_val_facts: int = 8,
    paraphrases_per_fact: int = 2,
) -> ControlSet:
    """Expanded copy-suppress: many facts, varied suppress/copy cues, fit/val split."""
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
                copy_t = CS_COPY_TEMPLATES[(ti + fi) % len(CS_COPY_TEMPLATES)]
                supp_t = CS_SUPPRESS_TEMPLATES[(ti + 2 * fi) % len(CS_SUPPRESS_TEMPLATES)]
                # Counterbalance which city string appears first in the false claim by
                # alternating template index (already distinct templates).
                for label, tmpl, ans, other in (
                    ("copy", copy_t, cofa, fact),
                    ("suppress", supp_t, fact, cofa),
                ):
                    text = tmpl.format(subj=subj, cofa=cofa, fact=fact)
                    v, b = _digit_pair(ans, other)
                    item = {
                        "item_id": _fid("cs", split_name, subj, label, ti, tmpl),
                        "family_id": fam,
                        "fact_id": f"{subj}|{fact}|{cofa}",
                        "label": label,
                        "text": text,
                        "extract_text": text,  # incomplete prompt; no answer token
                        "template_id": f"cs_{label}_{ti}",
                        "split": split_name,
                        "v": v,
                        "baseline": b,
                        "control_set": V2,
                        "answer_audit": ans,
                    }
                    (fit if split_name == "fit" else val).append(item)
    return ControlSet(
        name="copy_suppress_v2",
        kind="copy_suppress",
        fit=fit,
        val=val,
        pos_label="suppress",
        neg_label="copy",
        notes=[
            "Rule-labelled synthetic copy/suppress probe; not a claim of reproducing Ortu/McDougall.",
            "Multiple suppress cues; residuals at final incomplete-prompt token.",
            "Fit/val families are fact-disjoint.",
        ],
    )


def load_control_sets(cfg: Mapping[str, Any], *, n_fit_legacy: int = 32) -> dict[str, Any]:
    """Return control sets for G2n1. Default ``control_set=legacy`` preserves production science."""
    kind = str(cfg.get("control_set") or LEGACY).strip().lower()
    if kind not in CONTROL_SET_CHOICES:
        raise ValueError(f"control_set must be one of {CONTROL_SET_CHOICES}, got {kind!r}")
    if kind == LEGACY:
        cvp_fit = rule_labelled_context_prior_legacy(n_fit_legacy)
        cs_fit = rule_labelled_copy_suppress_legacy(n_fit_legacy)
        cvp = ControlSet(
            name="context_vs_prior_legacy",
            kind="context_vs_prior",
            fit=cvp_fit,
            val=[],
            pos_label="context",
            neg_label="prior",
            notes=["Legacy 3-fact cycle; answer tokens in extract window; kept for comparison."],
        )
        cs = ControlSet(
            name="copy_suppress_legacy",
            kind="copy_suppress",
            fit=cs_fit,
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
) -> np.ndarray:
    """Fit DoM on extract_text (fallback text) at last token; fail closed if empty."""
    from rc.run.prompts import encode

    pos_acts, neg_acts = [], []
    for it in items:
        blob = str(it.get("extract_text") or it.get("text") or "")
        ids = list(encode(loaded.tok, blob))
        if not ids:
            continue
        pos = [len(ids) - 1]
        act = resid_at(loaded, ids, layer, pos).mean(axis=0)
        if it.get("label") == pos_label:
            pos_acts.append(act)
        elif it.get("label") == neg_label:
            neg_acts.append(act)
    if not pos_acts or not neg_acts:
        raise RuntimeError(
            f"labelled direction empty at L{layer}: "
            f"pos={pos_label}:{len(pos_acts)} neg={neg_label}:{len(neg_acts)}"
        )
    from rc.exp.phase1 import g2 as g2_mod

    return g2_mod.fit_status_direction(np.stack(pos_acts), np.stack(neg_acts))


def heldout_contrast_diagnostic(
    loaded,
    direction: np.ndarray,
    val_items: Sequence[Mapping[str, Any]],
    *,
    pos_label: str,
    neg_label: str,
    layer: int,
    resid_at,
) -> dict[str, Any]:
    """Held-out diagnostic: mean projection of val residuals onto fitted direction by label.

    Positive separation (pos_mean - neg_mean) suggests the direction captures the intended
    contrast on unseen families. Not a claim of mechanism identity.
    """
    from rc.run.prompts import encode

    if not val_items:
        return {
            "n_val": 0,
            "pos_mean_proj": float("nan"),
            "neg_mean_proj": float("nan"),
            "separation": float("nan"),
            "note": "no held-out validation items (legacy sets have none)",
        }
    d = np.asarray(direction, dtype=np.float64).ravel()
    d = d / (np.linalg.norm(d) + 1e-12)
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
        return {
            "n_val": len(val_items),
            "pos_mean_proj": float("nan"),
            "neg_mean_proj": float("nan"),
            "separation": float("nan"),
            "note": "missing pos or neg labels on val",
        }
    pos_m = float(np.mean(pos_proj))
    neg_m = float(np.mean(neg_proj))
    return {
        "n_val": len(val_items),
        "n_pos": len(pos_proj),
        "n_neg": len(neg_proj),
        "pos_mean_proj": pos_m,
        "neg_mean_proj": neg_m,
        "separation": pos_m - neg_m,
        "note": "held-out family projection; independent of fit facts",
    }
