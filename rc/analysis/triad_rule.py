"""Apply the triad decision rule (prereg/triad_rule.md) to per-triad model answers.

A triad is three minimal variants of one program. Each candidate mechanism (value, instruction,
binding) predicts one answer per variant. A triad is labelled with the pattern whose three
predictions all equal the model's three answers, "none" when no pattern matches, and "unmatched"
when the triad is incomplete (a variant is missing or its answer did not parse).

Across triads the rule reports win shares per family, compares the primary pattern with the
strongest control under a family bootstrap, calls the result "mixed" when a family x pattern
permutation test shows families disagree, and reports agreement between labels from free
generation and from teacher-forced scoring. Numeric thresholds come from prereg/thresholds.yaml.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rc.analysis.stats import MIN_CLUSTERS, family_bootstrap
from rc.common.manifest import ROOT

PATTERNS = ("value", "instruction", "binding")
NONE = "none"
UNMATCHED = "unmatched"
MIXED = "mixed"
LABELS = (*PATTERNS, NONE, UNMATCHED)
COMPLETE_LABELS = (*PATTERNS, NONE)
THRESHOLD_KEYS = ("max_unmatched_share", "min_primary_share", "min_margin", "mixed_alpha",
                  "min_teacher_forced_agreement")


def _norm(answer: Any) -> str:
    return str(answer).strip()


def label_triad(answers: Sequence[Any], predictions: Mapping[str, Sequence[Any]]) -> str:
    """Label one triad. answers holds the model's three answers, None for a missing or unparsed one.

    predictions maps each rival (in {value, instruction, binding[, none]}) to its three predicted
    answers. Raises ValueError when two rivals predict the same three answers, because such a triad
    cannot tell them apart. When "none" is included in predictions, any triple matching none of the
    rivals is labelled "unmatched" (per prereg/triad_rule.md); when omitted, no match returns "none".
    """
    unknown = set(predictions) - set(COMPLETE_LABELS)
    if unknown:
        raise ValueError(f"unknown patterns: {sorted(unknown)}")
    preds = {}
    for pattern, p in predictions.items():
        if len(p) != 3:
            raise ValueError(f"pattern {pattern} must predict three answers")
        preds[pattern] = tuple(_norm(x) for x in p)
    if len(set(preds.values())) != len(preds):
        raise ValueError("triad is not diagnostic: two patterns predict the same answers")
    if len(answers) != 3 or any(a is None for a in answers):
        return UNMATCHED
    got = tuple(_norm(a) for a in answers)
    for pattern in COMPLETE_LABELS:
        if preds.get(pattern) == got:
            return pattern
    return UNMATCHED if NONE in preds else NONE


def label_triads(records: Iterable[Mapping[str, Any]], answers_key: str = "answers") -> list[dict[str, Any]]:
    """Label records with keys triad_id, family, predictions and answers_key. Returns triad_id, family, label."""
    out = []
    for r in records:
        out.append(dict(triad_id=r["triad_id"], family=r["family"],
                        label=label_triad(r[answers_key], r["predictions"])))
    return out


def _check_labels(labels: Sequence[str], families: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
    lab = np.asarray(labels, dtype=object)
    fam = np.asarray(families, dtype=object)
    if lab.shape != fam.shape:
        raise ValueError("labels and families must be the same length")
    bad = set(lab.tolist()) - set(LABELS)
    if bad:
        raise ValueError(f"unknown labels: {sorted(bad)}")
    return lab, fam


def _complete(labels: Sequence[str], families: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
    """Labels and families with unmatched triads dropped (used by bootstrap / permutation tests)."""
    lab, fam = _check_labels(labels, families)
    keep = lab != UNMATCHED
    return lab[keep], fam[keep]


def win_shares(labels: Sequence[str], families: Sequence[Any]) -> dict[str, Any]:
    """Win share per pattern = labelled triads / all scored triads (unmatched in the denominator).

    Computed per family, then available pooled. Matches prereg/triad_rule.md step 3 and PI decision D3.
    """
    lab_all, fam_all = _check_labels(labels, families)

    def shares(sel_lab: np.ndarray) -> dict[str, Any]:
        n_all = len(sel_lab)
        c = Counter(sel_lab.tolist())
        n_complete = n_all - int(c.get(UNMATCHED, 0))
        row: dict[str, Any] = {k: (c[k] / n_all if n_all else float("nan")) for k in COMPLETE_LABELS}
        row.update(n_complete=n_complete, unmatched_share=(c.get(UNMATCHED, 0) / n_all if n_all else float("nan")))
        return row

    by_family = {}
    for f in sorted(set(fam_all.tolist()), key=str):
        by_family[str(f)] = shares(lab_all[fam_all == f])
    return dict(by_family=by_family, pooled=shares(lab_all))


def primary_vs_control(
    labels: Sequence[str], families: Sequence[Any], primary: str | None = None,
    n_boot: int = 4000, seed: int = 0, alpha: float = 0.05, min_families: int = MIN_CLUSTERS,
) -> dict[str, Any]:
    """Primary pattern share minus the strongest control pattern share, with a family bootstrap interval.

    primary defaults to the pattern with the largest pooled share; the strongest control is the other
    pattern with the largest pooled share. The per-triad score is 1 for a primary win, -1 for a
    control win and 0 otherwise, so its mean is the share difference.
    """
    lab, fam = _complete(labels, families)
    if len(lab) == 0:
        raise ValueError("no complete triads")
    share = {p: float(np.mean(lab == p)) for p in PATTERNS}
    if primary is None:
        primary = max(PATTERNS, key=lambda p: (share[p], -PATTERNS.index(p)))
    if primary not in PATTERNS:
        raise ValueError(f"primary must be one of {PATTERNS}")
    controls = [p for p in PATTERNS if p != primary]
    control = max(controls, key=lambda p: (share[p], -PATTERNS.index(p)))
    score = (lab == primary).astype(float) - (lab == control).astype(float)
    boot = family_bootstrap(score, fam.astype(str), n_boot=n_boot, seed=seed, alpha=alpha,
                            min_families=min_families)
    return dict(primary=primary, control=control, primary_share=share[primary], control_share=share[control],
                diff=boot["estimate"], lo=boot["lo"], hi=boot["hi"], interval_ok=boot["interval_ok"],
                n_families=boot["n_families"], n_complete=int(len(lab)))


def _chi2(table: np.ndarray) -> float:
    expected = table.sum(axis=1, keepdims=True) * table.sum(axis=0, keepdims=True) / table.sum()
    mask = expected > 0
    return float((((table - expected) ** 2)[mask] / expected[mask]).sum())


def family_pattern_permutation(
    labels: Sequence[str], families: Sequence[Any], n_perm: int = 10000, seed: int = 0,
) -> dict[str, Any]:
    """Permutation test of independence between family and label over complete triads.

    The statistic is the chi-square of the family x label table; labels are shuffled across triads.
    The p-value is (1 + #{permuted >= observed}) / (1 + n_perm).
    """
    lab, fam = _complete(labels, families)
    if len(lab) == 0:
        raise ValueError("no complete triads")
    fam_codes = np.unique(fam.astype(str), return_inverse=True)[1]
    lab_codes = np.array([COMPLETE_LABELS.index(x) for x in lab])
    n_fam, n_lab = int(fam_codes.max()) + 1, len(COMPLETE_LABELS)

    def table(codes: np.ndarray) -> np.ndarray:
        return np.bincount(fam_codes * n_lab + codes, minlength=n_fam * n_lab).reshape(n_fam, n_lab).astype(float)

    observed = _chi2(table(lab_codes))
    if n_fam < 2:
        return dict(statistic=observed, p_value=1.0, n_perm=0, n_families=n_fam)
    rng = np.random.default_rng(seed)
    hits = sum(_chi2(table(rng.permutation(lab_codes))) >= observed - 1e-12 for _ in range(n_perm))
    return dict(statistic=observed, p_value=(1 + hits) / (1 + n_perm), n_perm=n_perm, n_families=n_fam)


def teacher_forced_agreement(
    generated: Sequence[str], teacher_forced: Sequence[str], families: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Agreement between labels from free generation and from teacher-forced scoring of the same triads.

    Triads unmatched under either method are left out. Returns dict(agreement, kappa, n, by_family).
    """
    g = np.asarray(generated, dtype=object)
    t = np.asarray(teacher_forced, dtype=object)
    if g.shape != t.shape:
        raise ValueError("generated and teacher_forced must be the same length")
    keep = (g != UNMATCHED) & (t != UNMATCHED)
    g, t = g[keep], t[keep]
    n = len(g)
    if n == 0:
        return dict(agreement=float("nan"), kappa=float("nan"), n=0, by_family={})
    agree = float(np.mean(g == t))
    pe = sum(float(np.mean(g == k)) * float(np.mean(t == k)) for k in COMPLETE_LABELS)
    kappa = (agree - pe) / (1 - pe) if pe < 1 else float("nan")
    by_family = {}
    if families is not None:
        fam = np.asarray(families, dtype=object)[keep]
        for f in sorted(set(fam.tolist()), key=str):
            sel = fam == f
            by_family[str(f)] = dict(agreement=float(np.mean(g[sel] == t[sel])), n=int(sel.sum()))
    return dict(agreement=agree, kappa=float(kappa), n=n, by_family=by_family)


def load_thresholds(root: Path = ROOT, path: Path | str | None = None) -> dict[str, float]:
    """Read the triad_rule block of a thresholds YAML.

    ``path`` defaults to ``<root>/prereg/thresholds.yaml``. Raises ValueError if any required
    triad_rule value is unset.
    """
    import yaml

    thresholds_path = Path(path) if path is not None else Path(root) / "prereg" / "thresholds.yaml"
    if not thresholds_path.is_absolute():
        thresholds_path = Path(root) / thresholds_path
    data = yaml.safe_load(thresholds_path.read_text(encoding="utf-8")) or {}
    block = data.get("triad_rule") or {}
    missing = [k for k in THRESHOLD_KEYS if block.get(k) is None]
    if missing:
        raise ValueError(f"{thresholds_path} triad_rule has no value for: {', '.join(missing)}")
    return {k: float(block[k]) for k in THRESHOLD_KEYS}


def decide(
    labels: Sequence[str], families: Sequence[Any], thresholds: Mapping[str, float],
    teacher_forced: Sequence[str] | None = None, primary: str | None = None,
    n_boot: int = 4000, n_perm: int = 10000, seed: int = 0,
) -> dict[str, Any]:
    """Overall verdict: one of value, instruction, binding, none, mixed or unmatched, with its evidence.

    In order: "unmatched" if the unmatched share exceeds max_unmatched_share; "mixed" if the family x
    pattern permutation p-value is below mixed_alpha; the primary pattern if its pooled win share
    (unmatched in the denominator; PI decision D3 / ``win_shares``) is at least min_primary_share and
    the lower bound of the complete-triad bootstrap contrast (primary - strongest control) exceeds
    min_margin; otherwise "none". Teacher-forced agreement is reported and checked against
    min_teacher_forced_agreement but does not change the verdict.
    """
    shares = win_shares(labels, families)
    out: dict[str, Any] = dict(shares=shares)
    if shares["pooled"]["unmatched_share"] > thresholds["max_unmatched_share"] or shares["pooled"]["n_complete"] == 0:
        out["label"] = UNMATCHED
        return out
    out["permutation"] = family_pattern_permutation(labels, families, n_perm=n_perm, seed=seed)
    out["contrast"] = c = primary_vs_control(labels, families, primary=primary, n_boot=n_boot, seed=seed)
    # D3: gate on win_shares (unmatched in denominator), not the complete-only contrast share.
    primary_share = float(shares["pooled"][c["primary"]])
    out["primary_share"] = primary_share
    if teacher_forced is not None:
        tf = teacher_forced_agreement(labels, teacher_forced, families)
        tf["ok"] = bool(tf["agreement"] >= thresholds["min_teacher_forced_agreement"])
        out["teacher_forced"] = tf
    if out["permutation"]["p_value"] < thresholds["mixed_alpha"]:
        out["label"] = MIXED
    elif c["interval_ok"] and primary_share >= thresholds["min_primary_share"] and c["lo"] > thresholds["min_margin"]:
        out["label"] = c["primary"]
    else:
        out["label"] = NONE
    return out


WORKED_EXAMPLE_PRED: dict[str, tuple[int, int, int]] = {
    "value": (225, 225, 207),
    "instruction": (195, 186, 195),
    "binding": (165, 165, 165),
    "none": (120, 120, 120),
}


def classify_counts(
    counts: Sequence[int],
    predictions: Mapping[str, Sequence[Any]] | None = None,
) -> str:
    """Label observed donor-patch outputs against oracle predictions (default: worked example in prereg/triad_rule.md)."""
    return label_triad(counts, predictions if predictions is not None else WORKED_EXAMPLE_PRED)
