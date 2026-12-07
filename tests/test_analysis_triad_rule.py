"""Triad labels, win shares, primary versus strongest control, the mixed permutation test and teacher-forced agreement."""
from __future__ import annotations

import numpy as np
import pytest

from rc.analysis import triad_rule as tr
from rc.common.manifest import ROOT

PRED = {"value": (33, 33, 40), "instruction": (10, 33, 10), "binding": (33, 10, 33)}
THRESHOLDS = dict(max_unmatched_share=0.2, min_primary_share=0.5, min_margin=0.1, mixed_alpha=0.01,
                  min_teacher_forced_agreement=0.8)


@pytest.mark.parametrize("answers,label", [
    ((33, 33, 40), "value"),
    (("10", " 33", "10"), "instruction"),
    ((33, 10, 33), "binding"),
    ((33, 33, 33), "none"),
    ((33, None, 40), "unmatched"),
    ((33, 33), "unmatched"),
])
def test_label_triad(answers, label):
    assert tr.label_triad(answers, PRED) == label


def test_non_diagnostic_triad_refused():
    with pytest.raises(ValueError, match="not diagnostic"):
        tr.label_triad((1, 2, 3), {"value": (1, 2, 3), "binding": (1, 2, 3)})
    with pytest.raises(ValueError, match="unknown patterns"):
        tr.label_triad((1, 2, 3), {"stale": (1, 2, 3)})


def test_label_triads_records():
    recs = [dict(triad_id="t1", family="R1", predictions=PRED, answers=(33, 33, 40), tf=(33, 10, 33))]
    assert tr.label_triads(recs) == [dict(triad_id="t1", family="R1", label="value")]
    assert tr.label_triads(recs, answers_key="tf")[0]["label"] == "binding"


def test_win_shares():
    # Denominator is all scored triads (unmatched counts); prereg step 3 / D3.
    labels = ["value", "value", "none", "unmatched", "instruction", "binding"]
    fams = ["a", "a", "a", "a", "b", "b"]
    s = tr.win_shares(labels, fams)
    assert s["by_family"]["a"]["value"] == pytest.approx(2 / 4)
    assert s["by_family"]["a"]["unmatched_share"] == pytest.approx(0.25)
    assert s["by_family"]["b"]["binding"] == pytest.approx(0.5)
    assert s["pooled"]["n_complete"] == 5 and s["pooled"]["value"] == pytest.approx(2 / 6)


def planted(rng, shares_by_family, per_family=60):
    labels, fams = [], []
    for fam, probs in shares_by_family.items():
        labels += list(rng.choice(tr.COMPLETE_LABELS, size=per_family, p=probs))
        fams += [fam] * per_family
    return labels, fams


VALUE_WINS = [0.7, 0.1, 0.1, 0.1]
INSTR_WINS = [0.1, 0.7, 0.1, 0.1]
UNIFORM = [0.25, 0.25, 0.25, 0.25]


def test_primary_vs_control_planted_value():
    rng = np.random.default_rng(0)
    labels, fams = planted(rng, {f"F{i}": VALUE_WINS for i in range(8)})
    c = tr.primary_vs_control(labels, fams, n_boot=2000)
    assert c["primary"] == "value" and c["control"] in ("instruction", "binding")
    assert c["interval_ok"] and c["lo"] > 0.4
    named = tr.primary_vs_control(labels, fams, primary="binding", n_boot=500)
    assert named["control"] == "value" and named["hi"] < 0


def test_permutation_detects_family_disagreement():
    rng = np.random.default_rng(1)
    split = {f"F{i}": (VALUE_WINS if i % 2 else INSTR_WINS) for i in range(8)}
    labels, fams = planted(rng, split)
    assert tr.family_pattern_permutation(labels, fams, n_perm=2000)["p_value"] < 0.001
    labels, fams = planted(rng, {f"F{i}": VALUE_WINS for i in range(8)})
    assert tr.family_pattern_permutation(labels, fams, n_perm=2000)["p_value"] > 0.01


def test_permutation_null_is_roughly_uniform():
    rng = np.random.default_rng(2)
    ps = []
    for s in range(200):
        labels, fams = planted(rng, {f"F{i}": UNIFORM for i in range(6)}, per_family=30)
        ps.append(tr.family_pattern_permutation(labels, fams, n_perm=199, seed=s)["p_value"])
    assert 0.02 <= np.mean(np.asarray(ps) < 0.05) <= 0.09


def test_teacher_forced_agreement():
    gen = ["value", "value", "instruction", "none", "unmatched"]
    tf = ["value", "binding", "instruction", "none", "value"]
    r = tr.teacher_forced_agreement(gen, tf, families=["a", "a", "b", "b", "b"])
    assert r["n"] == 4 and r["agreement"] == 0.75
    assert r["by_family"] == {"a": {"agreement": 0.5, "n": 2}, "b": {"agreement": 1.0, "n": 2}}
    assert r["kappa"] == pytest.approx((0.75 - 0.25) / 0.75)


def test_decide_verdicts():
    rng = np.random.default_rng(3)
    labels, fams = planted(rng, {f"F{i}": VALUE_WINS for i in range(8)})
    d = tr.decide(labels, fams, THRESHOLDS, teacher_forced=labels, n_boot=1000, n_perm=1000)
    assert d["label"] == "value" and d["teacher_forced"]["ok"]

    labels, fams = planted(rng, {f"F{i}": (VALUE_WINS if i % 2 else INSTR_WINS) for i in range(8)})
    assert tr.decide(labels, fams, THRESHOLDS, n_boot=1000, n_perm=1000)["label"] == "mixed"

    labels, fams = planted(rng, {f"F{i}": UNIFORM for i in range(8)})
    assert tr.decide(labels, fams, THRESHOLDS, n_boot=1000, n_perm=1000)["label"] == "none"

    labels = ["unmatched"] * 30 + ["value"] * 70
    fams = [f"F{i % 8}" for i in range(100)]
    assert tr.decide(labels, fams, THRESHOLDS)["label"] == "unmatched"


def test_repo_thresholds_are_unset_and_refused():
    with pytest.raises(ValueError, match="no value for"):
        tr.load_thresholds(ROOT)


@pytest.mark.parametrize("counts,label", [
    ((225, 225, 207), "value"),
    ((195, 186, 195), "instruction"),
    ((165, 165, 165), "binding"),
    ((120, 120, 120), "none"),
    ((225, 186, 120), "unmatched"),
])
def test_reference_count_triples(counts, label):
    assert tr.classify_counts(counts) == label
    assert tr.label_triad(counts, tr.WORKED_EXAMPLE_PRED) == label
