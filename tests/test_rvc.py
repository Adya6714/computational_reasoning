"""RvC bridge: value_form balance for E2 triads, and written-vs-computed analysis (prereg/rvc_bridge.md)."""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest
from gen_common import cfg

from rc.analysis import rvc
from rc.gen.items import generate_items
from rc.gen.oracle import Oracle
from rc.gen.splits import sample_families
from rc.gen.triads import (
    VALUE_FORMS,
    TriadBuilder,
    balanced_value_forms,
    value_form_counts,
    value_forms_balanced,
)

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "prereg" / "rvc_bridge.md"


# ---- value_form balance -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 7, 10])
def test_balanced_value_forms_counts_differ_by_at_most_one(n):
    forms = balanced_value_forms(n, random.Random(n + 3))
    assert len(forms) == n
    assert value_forms_balanced(forms)
    counts = value_form_counts(forms)
    if n >= 2:
        assert abs(counts["written"] - counts["computed"]) <= 1
        assert min(counts.values()) >= 1
    assert set(forms) <= set(VALUE_FORMS)


def test_balanced_value_forms_is_deterministic():
    assert balanced_value_forms(6, random.Random(11)) == balanced_value_forms(6, random.Random(11))


def test_value_forms_balanced_rejects_unknown_and_skew():
    assert not value_forms_balanced(["written", "written", "computed", "other"])
    assert not value_forms_balanced(["written", "written", "written", "computed"])
    assert value_forms_balanced(["written"])


def test_generate_items_balances_value_form_within_each_family(tmp_path, qwen_tok):
    """E2-style pool: every family has written and computed counts differing by at most one."""
    out = tmp_path / "dev"
    result = generate_items(
        cfg(), "dev", tok=qwen_tok, out_dir=out, n_families=4, per_family=4, seed=17, commit="rvc-test",
        traces=False,
    )
    by_fam: dict[str, list[str]] = defaultdict(list)
    for built in result.triads:
        by_fam[built.triad.family_id].append(built.triad.recipient.cell.value_form)
    assert by_fam
    for fam, forms in by_fam.items():
        assert value_forms_balanced(forms), (fam, Counter(forms))


def test_builder_honours_forced_value_form(oracle, qwen_tok):
    config = cfg()
    rng = random.Random(21)
    builder = TriadBuilder(oracle, qwen_tok, config, "rvc")
    spec = sample_families("dev", 1, rng, config, "R1")[0]
    for vf in VALUE_FORMS:
        built = builder.build(spec, "dev", rng, value_form=vf)
        assert built is not None
        assert built.triad.recipient.cell.value_form == vf
        assert {d.cell.value_form for d in built.triad.donors.values()} == {vf}


# ---- rvc analysis -------------------------------------------------------------------------------------------------


def _plant_triads(rng, n_families=8, per_family=40, written_value=0.7, computed_value=0.15):
    """Plant labels so written favours value and computed favours instruction when the probs differ."""
    labels, fams, forms = [], [], []
    patterns = ["value", "instruction", "binding", "none"]
    for i in range(n_families):
        fam = f"F{i}"
        for vf, p_value in ((rvc.WRITTEN, written_value), (rvc.COMPUTED, computed_value)):
            p_instr = 0.85 - p_value
            rest = (1.0 - p_value - p_instr) / 2
            probs = [p_value, p_instr, rest, rest]
            draw = rng.choice(patterns, size=per_family, p=probs)
            labels.extend(draw.tolist())
            fams.extend([fam] * per_family)
            forms.extend([vf] * per_family)
    return labels, fams, forms


def test_label_distribution_by_value_form():
    labels = ["value", "value", "instruction", "none", "value", "instruction"]
    fams = ["a", "a", "a", "b", "b", "b"]
    forms = ["written", "written", "written", "computed", "computed", "computed"]
    d = rvc.label_distribution_by_value_form(labels, fams, forms)
    assert d["by_value_form"]["written"]["pooled"]["value"] == pytest.approx(2 / 3)
    assert d["by_value_form"]["computed"]["pooled"]["instruction"] == pytest.approx(1 / 3)
    assert d["overall"]["pooled"]["value"] == pytest.approx(0.5)


def test_written_minus_computed_contrast_detects_interaction():
    rng = np.random.default_rng(0)
    labels, fams, forms = _plant_triads(rng, written_value=0.75, computed_value=0.1)
    report = rvc.triad_written_minus_computed(labels, fams, forms, n_boot=2000, seed=0)
    diff = report["written_minus_computed"]
    assert diff["interval_ok"] and diff["lo"] > 0.3
    assert report["by_value_form"]["written"]["contrast"] > 0.4
    assert report["by_value_form"]["computed"]["contrast"] < -0.4


def test_decide_rvc_hypotheses():
    rng = np.random.default_rng(1)
    labels, fams, forms = _plant_triads(rng, written_value=0.75, computed_value=0.1)
    d = rvc.decide_rvc(labels, fams, forms, n_boot=2000, seed=1)
    assert d["passes"][rvc.H_RVC1] and d["passes"][rvc.H_RVC2]
    assert d["label"] == "interaction"
    assert not d["passes"][rvc.H_RVC0]

    labels, fams, forms = _plant_triads(rng, written_value=0.45, computed_value=0.45)
    d0 = rvc.decide_rvc(labels, fams, forms, n_boot=2000, seed=2)
    assert d0["passes"][rvc.H_RVC0]
    assert d0["label"] == rvc.H_RVC0


def test_e0_and_e1_splits():
    rng = np.random.default_rng(3)
    n_fam, per = 8, 30
    persist, justified, correct, fams, forms = [], [], [], [], []
    for i in range(n_fam):
        for vf, p_persist, p_just, p_acc in (
            ("written", 0.55, 0.25, 0.8),
            ("computed", 0.25, 0.45, 0.4),
        ):
            persist.extend(rng.random(per) < p_persist)
            justified.extend(rng.random(per) < p_just)
            correct.extend(rng.random(per) < p_acc)
            fams.extend([f"F{i}"] * per)
            forms.extend([vf] * per)
    e0 = rvc.e0_outcomes_by_value_form(
        [float(x) for x in persist], [float(x) for x in justified], fams, forms, n_boot=1500, seed=3,
    )
    assert e0["persist"]["written_minus_computed"]["lo"] > 0.1
    assert e0["justified"]["written_minus_computed"]["hi"] < -0.05
    e1 = rvc.e1_probe_accuracy_by_value_form([float(x) for x in correct], fams, forms, n_boot=1500, seed=3)
    assert e1["written_minus_computed"]["lo"] > 0.2
    assert e1["by_value_form"]["written"]["rate"] > e1["by_value_form"]["computed"]["rate"]


def test_decide_rvc_arms_separate_pools():
    """Lane B: written and computed triad pools are separate E2 arms."""
    rng = __import__("numpy").random.default_rng(0)
    labels_w, fams_w, forms_w = _plant_triads(rng, written_value=0.8, computed_value=0.8)
    labels_c, fams_c, forms_c = _plant_triads(rng, written_value=0.1, computed_value=0.1)
    w_lab = [lab for lab, f in zip(labels_w, forms_w) if f == "written"]
    w_fam = [fam for fam, f in zip(fams_w, forms_w) if f == "written"]
    c_lab = [lab for lab, f in zip(labels_c, forms_c) if f == "computed"]
    c_fam = [fam for fam, f in zip(fams_c, forms_c) if f == "computed"]
    report = rvc.decide_rvc_arms(w_lab, w_fam, c_lab, c_fam, n_boot=1500, seed=0)
    assert report["arms"]["written"]["n"] == len(w_lab)
    assert report["arms"]["computed"]["n"] == len(c_lab)
    assert "passes" in report


def test_dry_run_cost_is_cpu_only():
    est = rvc.dry_run_cost(n_triads=100, n_families=20, n_boot=500)
    assert est["gpu_hours"] == 0.0 and est["rupees"] == 0.0
    assert est["estimated_boot_ops"] == 3 * 500 * 20
    assert "no weights" in est["note"].lower() or "execution" in est["note"].lower()


def test_prereg_rvc_bridge_exists_and_is_proposed():
    text = PREREG.read_text(encoding="utf-8")
    assert "status: proposed" in text.lower() or "Status: proposed" in text
    for key in ("H-RVC0", "H-RVC1", "H-RVC2", "written", "computed", "value transfer", "instruction"):
        assert key in text
    assert "PI prediction" in text or "PI's prediction" in text
    assert "not proof" in text.lower() or "not a proof" in text.lower()
    assert "retrieval" in text.lower()


@pytest.fixture(scope="module")
def oracle():
    with Oracle() as o:
        yield o
