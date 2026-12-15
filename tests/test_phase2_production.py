"""Phase 2 production paths: sampling, S1/S2 tiny e2e, billing, S4 smoke."""

from __future__ import annotations

from pathlib import Path

from rc.exp.phase2.billing import A100_RUPEES_PER_HOUR_DOUBLE_GST_MISTAKE, billing_audit
from rc.exp.phase2.s1_endpoints import primary_endpoint_spec
from rc.exp.phase2.s1_runner import S1Config, run_dry_production_plan, run_mock_tiny_e2e
from rc.exp.phase2.s2_runner import build_eval_units, run_tiny_e2e
from rc.exp.phase2.s2_runner import dry_run as s2_dry
from rc.exp.phase2.s4_organism import curriculum_schedule, estimate_params, run_cpu_smoke
from rc.exp.phase2.sampling import pilot_vs_production_designs, stratified_by_group_and_family
from rc.exp.phase2.trajectories import load_historical_dead_labels


def test_billing_rejects_double_gst():
    audit = billing_audit()
    assert audit["a100_rupees_per_hour_gst_inclusive"] == 84.24
    assert A100_RUPEES_PER_HOUR_DOUBLE_GST_MISTAKE == 99.4
    assert audit["discrepancy"]["decision"] == "USE_84_24_GST_INCLUSIVE"


def test_primary_endpoint_forbids_answer_sites():
    spec = primary_endpoint_spec()
    assert "answer" in str(spec["sites"]["forbidden_for_state_claims"])
    assert spec["pair_design"]["require_live_dead"] is True


def test_stratified_sample_not_first_n():
    rows = load_historical_dead_labels("research/p1/outputs/persistence/dead_labels.csv")
    designs = pilot_vs_production_designs()
    plan = stratified_by_group_and_family(
        rows, per_group=designs["pilot"]["per_group"], seed=20261215, name="pilot"
    )
    # First historical true-recurrence item should not dominate solely by file order
    assert plan.digest
    assert plan.n_dead == sum(plan.group_counts.values())
    assert plan.group_counts.get("true_recurrence", 0) <= 12


def test_s1_dry_and_mock(tmp_path: Path):
    dry = run_dry_production_plan(S1Config(out_dir=tmp_path / "dry", design="pilot"))
    assert dry["validation"]["no_first_n"] is True
    assert dry["validation"]["historical_true_recurrence_expected_31"] is True
    assert dry["validation"]["historical_newly_introduced_expected_6"] is True
    mock = run_mock_tiny_e2e(S1Config(out_dir=tmp_path / "mock", mode="mock_tiny"))
    assert mock["n_cached"] >= 1
    assert mock["result_status"] == "NO_EXPERIMENTAL_RESULTS"
    assert (tmp_path / "mock" / "SHA256SUMS").is_file()


def test_s2_units_distinct_and_tiny(tmp_path: Path):
    units = build_eval_units(n_pairs=10, seed=1)
    assert units
    assert any(u.outcomes_distinct for u in units)
    dry = s2_dry(tmp_path / "s2dry", n_pairs=12)
    assert dry["n_units"] >= 1
    tiny = run_tiny_e2e(tmp_path / "s2tiny")
    assert tiny["instrumentation"]["sham"]["ok"] is True
    assert tiny["instrumentation"]["patch"]["ok"] is True
    assert tiny["e2_engine_import_ok"] is True
    assert tiny["e2_engine_sweep_wired"] is True
    assert tiny["score_real_logits"]["endpoint"] == "primary"


def test_s4_curriculum_and_smoke(tmp_path: Path):
    assert curriculum_schedule("B", 10, 100)["execution"] == 1.0
    assert estimate_params.__doc__
    # Keep steps tiny for disk/time
    out = run_cpu_smoke(tmp_path / "s4", steps=4, seed=0)
    assert set(out["results_by_arm"]) == {"A", "B", "C", "D"}
    assert out["result_status"] == "SMOKE_ONLY_NOT_SCIENTIFIC"
