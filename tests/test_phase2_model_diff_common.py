"""Phase 2 S3 metrics and common infra (CPU)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rc.exp.phase2.checkpoints import assert_pins_match_backend
from rc.exp.phase2.common import holm_adjust, write_dataset_manifest
from rc.exp.phase2.counterfactuals import factorial_grid, split_discovery_eval
from rc.exp.phase2.model_diff import (
    compare_checkpoints,
    crosscoder_feasibility,
    dry_run_s3,
    linear_cka,
    transfer_site_layers,
)
from rc.exp.phase2.storage_estimate import budget_check, default_pilot_report


def test_pins_match_p1_backend():
    pins = assert_pins_match_backend()
    assert pins["SFT"].startswith("6ff85758")
    assert pins["RLVR"].startswith("ebeabbca")


def test_transfer_site_layers_reuses_developmental_helpers():
    out = transfer_site_layers(16, source_n_layers=32, target_n_layers=32)
    assert out["target_layer"] == 16
    assert 16 in out["local_sweep"]
    # Relative-depth map into a shallower toy stack.
    mapped = transfer_site_layers(24, source_n_layers=32, target_n_layers=8)
    assert 0 <= mapped["target_layer"] < 8


def test_cka_identity_and_permutation_control():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(40, 12))
    assert linear_cka(a, a) > 0.99
    out = compare_checkpoints(a, a + rng.normal(scale=0.01, size=a.shape))
    assert out["cka"] > 0.9
    assert out["permutation_control"]["cka_minus_null"] > 0


def test_crosscoder_deferred_by_default():
    rec = crosscoder_feasibility(50, 16, 4096)
    assert rec["optional"] is True
    assert rec["recommend_compute"] is False or rec["recommend_compute"] == "conditional"


def test_holm_and_manifest(tmp_path: Path):
    adj = holm_adjust([0.01, 0.04, 0.03])
    assert adj[0] <= adj[1] or adj[0] <= 0.03
    man = write_dataset_manifest(
        tmp_path,
        name="val_c_toy",
        item_ids=["a", "b", "c"],
        family_ids=["f1", "f1", "f2"],
        split={"discovery": ["f1"], "evaluation": ["f2"]},
    )
    assert man["immutable"] is True
    with pytest.raises(FileExistsError):
        write_dataset_manifest(
            tmp_path,
            name="val_c_toy",
            item_ids=["a"],
            family_ids=["f1"],
            split={"discovery": ["f1"], "evaluation": []},
        )


def test_counterfactual_split_disjoint_families():
    items = factorial_grid(
        originals=[1, 2],
        assigneds=[3, 4],
        guards=[True, False],
        consumers=["+3"],
    )
    split = split_discovery_eval(items, eval_fraction=0.4, seed=1)
    disc_f = {it.family_id for it in split["discovery"]}
    eval_f = {it.family_id for it in split["evaluation"]}
    assert disc_f.isdisjoint(eval_f)
    assert all("+3" in it.program or "print" in it.program for it in items)
    # consumer requires new computation text
    assert any("+3" in it.program for it in items)


def test_budget_estimators_within_ceilings():
    report = default_pilot_report()
    assert report["s1"]["within_budget"] is True
    assert budget_check("S2", report["s2"]["rupees_gst_inclusive"])["within_budget"] is True
    dry = dry_run_s3(n_items=10)
    assert dry["result_status"] == "NO_EXPERIMENTAL_RESULTS"
    assert len(dry["hypotheses"]) == 5
