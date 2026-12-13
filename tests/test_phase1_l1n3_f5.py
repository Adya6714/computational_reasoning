"""CPU validation of F5 historical cohort against real trajectories + exec_status_v3."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

import pytest

from rc.exp.phase1 import l1_n3_f5 as f5
from rc.exp.phase1.l1_pipeline import L1PipelineError

DEFAULT_F5 = Path.home() / "Projects/rc_notes/results/analysis_phase0_2026-12-13/t_f5_item_trajectories.csv"
DEFAULT_STORE = Path("/Users/adya/Projects/cr-exec-status-v3/store/exec_status_v3")


def _f5_path() -> Path:
    return Path(os.environ.get("F5_TRAJECTORIES", DEFAULT_F5))


def _store_path() -> Path:
    return Path(os.environ.get("EXEC_STATUS_V3", DEFAULT_STORE))


pytestmark = pytest.mark.skipif(
    not _f5_path().is_file() or not (_store_path() / "items.jsonl.zst").is_file(),
    reason="F5 CSV or exec_status_v3 store not available locally",
)


class _Unit:
    """Minimal DEAD unit shim (avoids exec_status ↔ e2 circular import in isolation)."""

    def __init__(self, row: dict):
        item = row["item"]
        self.item_id = str(item["item_id"])
        self.family_id = str(item.get("family_id") or "")
        self.pair_id = str(row["pair_id"])
        self.pair_role = str(row["pair_role"])
        self.tier = str((row.get("v3") or {}).get("tier") or "")


def _load_store_units() -> list[_Unit]:
    import zstandard as zstd

    raw = zstd.ZstdDecompressor().decompress((_store_path() / "items.jsonl.zst").read_bytes()).decode()
    units: list[_Unit] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        units.append(_Unit(json.loads(line)))
    return units


def test_f5_transition_counts_exact():
    rows = f5.load_f5_trajectories(_f5_path())
    assert len(rows) == 320
    codes = Counter(r["follow_code"] for r in rows)
    assert dict(codes) == f5.EXPECTED_T0T3_TRANSITION_COUNTS
    assert codes["101"] == 53
    assert codes["000"] == 70
    assert sum(1 for r in rows if r["f5_grp"] == "DPO-fixed") == 58
    assert sum(1 for r in rows if r["f5_grp"] == "never-follow (SFT,DPO)") == 78
    assert sum(1 for r in rows if r["follow_code"] == "001") == 8


def test_f5_cohort_mapping_and_matching():
    units = _load_store_units()
    selected, audit = f5.build_historical_cohort(
        _f5_path(), units, seed=0, include_sensitivity=True
    )
    assert audit["n_primary_rebroken"] == 53
    assert audit["n_matched_controls"] == 53
    assert audit["n_sensitivity_controls"] == 17
    assert audit["n_selected"] == 123
    assert audit["selected_by_tag"]["rebroken"] == 53
    assert audit["selected_by_tag"]["stable_control"] == 53
    assert audit["selected_by_tag"]["stable_control_sensitivity"] == 17
    assert audit["matching"]["n_unmatched_rebroken"] == 0
    assert audit["cohort_fingerprint"] == "554e9f4e433d2753132d9900e9f18bff71a0465ef4ca49905718f74724bc6b6f"
    assert "n_exact_matches" in audit["matching"]
    assert "common_support_exact_n" in audit["matching"]
    _, audit2 = f5.build_historical_cohort(_f5_path(), units, seed=0, include_sensitivity=True)
    assert audit["cohort_fingerprint"] == audit2["cohort_fingerprint"]
    ids = [s["item_id"] for s in selected]
    assert len(ids) == len(set(ids))
    assert all(s["unit"].pair_role == "dead" for s in selected)


def test_f5_bad_counts_fail_closed(tmp_path: Path):
    import pandas as pd

    src = pd.read_csv(_f5_path())
    src = src[src.tier.isin(["T0", "T1", "T2", "T3"])].head(10)
    bad = tmp_path / "bad.csv"
    src.to_csv(bad, index=False)
    with pytest.raises(L1PipelineError, match="T0–T3 rows"):
        f5.load_f5_trajectories(bad)


def test_expected_intervention_row_counts_dry_run():
    from rc.exp.phase1 import l1_n3

    plan = l1_n3.dry_run(include_sensitivity=True)
    n = plan["proposed_cohort"]["n_with_sensitivity"]
    assert n == 123
    # rows: 123 × 16 × 2 resid + 123 × 2 heads = 4182
    assert 123 * 16 * 2 + 123 * 2 == 4182
    # forwards: discovery + donor_clean + cache(resid+z) + 4 arms × (clean+sham) + interventions
    assert plan["estimate"]["forwards"] == 168 + n + n * 2 + n * (4 * 2 + 16 + 1 + 16 + 1)


def test_matching_subset_keeps_paired_rebroken_only():
    full = list(f5.F5_MATCH_COVARIATES)
    labelled = [
        {"item_id": "r1", "tag": "rebroken", "matched_control_item_id": "c1"},
        {"item_id": "r2", "tag": "rebroken", "matched_control_item_id": "c2"},
        {"item_id": "c1", "tag": "stable_control", "match_level": full},
        {"item_id": "c2", "tag": "stable_control", "match_level": ["unrestricted"]},
        {"item_id": "s1", "tag": "stable_control_sensitivity"},
    ]
    exact = f5.item_ids_for_matching_subset(labelled, "exact_covariates")
    assert exact == {"r1", "c1"}
    excl = f5.item_ids_for_matching_subset(labelled, "excluding_unrestricted")
    assert "r2" not in excl and "c2" not in excl
    assert "r1" in excl
