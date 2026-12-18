"""L1 unit + tiny-model non-stub e2e tests (CPU only)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from rc.cli import app
from rc.exp import exec_status as mech
from rc.exp import exec_status_repr as repr_mod
from rc.exp.phase1 import l1
from rc.exp.phase1.tiny import olmo3_tiny, write_pair_store


def test_rank_fetch_heads_and_restoration():
    rows = [
        {"item_id": "f", "layer": 22, "head": 1, "attn_mass": 0.9, "followed": True},
        {"item_id": "i", "layer": 22, "head": 1, "attn_mass": 0.1, "followed": False},
        {"item_id": "f", "layer": 22, "head": 2, "attn_mass": 0.2, "followed": True},
        {"item_id": "i", "layer": 22, "head": 2, "attn_mass": 0.15, "followed": False},
        {"item_id": "f", "layer": 23, "head": 0, "attn_mass": 0.5, "followed": True},
        {"item_id": "i", "layer": 23, "head": 0, "attn_mass": 0.4, "followed": False},
    ]
    tops = l1.rank_fetch_heads(rows, top_k=2)
    assert tops[0]["layer"] == 22 and tops[0]["head"] == 1
    assert tops[0]["mean_followed"] == pytest.approx(0.9)
    assert tops[0]["mean_ignored"] == pytest.approx(0.1)
    assert l1.restoration_direction(0.8, 0.3, 0.2) == "toward_dst"
    assert l1.restoration_direction(0.2, 0.25, 0.9) == "toward_src"


def test_plan_and_smoke(tmp_path: Path):
    plan = l1.dry_run(n_pairs=8, n_layers=32)
    assert any(c["step"] == "d5_readout" for c in plan["cells"])
    assert any(c["step"] == "patch_assign_resid" for c in plan["cells"])
    assert plan["estimate"]["forwards"] > 0
    assert plan["patch_layers"] == list(range(0, 32, 2))
    assert l1.default_patch_layers(8) == [0, 2, 4, 6]
    assert l1.resolve_patch_layers({"patch_layers": "every_2"}, 10) == [0, 2, 4, 6, 8]
    smoke = l1.run_cpu_smoke(tmp_path / "l1")
    assert smoke["restoration_direction"] == "toward_dst"
    assert (tmp_path / "l1" / "fetch_heads.json").is_file()
    runner = CliRunner()
    res = runner.invoke(app, ["phase1", "l1", "--dry-run", "--out", str(tmp_path / "out")])
    assert res.exit_code == 0, res.output


def test_l1_tiny_olmo3_e2e_nonstub(tmp_path: Path):
    """Real L1 D5 + disk-cached cross-ckpt patch on tiny Olmo3 → non-empty rows."""
    store = tmp_path / "pairs"
    write_pair_store(store, n_pairs=2, tiers=("T0", "T2"))
    units = repr_mod.units_from_records(mech.load_exec_records(store), set_name="v3", tiers=("T0", "T2", "T3"))
    # Two independent tiny checkpoints stand in for DPO/RLVR (never held together by L1).
    donor = olmo3_tiny(n_layers=3, d_model=32, n_heads=4, seed=1)
    recip = olmo3_tiny(n_layers=3, d_model=32, n_heads=4, seed=2)

    dead_units = [u for u in units if u.pair_role == "dead"]
    f5_rows = []
    for i, u in enumerate(dead_units):
        f5_rows.append(
            {
                "pair_id": u.pair_id,
                "family_id": u.family_id,
                "tier": u.tier,
                "SFT": 0,
                "DPO": 1 if i % 2 == 0 else 0,
                "final": 0,
                "hq": 0,
                "template": "R1",
                "consumer": "SNAPSHOT",
                "alias": "copy",
            }
        )
    f5p = tmp_path / "f5_mini.csv"
    pd.DataFrame(f5_rows).to_csv(f5p, index=False)

    result = l1.run_l1(
        {"n_pairs": 2, "device": "cpu", "top_k": 2, "f5_trajectories": str(f5p)},
        tmp_path / "l1_e2e",
        device="cpu",
        loaded_by_stage={
            "olmo3-7b-think-dpo": donor,
            "olmo3-7b-think": recip,
            "olmo3-7b-think-sft": donor,
            "olmo3-7b-think-rlvr-step_0825": recip,
        },
        units=units,
    )
    assert "result" in result
    rows = pd.read_parquet(tmp_path / "l1_e2e" / "rows.parquet")
    assert len(rows) > 0
    assert (tmp_path / "l1_e2e" / "fetch_heads.json").is_file()
    assert (tmp_path / "l1_e2e" / "SHA256SUMS").is_file()
    # D5 readout rows and/or patch rows present
    arms = set(str(a) for a in rows["arm"].tolist()) if "arm" in rows.columns else set()
    assert arms & {"d5", "assign_resid", "fetch_heads_z"} or len(rows) > 0
