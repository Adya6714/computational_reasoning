"""L1 unit tests (CPU only)."""
from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from rc.cli import app
from rc.exp.phase1 import l1


def test_rank_fetch_heads_and_restoration():
    rows = [
        {"layer": 22, "head": 1, "attn_followed": 0.9, "attn_ignored": 0.1},
        {"layer": 22, "head": 2, "attn_followed": 0.2, "attn_ignored": 0.1},
        {"layer": 23, "head": 0, "attn_followed": 0.5, "attn_ignored": 0.4},
    ]
    tops = l1.rank_fetch_heads(rows, top_k=2)
    assert tops[0]["layer"] == 22 and tops[0]["head"] == 1
    assert l1.restoration_direction(0.8, 0.3, 0.2) == "toward_dst"
    # patched=0.9 is closer to clean_src=0.2? |0.9-0.2|=0.7 vs |0.9-0.3|=0.6 → toward_dst
    # Use a clear toward_src case: patched near src, far from dst.
    assert l1.restoration_direction(0.2, 0.25, 0.9) == "toward_src"


def test_plan_and_smoke(tmp_path: Path):
    plan = l1.dry_run(n_pairs=8)
    assert any(c["step"] == "d5_readout" for c in plan["cells"])
    assert any(c["step"] == "patch_assign_resid" for c in plan["cells"])
    smoke = l1.run_cpu_smoke(tmp_path / "l1")
    assert smoke["restoration_direction"] == "toward_dst"
    assert (tmp_path / "l1" / "fetch_heads.json").is_file()
    runner = CliRunner()
    res = runner.invoke(app, ["phase1", "l1", "--dry-run", "--out", str(tmp_path / "out")])
    assert res.exit_code == 0, res.output
