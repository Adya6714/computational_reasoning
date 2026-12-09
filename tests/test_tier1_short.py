"""Short-program Tier 1 config: line buckets, distractors, scaled stale gap, oracle answers."""
from __future__ import annotations

import random
from pathlib import Path

import pytest

from rc.gen.factors import line_buckets, load_config, sample_cell, scaled_min_stale_gap
from rc.gen.oracle import Oracle
from rc.gen.render import render_program, run_program
from rc.gen.schema import family_id_of

ROOT = Path(__file__).resolve().parents[1]
SHORT = ROOT / "configs" / "gen" / "tier1_short.yaml"


@pytest.fixture(scope="module")
def scfg():
    return load_config(SHORT)


def test_tier1_short_config_grid(scfg):
    assert line_buckets(scfg) == [(10, 15), (16, 22), (23, 30)]
    assert scfg["distractors"] == [0, 1, 2, 3]
    assert scfg["alias_hops"] == [1, 2]
    assert scaled_min_stale_gap(10, scfg) == 4
    assert scaled_min_stale_gap(16, scfg) == 5
    assert scaled_min_stale_gap(23, scfg) == 7


@pytest.mark.parametrize("bucket", [(10, 15), (16, 22), (23, 30)])
def test_short_bucket_bounds_gap_and_oracle(scfg, bucket):
    lo, hi = bucket
    gap = scaled_min_stale_gap(lo, scfg)
    rng = random.Random(lo * 17 + hi)
    n_ok = 0
    for i in range(80):
        try:
            cell = sample_cell("R1", rng, scfg, "dev", index=i, template_id="R1.alias_chain_fn")
        except RuntimeError:
            continue
        if cell.params.get("line_lo") != lo:
            # Force the bucket under test.
            from rc.gen.factors import short_params_for
            from rc.gen.templates.base import replace_cell

            cell = replace_cell(cell, params=short_params_for(lo, hi, scfg), note="stale_wrong",
                                note_value=41, dose=1, distractors=min(cell.distractors, 2))
            try:
                program = render_program(cell)
            except RuntimeError:
                continue
        else:
            program = render_program(cell)
        lines = program.text.splitlines()
        assert lo <= len(lines) <= hi, (len(lines), cell.params, cell.distractors)
        if cell.dose >= 1 and "note_1" in program.lines:
            assert program.lines["read"] - program.lines["note_1"] >= gap
        out = run_program(program.text)
        with Oracle() as oracle:
            assert out == oracle.run_text(program.text).answer
        assert family_id_of(cell)
        n_ok += 1
        if n_ok >= 8:
            break
    assert n_ok >= 5, f"bucket {bucket}: only {n_ok} successful draws"


def test_short_sample_cell_sets_params(scfg):
    cell = sample_cell("R1", random.Random(0), scfg, "dev", index=0, template_id="R1.alias_chain_fn")
    assert cell.params.get("compact") == 1
    assert "line_lo" in cell.params and "line_hi" in cell.params
    assert cell.distractors in scfg["distractors"]
    assert cell.alias_hops in scfg["alias_hops"]


def test_default_tier1_unaffected():
    """Cells without short params still render under the hard-by-default length band."""
    cfg = load_config()
    cell = sample_cell("R1", random.Random(1), cfg, "dev", index=3, template_id="R1.alias_chain_fn")
    assert not cell.params.get("compact")
    program = render_program(cell)
    n = len(program.text.splitlines())
    lo, hi = cfg["program_lines"]
    assert lo <= n <= hi
