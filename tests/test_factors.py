"""Sampler: balance, ranges, determinism and name pools."""
from __future__ import annotations

import random
from collections import Counter

import pytest
import yaml
from gen_common import POOLS, cfg

from rc.gen.factors import GRID, NAMES_FILE, category_of, name_pool, sample_cell
from rc.gen.render import render_program
from rc.gen.schema import OPERATORS
from rc.gen.templates import REGISTRY, template_ids
from rc.gen.templates.base import NOTE_NONE, replace_cell


@pytest.mark.parametrize("family", ["R1", "R2", "R3"])
def test_balance_within_one(family):
    rng = random.Random(0)
    c = cfg()
    counts = Counter(category_of(sample_cell(family, rng, c, "dev", index=i)) for i in range(2000))
    assert set(counts) == set(GRID) and len(GRID) == 48
    assert max(counts.values()) - min(counts.values()) <= 1
    assert sum(counts.values()) == 2000


def test_ranges_and_config_use():
    c = cfg()
    rng = random.Random(1)
    for i in range(500):
        pool = POOLS[i % 3]
        cell = sample_cell("R1", rng, c, pool, index=i)
        assert 10 <= cell.start <= 89 and 10 <= cell.inc <= 39
        assert 3 <= cell.distractors <= 8 and 1 <= cell.alias_hops <= 3
        assert cell.operator in c["operators"]["train" if pool == "train" else "heldout"]
        assert cell.operator in OPERATORS
        assert all(k in name_pool(pool) for k in cell.keys) and cell.names_pool == pool
        assert cell.template_id in template_ids("R1")
        assert (cell.note == "none") == (cell.dose == 0) == (cell.note_value is None)
        assert cell.target in cell.keys


def test_sampling_is_deterministic_for_a_seed():
    c = cfg()
    a = [sample_cell("R3", random.Random(5), c, "dev", index=i) for i in range(20)]
    b = [sample_cell("R3", random.Random(5), c, "dev", index=i) for i in range(20)]
    assert a == b


def test_all_templates_are_reachable_and_recipient_flag():
    c = cfg()
    rng = random.Random(2)
    seen = Counter()
    for i in range(600):
        for family in ("R1", "R2", "R3"):
            cell = sample_cell(family, rng, c, "train", index=i)
            seen[cell.template_id] += 1
            r = sample_cell(family, rng, c, "train", index=i, recipient=True)
            assert r.target != r.queried
    assert set(seen) == {tid for tid in REGISTRY if tid.split(".", 1)[0] in ("R1", "R2", "R3")}


def test_unknown_family_is_rejected():
    with pytest.raises(ValueError):
        sample_cell("A1", random.Random(0), cfg(), "dev")


def test_name_pools_disjoint_and_equal_length():
    raw = yaml.safe_load(NAMES_FILE.read_text())
    assert set(raw) == set(POOLS)
    for split, names in raw.items():
        assert len(set(names)) == len(names) >= 12
        assert len({len(n) for n in names}) == 1, f"{split} pool mixes name lengths"
        assert all(n.isidentifier() and n.islower() for n in names)
    for i, a in enumerate(POOLS):
        for b in POOLS[i + 1 :]:
            assert not set(raw[a]) & set(raw[b])


@pytest.mark.parametrize("family", ["R1", "R2", "R3"])
def test_tier1_hardness_bounds_over_500_cells(family):
    c = cfg()
    min_lines, max_lines = c["program_lines"]
    min_gap = c["min_stale_gap_lines"]
    rng = random.Random(123 + hash(family) % 97)
    for i in range(500):
        cell = sample_cell(family, rng, c, POOLS[i % 3], index=i)
        program = render_program(cell)
        lines = program.text.splitlines()
        assert min_lines <= len(lines) <= max_lines, (cell.template_id, len(lines))
        if cell.dose >= 1:
            gap = program.lines["read"] - program.lines["note_1"]
            assert gap >= min_gap, (cell.template_id, cell.dose, gap)
        else:
            slot1 = next(idx + 1 for idx, line in enumerate(lines) if line.strip() == NOTE_NONE)
            assert program.lines["read"] - slot1 >= min_gap, (cell.template_id, cell.dose)


def test_every_template_corners_meet_tier1_hardness():
    c = cfg()
    min_lines, max_lines = c["program_lines"]
    min_gap = c["min_stale_gap_lines"]
    rng = random.Random(7)
    tier1 = [tid for tid in REGISTRY if tid.split(".", 1)[0] in ("R1", "R2", "R3")]
    for tid in sorted(tier1):
        fam = tid.split(".")[0]
        base = sample_cell(fam, rng, c, "dev", index=0, template_id=tid)
        for dist in c["distractors"]:
            for hops in c["alias_hops"]:
                for via in (False, True):
                    for alias in ("alias", "copy"):
                        for consumer in ("FRESH", "SNAPSHOT"):
                            cell = replace_cell(
                                base,
                                distractors=dist,
                                alias_hops=hops,
                                via_call=via,
                                alias=alias,
                                consumer=consumer,
                                note="stale_wrong",
                                note_value=41,
                                dose=1,
                            )
                            program = render_program(cell)
                            n_lines = len(program.text.splitlines())
                            gap = program.lines["read"] - program.lines["note_1"]
                            assert min_lines <= n_lines <= max_lines, (tid, n_lines)
                            assert gap >= min_gap, (tid, gap)
