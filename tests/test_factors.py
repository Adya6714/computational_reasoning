"""Sampler: balance, ranges, determinism and name pools."""
from __future__ import annotations

import random
from collections import Counter

import pytest
import yaml
from gen_common import POOLS, cfg

from rc.gen.factors import GRID, NAMES_FILE, category_of, name_pool, sample_cell
from rc.gen.schema import OPERATORS
from rc.gen.templates import REGISTRY, template_ids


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
    assert set(seen) == set(REGISTRY)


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
