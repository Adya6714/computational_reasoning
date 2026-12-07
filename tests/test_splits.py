"""Splits (runbook S2.6): hash assignment, disjoint names and values, leakage audit, sealed writing."""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter

import pytest
from gen_common import cfg

from rc.analysis.sealed import SEALED_DIR, SealedAccessError, open_test, read_ledger
from rc.common.hashing import sha256_file
from rc.gen.factors import sample_cell
from rc.gen.names import group, n_slots, name_pool, pools, slot_of
from rc.gen.schema import FamilySpec, family_id_of
from rc.gen.splits import (
    BOUNDS,
    SPLITS,
    bucket,
    check_leakage,
    read_zstd_jsonl,
    sample_families,
    split_of_bucket,
    split_of_family,
    split_of_values,
    value_bucket,
    value_ok_for,
    write_atomic,
    write_split_file,
    zstd_jsonl,
)
from rc.gen.templates import REGISTRY, get_template
from rc.gen.templates.base import replace_cell


def test_buckets_cover_zero_to_ninety_nine_exactly_once():
    assert BOUNDS == {"train": (0, 43), "dev": (43, 71), "test": (71, 100)}
    for b in range(100):
        owners = [s for s, (lo, hi) in BOUNDS.items() if lo <= b < hi]
        assert owners == [split_of_bucket(b)]
    assert [split_of_bucket(b) for b in (0, 42, 43, 70, 71, 99)] == ["train", "train", "dev", "dev", "test", "test"]


def test_family_split_is_sha256_of_the_family_id_mod_100():
    fid = "0123456789abcdef"
    assert bucket(fid) == int(hashlib.sha256(fid.encode()).hexdigest(), 16) % 100
    assert split_of_family(fid) == split_of_bucket(bucket(fid))


def test_split_shares_follow_the_hash_ranges():
    counts = Counter(split_of_family(hashlib.sha256(str(i).encode()).hexdigest()[:16]) for i in range(6000))
    for split, (lo, hi) in BOUNDS.items():
        assert abs(counts[split] / 6000 - (hi - lo) / 100) < 0.03, (split, counts)


@pytest.mark.parametrize("split", SPLITS)
def test_sample_families_returns_distinct_families_that_hash_into_the_split(split):
    rng = random.Random(1)
    specs = sample_families(split, 40, rng, cfg())
    ids = [s.family_id for s in specs]
    assert len(set(ids)) == 40
    assert {split_of_family(i) for i in ids} == {split}
    assert {s.template_id for s in specs} <= set(REGISTRY)


def test_family_id_is_shared_by_cells_of_one_family_and_matches_its_spec():
    config = cfg()
    rng = random.Random(2)
    spec = sample_families("dev", 1, rng, config)[0]
    cells = [sample_cell(spec.template_id.split(".")[0], rng, config, "dev", spec=spec, recipient=True) for _ in range(20)]
    assert {family_id_of(c) for c in cells} == {spec.family_id}
    assert len({tuple(c.keys) for c in cells}) > 1  # key order varies inside the family
    assert len({(c.start, c.inc) for c in cells}) > 5


def test_family_changes_with_any_structural_factor_but_not_with_numbers_or_operator():
    config = cfg()
    rng = random.Random(3)
    spec = sample_families("train", 1, rng, config)[0]
    cell = sample_cell(spec.template_id.split(".")[0], rng, config, "train", spec=spec, recipient=True)
    base = family_id_of(cell)
    assert family_id_of(replace_cell(cell, start=cell.start + 1 if cell.start < 89 else 20, operator="v+c")) == base
    # D1: dose and value_form vary inside a family.
    assert family_id_of(replace_cell(cell, dose=0 if cell.dose else 2, value_form="written" if cell.value_form == "computed" else "computed",
                                     note="none" if cell.dose else "stale_wrong", note_value=None if cell.dose else 12)) == base
    assert family_id_of(replace_cell(cell, distractors=cell.distractors % 6 + 3)) != base
    other_slot = (spec.slot + 1) % n_slots("train")
    keys = tuple(group("train", other_slot))
    assert family_id_of(replace_cell(cell, keys=keys, target=keys[1])) != base


def test_two_thousand_dev_items_give_about_forty_families():
    """D1 target: 40 dev families x 50 items; 2,000 items must land in 35 to 45 families."""
    config = cfg()
    rng = random.Random(7)
    specs = sample_families("dev", 40, rng, config)
    cells = []
    for spec in specs:
        fam = spec.template_id.split(".")[0]
        for i in range(50):
            cells.append(sample_cell(fam, rng, config, "dev", spec=spec, index=i, recipient=True))
    assert len(cells) == 2000
    n_families = len({family_id_of(c) for c in cells})
    assert 35 <= n_families <= 45, n_families


def test_name_pools_are_disjoint_and_name_slots_round_trip():
    seen = [n for p in pools().values() for n in p]
    assert len(seen) == len(set(seen)) == 72
    for split in SPLITS:
        assert len(name_pool(split)) == 24 and n_slots(split) == 8
        for slot in range(n_slots(split)):
            assert slot_of(split, tuple(reversed(group(split, slot)))) == slot
    assert slot_of("dev", ("zzzz", "yyyy", "xxxx")) is None


def test_value_partitions_are_disjoint_and_cover_the_value_grid():
    cfg_values = cfg()["values"]
    pairs = [(s, k) for s in range(cfg_values["start"][0], cfg_values["start"][1] + 1)
             for k in range(cfg_values["inc"][0], cfg_values["inc"][1] + 1)]
    owners = Counter(split_of_values(s, k) for s, k in pairs)
    assert set(owners) == set(SPLITS) and sum(owners.values()) == len(pairs)
    for s, k in pairs[::37]:
        accepting = [sp for sp in SPLITS if value_ok_for(sp)(s, k)]
        assert accepting == [split_of_values(s, k)]
        assert 0 <= value_bucket(s, k) < 100
    # Each split has far more pairs than a pool needs (a pool is a few thousand items).
    assert min(owners.values()) > 500


def cells_for(split: str, n_families: int, per_family: int, seed: int):
    config = cfg()
    rng = random.Random(seed)
    out = []
    for spec in sample_families(split, n_families, rng, config):
        tpl = get_template(spec.template_id)
        for _ in range(per_family):
            r = sample_cell(spec.template_id.split(".")[0], rng, config, split, spec=spec, recipient=True,
                            value_ok=value_ok_for(split))
            out.append(r)
            out.extend(tpl.donor_cells(r, rng, value_ok_for(split)).values())
    return out


def test_split_invariants_no_family_name_or_value_hash_in_two_splits():
    by_split = {s: cells_for(s, 25, 8, seed=7) for s in SPLITS}
    assert check_leakage(by_split) == []
    families = {s: {family_id_of(c) for c in cells} for s, cells in by_split.items()}
    names = {s: {k for c in cells for k in c.keys} for s, cells in by_split.items()}
    values = {s: {(c.start, c.inc) for c in cells} for s, cells in by_split.items()}
    for a in SPLITS:
        for b in SPLITS:
            if a < b:
                assert not families[a] & families[b]
                assert not names[a] & names[b]
                assert not values[a] & values[b]


def test_leakage_audit_flags_each_kind_of_violation():
    dev = cells_for("dev", 3, 2, seed=1)
    train = cells_for("train", 3, 2, seed=1)
    clean = {"dev": dev, "train": train}
    assert check_leakage(clean) == []
    # the same family in two splits
    assert any("appears in" in p for p in check_leakage({"dev": dev, "train": [*train, dev[0]]}))
    # a cell filed under the wrong split: wrong hash, wrong pool, wrong names, wrong value partition
    misfiled = check_leakage({"train": dev})
    assert any("hashes to" in p for p in misfiled)
    assert any("name pool" in p for p in misfiled) and any("outside the train pool" in p for p in misfiled)
    assert any("belong to" in p for p in misfiled)
    # a value pair copied into another split
    foreign = replace_cell(train[0], start=dev[0].start, inc=dev[0].inc)
    assert any("value pair" in p or "belong to" in p for p in check_leakage({"dev": dev, "train": [*train, foreign]}))


def test_zstd_jsonl_round_trip(tmp_path):
    rows = [{"a": 1, "b": [1, 2]}, {"a": 2, "b": []}]
    path = tmp_path / "x.jsonl.zst"
    write_atomic(path, zstd_jsonl(rows))
    assert read_zstd_jsonl(path) == rows
    with pytest.raises(FileExistsError):
        write_atomic(path, b"x")
    assert not list(tmp_path.glob("*.part"))


def test_non_test_splits_write_to_the_output_folder(tmp_path):
    for split in ("train", "dev"):
        path = write_split_file(split, tmp_path / split, "items.jsonl.zst", zstd_jsonl([{"k": split}]))
        assert path == tmp_path / split / "items.jsonl.zst" and read_zstd_jsonl(path) == [{"k": split}]


def test_test_files_go_to_the_sealed_store_and_their_hash_to_the_ledger(tmp_path):
    root = tmp_path / "repo"
    out = tmp_path / "elsewhere"
    path = write_split_file("test", out, "items.jsonl.zst", zstd_jsonl([{"k": 1}]), root)
    assert path == root / SEALED_DIR / "items.jsonl.zst" and not out.exists()
    entries = read_ledger(root)
    assert len(entries) == 1 and entries[0]["event"] == "sealed_write"
    assert entries[0]["file"] == (SEALED_DIR / "items.jsonl.zst").as_posix()
    assert entries[0]["sha256"] == sha256_file(path)
    json.dumps(entries[0])  # serialisable
    with pytest.raises(FileExistsError):
        write_split_file("test", out, "items.jsonl.zst", b"again", root)
    assert sha256_file(path) == entries[0]["sha256"]  # untouched


def test_scoring_cannot_open_sealed_files_without_a_freeze(tmp_path):
    root = tmp_path / "repo"
    write_split_file("test", tmp_path, "items.jsonl.zst", zstd_jsonl([{"k": 1}]), root)
    with pytest.raises(SealedAccessError, match="no freeze"):
        open_test("prereg-v1", root=root)


def test_write_to_sealed_store_rejects_paths():
    from rc.analysis.sealed import write_sealed

    with pytest.raises(ValueError):
        write_sealed("../x", b"")


def test_family_spec_round_trips_through_json():
    spec = sample_families("dev", 1, random.Random(0), cfg())[0]
    assert FamilySpec.model_validate_json(spec.model_dump_json()) == spec
