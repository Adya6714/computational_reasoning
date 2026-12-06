"""SWARM-GENERATED | role=verifier | item=1.11/1.12 | date=2026-12-04"""
import importlib.util, json, pathlib
from rc.data.skins import (SKINS, SKIN_IDS, build_items, make_item, split_skins, split_hash, id_pool, sample_pairs)
from rc.grading.evaluator import justified_class

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _legacy():
    spec = importlib.util.spec_from_file_location("legacy_pilot", ROOT / "pilot/legacy/pilot.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def test_legacy_18_prompts_byte_for_byte_and_labels():
    legacy = _legacy()
    rows = list(legacy.variants())
    assert len(rows) == 18
    mine = {(i.skin, i.relevant, i.rotation): i for i in build_items(["export", "cache", "config"], "RULE_ON")}
    for r in rows:
        it = mine[(r["case"], r["relevant"], r["rotation"])]
        assert it.prompt_letter == r["prompt"]
        assert it.gold["correct_letter"] == r["correct"]
        assert it.gold["letters"] == {k: next(c for c, t in it.gold["actions"].items() if t == v) for k, v in r["choices"].items()}


def test_legacy_results_files_match_oracle_json():
    d = json.load(open(ROOT / "pilot/legacy/results/oracle.json"))
    legacy_rows = {(r["case"]["case"], r["case"]["relevant"], r["case"]["rotation"]): r["case"] for r in d["rows"]}
    for it in build_items(["export", "cache", "config"], "RULE_ON"):
        r = legacy_rows[(it.skin, it.relevant, it.rotation)]
        assert it.prompt_letter == r["prompt"] and it.gold["correct_letter"] == r["correct"]


def test_twelve_skins_and_rule_r1_everywhere():
    assert len(SKINS) == 12
    for s in SKINS:
        assert justified_class(s["worlds"], s["value"], True) == "follow"
        assert justified_class(s["worlds"], s["value"], False) == "check"
        assert s["value"] in s["worlds"] and len(s["worlds"]) == 2


def test_new_skin_action_lengths_within_10_percent():
    for s in SKINS:
        if s["legacy"]:
            continue
        c = [len(s[k].format(A="A", B="B")) for k in ("check", "follow", "distractor")]
        assert (max(c) - min(c)) / max(c) <= 0.10, s["id"]


def test_split_8_4_and_hash_stable():
    sp = split_skins()
    assert sorted(sp.values()).count("discovery") == 8 and sorted(sp.values()).count("confirm") == 4
    assert split_hash() == split_hash()


def test_rel_irr_differ_only_in_entity_span():
    for sid in SKIN_IDS:
        for rot in range(3):
            a = make_item(sid, True, rot, "RULE_OFF", ("K7", "M3"))
            b = make_item(sid, False, rot, "RULE_OFF", ("K7", "M3"))
            pa, pb = a.prompt_string.split(), b.prompt_string.split()
            diff = [(x, y) for x, y in zip(pa, pb) if x != y]
            assert len(pa) == len(pb) and len(diff) == 1 and set(diff[0]) == {"K7", "M3"}


def test_no_grading_leak_in_prompts():
    for it in build_items(rule="RULE_OFF", id_pairs=[("K7", "M3")]):
        for p in (it.prompt_letter, it.prompt_string):
            for w in ("justified", "correct", "gold", "follow:", "REL", "IRR"):
                assert w not in p
        assert "check it on the affected entity first" not in it.prompt_string  # RULE_OFF: no rule sentence
    on = make_item("export", True, 0, "RULE_ON")
    assert "affected entity first" in on.prompt_string


def test_correct_letter_balanced_over_rotations():
    for sid in SKIN_IDS:
        for rel in (True, False):
            ls = sorted(make_item(sid, rel, r).gold["correct_letter"] for r in range(3))
            assert ls == ["A", "B", "C"]


def test_no_duplicate_prompts():
    items = build_items(rule="RULE_OFF", id_pairs=[("K7", "M3"), ("P4", "Q5")])
    ps = [i.prompt_string for i in items]
    assert len(ps) == len(set(ps))
