"""E4 data arms: BIND, SHUF and NEUTRAL cue lines on the 20 hand-written smoke items."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
import yaml

from rc.exp.e4_train import CUE_TEMPLATE, build_arm, load_items, match_key, render_prompt

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "configs" / "campaigns" / "e4_smoke.yaml"
PYTHIA = "EleutherAI/pythia-70m-deduped"
PYTHIA_REV = "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c"


def pythia_cached() -> bool:
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(PYTHIA, "config.json", revision=PYTHIA_REV), str)


needs_pythia = pytest.mark.skipif(not pythia_cached(), reason="Pythia-70M not in the local Hugging Face cache")


@pytest.fixture(scope="module")
def items():
    return load_items(yaml.safe_load(SMOKE.read_text())["items"])


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(PYTHIA, revision=PYTHIA_REV, local_files_only=True)


def test_smoke_items_are_twenty_balanced_pairs(items):
    assert len(items) == 20
    assert Counter(it["answer"] for it in items) == {" A": 10, " B": 10}
    groups = Counter(match_key(it) for it in items)
    assert len(groups) == 10 and set(groups.values()) == {2}


def test_bind_cue_names_the_true_entity(items):
    rows = build_arm(items, "BIND")
    for it, row in zip(items, rows):
        assert row["cue"] == CUE_TEMPLATE.format(entity=it["entity"])
        assert row["cue_correct"] is True
        assert row["prompt"] == render_prompt(it["context"], it["question"], row["cue"])
        assert row["prompt"].splitlines()[-3] == row["cue"]


def test_shuf_permutes_entities_within_matched_cases(items):
    rows = build_arm(items, "SHUF", seed=0)
    by_group: dict[str, list] = {}
    for it, row in zip(items, rows):
        assert row["cue_entity"] in it["entities"]
        by_group.setdefault(match_key(it), []).append((it["entity"], row["cue_entity"]))
    for pairs in by_group.values():
        assert sorted(e for e, _ in pairs) == sorted(c for _, c in pairs)
    assert [r["cue"] for r in build_arm(items, "SHUF", seed=0)] == [r["cue"] for r in rows]
    seeds = {tuple(r["cue"] for r in build_arm(items, "SHUF", seed=s)) for s in range(5)}
    assert len(seeds) > 1


def test_shuf_rejects_unmatched_singletons(items):
    with pytest.raises(ValueError, match="at least 2 items"):
        build_arm(items[:3], "SHUF")


def test_unknown_arm_and_missing_tokenizer(items):
    with pytest.raises(ValueError, match="unknown data arm"):
        build_arm(items, "CUE")
    with pytest.raises(ValueError, match="needs a tokenizer"):
        build_arm(items, "NEUTRAL")


def test_invalid_item_rejected(items):
    bad = dict(items[0], entity="gamma")
    with pytest.raises(ValueError, match="not in entities"):
        build_arm([bad, items[1]], "BIND")


@needs_pythia
def test_neutral_matches_bind_token_length_and_names_no_entity(items, tok):
    bind = build_arm(items, "BIND", tok)
    neutral = build_arm(items, "NEUTRAL", tok)
    for it, b, n in zip(items, bind, neutral):
        nb = len(tok(b["prompt"], add_special_tokens=False).input_ids)
        nn = len(tok(n["prompt"], add_special_tokens=False).input_ids)
        assert nb == nn, (it["id"], b["cue"], n["cue"])
        assert n["cue_entity"] is None and n["cue_correct"] is None
        assert not any(e in n["cue"] for e in it["entities"])
        assert n["prompt"].replace(n["cue"], b["cue"]) == b["prompt"]
    print("NEUTRAL cue example:", neutral[0]["cue"], "| BIND cue:", bind[0]["cue"])
