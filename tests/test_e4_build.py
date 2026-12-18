"""E4 data arms: BIND, SHUF and NEUTRAL cue lines on the 20 hand-written 3-key items (A, B, C)."""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pytest
import yaml

from rc.exp.e4_train import CUE_TEMPLATE, build_arm, load_items, render_prompt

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


def test_smoke_items_are_twenty_balanced_three_key_records(items):
    assert len(items) == 20
    assert Counter(it["answer"] for it in items) == {" A": 10, " B": 10}
    for it in items:
        assert it["entities"] == ["A", "B", "C"]
        assert it["entity"] in ("A", "B", "C")


def test_bind_cue_names_the_true_entity(items):
    rows = build_arm(items, "BIND")
    for it, row in zip(items, rows):
        assert row["cue"] == CUE_TEMPLATE.format(entity=it["entity"])
        assert row["cue_correct"] is True
        assert row["prompt"] == render_prompt(it["context"], it["question"], row["cue"])
        assert row["prompt"].splitlines()[-3] == row["cue"]


def test_shuf_draws_uniformly_over_three_keys_not_derangement(items):
    rows = build_arm(items, "SHUF", seed=0)
    for it, row in zip(items, rows):
        assert row["cue_entity"] in ("A", "B", "C")
        assert row["cue_correct"] == (row["cue_entity"] == it["entity"])
    assert [r["cue"] for r in build_arm(items, "SHUF", seed=0)] == [r["cue"] for r in rows]
    seeds = {tuple(r["cue"] for r in build_arm(items, "SHUF", seed=s)) for s in range(5)}
    assert len(seeds) > 1

    # Single-item SHUF works (no matched-pair requirement) and ~33% match rate holds over many draws.
    assert len(build_arm(items[:1], "SHUF", seed=0)) == 1
    all_cues = [r["cue_entity"] for s in range(150) for r in build_arm(items, "SHUF", seed=s)]
    all_correct = [r["cue_correct"] for s in range(150) for r in build_arm(items, "SHUF", seed=s)]
    rate = sum(all_correct) / len(all_correct)
    assert 0.29 <= rate <= 0.37, f"expected ~1/3 correct cues, got {rate:.3f}"
    for key in ("A", "B", "C"):
        share = all_cues.count(key) / len(all_cues)
        assert 0.29 <= share <= 0.37, f"expected uniform share for {key}, got {share:.3f}"


def test_two_key_item_rejected(items):
    two_key = dict(items[0], entities=["A", "B"], entity="A")
    with pytest.raises(ValueError, match="at least 3 distinct keys"):
        build_arm([two_key], "SHUF")


def test_unknown_arm_and_missing_tokenizer(items):
    with pytest.raises(ValueError, match="unknown data arm"):
        build_arm(items, "CUE")
    with pytest.raises(ValueError, match="needs a tokenizer"):
        build_arm(items, "NEUTRAL")


def test_invalid_item_rejected(items):
    bad = dict(items[0], entity="D")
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
        assert not any(re.search(rf"\b{re.escape(e)}\b", n["cue"]) for e in it["entities"])
        assert n["prompt"].replace(n["cue"], b["cue"]) == b["prompt"]
    print("NEUTRAL cue example:", neutral[0]["cue"], "| BIND cue:", bind[0]["cue"])
