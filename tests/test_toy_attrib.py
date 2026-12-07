"""Removal-and-rescue attribution: exact Shapley values, efficiency, and recovery of planted locations."""
from __future__ import annotations

import itertools

import pytest
import torch

from rc.toy.attrib import answer_logprob_metric, removal_rescue, shapley
from rc.toy.data import builtin_items, corpus
from rc.toy.model import ToyConfig, ToyTransformer
from rc.toy.plant import plant
from rc.toy.tokenizer import ByteBPE
from rc.toy.train import TrainConfig, encode_items

PLANT = TrainConfig(steps=10, batch_size=4, warmup_steps=1, weight_decay=0.0, seed=1, stale=True)


def _game(players, fn):
    return {frozenset(s): fn(frozenset(s)) for r in range(len(players) + 1) for s in itertools.combinations(players, r)}


def test_shapley_on_a_known_game():
    players = ["QK", "OV", "MLP"]
    solo = {"QK": 1.0, "OV": 2.0, "MLP": 4.0}
    values = _game(players, lambda s: sum(solo[p] for p in s) + (3.0 if {"QK", "OV"} <= s else 0.0))
    phi = shapley(values, players)
    assert phi == pytest.approx({"QK": 2.5, "OV": 3.5, "MLP": 4.0})
    assert sum(phi.values()) == pytest.approx(values[frozenset(players)])


@pytest.fixture(scope="module")
def setup():
    items = builtin_items()
    tok = ByteBPE.train(corpus(items), vocab_size=2048)
    examples = encode_items(tok, items, 512, stale=True)
    torch.manual_seed(0)
    base = ToyTransformer(ToyConfig())
    return base, examples, tok.pad_id, answer_logprob_metric(examples, tok.pad_id)


def test_shapley_shares_sum_to_total_gain_for_full_plant(setup):
    base, examples, pad, metric = setup
    tuned, _, _ = plant(base, examples, "full", PLANT, pad)
    report = removal_rescue(base, tuned, metric)
    print({g: round(r["shapley"], 4) for g, r in report["groups"].items()}, "total", round(report["total_gain"], 4))
    assert set(report["groups"]) == {"QK", "OV", "MLP", "other"}
    phi = [r["shapley"] for r in report["groups"].values()]
    assert report["total_gain"] > 0
    assert sum(phi) == pytest.approx(report["total_gain"], rel=1e-6, abs=1e-6)
    assert sum(r["share"] for r in report["groups"].values()) == pytest.approx(1.0, rel=1e-6)
    assert report["tuned_gain"] == pytest.approx(report["total_gain"] + report["residual_gain"])
    assert report["residual_gain"] == pytest.approx(0.0, abs=1e-6)
    assert report["ungrouped_changed"] == []
    assert report["groups"]["other"]["delta_l2"] > 0
    gains = report["subset_gains"]
    for g, r in report["groups"].items():
        others = "+".join(sorted(set(report["groups"]) - {g}))
        assert r["rescue"] == gains[g]
        assert r["removal"] == pytest.approx(report["total_gain"] - gains[others])

    # Explicitly excluding "other" leaves embeddings/layer norms ungrouped as before.
    three = removal_rescue(base, tuned, metric, groups=("QK", "OV", "MLP"))
    assert "embed.weight" in three["ungrouped_changed"]


@pytest.mark.parametrize("mode,group", [("qk", "QK"), ("mlp", "MLP")])
def test_single_group_plant_is_attributed_to_that_group(setup, mode, group):
    base, examples, pad, metric = setup
    tuned, _, _ = plant(base, examples, mode, PLANT, pad)
    report = removal_rescue(base, tuned, metric)
    assert report["total_gain"] > 0
    assert report["ungrouped_changed"] == []
    assert report["residual_gain"] == pytest.approx(0.0, abs=1e-6)
    for g, r in report["groups"].items():
        if g == group:
            assert r["share"] == pytest.approx(1.0)
            assert r["rescue"] == pytest.approx(report["total_gain"])
            assert r["removal"] == pytest.approx(report["total_gain"])
        else:
            assert r["shapley"] == 0.0 and r["rescue"] == 0.0 and r["removal"] == 0.0 and r["delta_l2"] == 0.0
