"""MLP-neuron attribution, J-share, ablation contrast, and LoRA delta bridge (I3)."""
from __future__ import annotations

import numpy as np

from rc.repr import jlens, neurons


def test_attribution_patching_and_rank():
    clean = np.zeros(5)
    dirty = np.array([0.0, 2.0, 0.0, -3.0, 0.0])
    grad = np.ones(5)
    attr = neurons.attribution_patching_scores(clean, dirty, grad)
    assert np.allclose(attr, dirty)
    ranked = neurons.rank_neurons(attr, layer=2, position="pos_read", top_k=2, stale_writing=True)
    assert [n.neuron for n in ranked] == [3, 1] or ranked[0].neuron == 3
    assert ranked[0].attribution == -3.0


def test_aggregate_and_output_vectors():
    rng = np.random.default_rng(0)
    per_item = rng.normal(size=(20, 10))
    per_item[:, 4] -= 5  # consistently stale-writing
    ranked = neurons.aggregate_neuron_ranks(per_item, layer=1, position="pos_pre_answer", top_k=3)
    assert ranked[0].neuron == 4
    W = rng.normal(size=(16, 10))
    vecs = neurons.neuron_output_vectors(W, [4, 2])
    assert vecs.shape == (16, 2)
    assert np.allclose(vecs[:, 0], W[:, 4])


def test_j_share_and_ablation_contrast():
    d, V, M = 8, 40, 12
    rng = np.random.default_rng(0)
    W_U = rng.normal(size=(V, d))
    lens = jlens.identity_lens(d, layer=0)
    # Make neuron 0's column point at token 5.
    W_down = rng.normal(size=(d, M)) * 0.01
    W_down[:, 0] = W_U[5]
    share = neurons.j_share(neurons.neuron_output_vectors(W_down, [0]), lens, W_U, [5], n_random=16, seed=0)
    assert share["j_share_excess"] > 0

    clean = [True, True, False, True, False, True] * 2
    topk = [False, False, False, True, False, False] * 2
    rand = [True, True, False, True, False, True] * 2
    fams = [f"F{i // 2}" for i in range(len(clean))]
    out = neurons.compare_top_k_vs_random_ablation(clean, topk, rand, fams, n_boot=200, seed=0)
    assert out["topk"]["delta"]["estimate"] < 0
    assert out["topk_minus_random"]["estimate"] < 0


def test_lora_delta_neuron_share():
    rng = np.random.default_rng(0)
    D = rng.normal(size=(32, 20)) * 0.1
    D[:, 3] *= 20
    D[:, 7] *= 20
    out = neurons.lora_delta_neuron_share(D, [3, 7], n_random=32, seed=0)
    assert out["top_k_share"] > out["random_share_mean"]
    assert out["excess_over_random"] > 0


def test_ablate_and_dry_run():
    acts = np.ones((4, 10))
    out = neurons.ablate_neurons(acts, [1, 2], value=0.0)
    assert out[0, 1] == 0 and acts[0, 1] == 1
    cost = neurons.dry_run_cost(n_items=10, n_layers=2, d_mlp=16, top_k=5)
    assert cost["ablation_forwards"] == 20
