"""I3: MLP-neuron attribution (Arora et al., arXiv 2601.22594; Anthropic neuron-basis 2026).

Attribution patching over MLP neurons at ``pos_read`` and ``pos_pre_answer``, ranking
neurons by their effect on the (true minus stale) logit margin. Top-k output vectors are
interpreted with the J-lens (J-share against random directions). Causal check: ablate the
top-k stale-writing neurons versus k random neurons and measure the PERSIST rate change.
Bridge to E4: share of the LoRA delta norm that lands on the top-k neurons, versus random.

Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from rc.analysis.stats import family_bootstrap
from rc.repr import jlens as jlens_mod

POS_READ = "pos_read"
POS_PRE_ANSWER = "pos_pre_answer"
DEFAULT_POSITIONS = (POS_READ, POS_PRE_ANSWER)


@dataclass(frozen=True)
class NeuronScore:
    """Attribution of one MLP neuron at one (layer, position)."""

    layer: int
    position: str
    neuron: int
    attribution: float  # effect on (true - stale) logit margin


def attribution_patching_scores(
    clean_acts: np.ndarray,
    dirty_acts: np.ndarray,
    grad_margin: np.ndarray,
) -> np.ndarray:
    """Attribution patching: (dirty - clean) * d(margin)/d(act) per neuron.

    Arrays are [..., M] aligned; returns attributions with the same shape.
    """
    clean = np.asarray(clean_acts, dtype=np.float64)
    dirty = np.asarray(dirty_acts, dtype=np.float64)
    g = np.asarray(grad_margin, dtype=np.float64)
    if clean.shape != dirty.shape or clean.shape != g.shape:
        raise ValueError(f"shape mismatch: clean {clean.shape} dirty {dirty.shape} grad {g.shape}")
    return (dirty - clean) * g


def rank_neurons(
    attributions: np.ndarray,
    *,
    layer: int,
    position: str,
    top_k: int | None = None,
    stale_writing: bool = True,
) -> list[NeuronScore]:
    """Rank neurons by attribution on (true - stale) margin.

    ``stale_writing=True`` ranks by most negative attribution (patching dirty/stale
    activation hurts the true-minus-stale margin, i.e. writes stale).
    """
    attr = np.asarray(attributions, dtype=np.float64).reshape(-1)
    order = np.argsort(attr) if stale_writing else np.argsort(-attr)
    if top_k is not None:
        order = order[: int(top_k)]
    return [NeuronScore(layer=int(layer), position=str(position), neuron=int(i),
                        attribution=float(attr[i])) for i in order]


def aggregate_neuron_ranks(
    per_item_attr: np.ndarray,
    *,
    layer: int,
    position: str,
    top_k: int = 50,
    stale_writing: bool = True,
) -> list[NeuronScore]:
    """Mean attribution across items [n, M], then rank."""
    mean_attr = np.asarray(per_item_attr, dtype=np.float64).mean(axis=0)
    return rank_neurons(mean_attr, layer=layer, position=position, top_k=top_k, stale_writing=stale_writing)


def neuron_output_vectors(down_weight: np.ndarray, neurons: Sequence[int]) -> np.ndarray:
    """Columns of the MLP down-projection for ``neurons``: [d_model, k].

    ``down_weight`` is [d_model, d_mlp] (as in nn.Linear.weight).
    """
    W = np.asarray(down_weight, dtype=np.float64)
    idx = [int(i) for i in neurons]
    return W[:, idx]


def j_share(
    vectors: np.ndarray,
    lens: jlens_mod.JLens,
    W_U: np.ndarray,
    token_ids: Sequence[int],
    *,
    n_random: int = 64,
    seed: int = 0,
) -> dict[str, Any]:
    """Fraction of J-lens readout mass on ``token_ids`` vs the same for random directions.

    ``vectors`` is [d, k]. For each column, transport through J, score tokens, take the
    share of positive mass on ``token_ids``. Compare to ``n_random`` Gaussian directions.
    """
    V = np.asarray(vectors, dtype=np.float64)
    if V.ndim != 2:
        raise ValueError(f"vectors must be [d, k], got {V.shape}")
    d, k = V.shape
    toks = [int(t) for t in token_ids]
    rng = np.random.default_rng(seed)

    def share_of(cols: np.ndarray) -> np.ndarray:
        # cols [d, m]
        transported = jlens_mod.apply_jlens(lens, cols.T)  # [m, d]
        logits = jlens_mod.readout_logits(W_U, transported, do_norm=True)  # [m, V]
        # Softmax over vocab is huge; use a local share among tokens of interest + a
        # random background set for numerical stability.
        bg = rng.integers(0, logits.shape[-1], size=32)
        idx = np.unique(np.concatenate([toks, bg]))
        sub = logits[:, idx]
        sub = sub - sub.max(axis=-1, keepdims=True)
        p = np.exp(sub)
        p = p / p.sum(axis=-1, keepdims=True)
        # Map token positions in idx.
        pos = {int(t): i for i, t in enumerate(idx)}
        mass = np.zeros(cols.shape[1], dtype=np.float64)
        for t in toks:
            mass += p[:, pos[int(t)]]
        return mass

    neuron_shares = share_of(V)
    rand = rng.normal(size=(d, n_random))
    rand = rand / np.linalg.norm(rand, axis=0, keepdims=True).clip(min=1e-8)
    random_shares = share_of(rand)
    return dict(
        neuron_share_mean=float(neuron_shares.mean()),
        neuron_share_per=neuron_shares.tolist(),
        random_share_mean=float(random_shares.mean()),
        random_share_std=float(random_shares.std()),
        j_share_excess=float(neuron_shares.mean() - random_shares.mean()),
        n_neurons=k,
        n_random=n_random,
        token_ids=toks,
    )


def ablate_neurons(acts: np.ndarray, neurons: Sequence[int], value: float = 0.0) -> np.ndarray:
    """Return a copy of MLP activations [..., M] with ``neurons`` set to ``value``."""
    out = np.array(acts, dtype=np.float64, copy=True)
    out[..., [int(i) for i in neurons]] = value
    return out


def persist_rate_change(
    persist_before: Sequence[bool],
    persist_after: Sequence[bool],
    families: Sequence[Any],
    *,
    n_boot: int = 4000,
    seed: int = 0,
) -> dict[str, Any]:
    """Family-bootstrap CI for the change in PERSIST rate after an ablation."""
    before = np.asarray(persist_before, dtype=float)
    after = np.asarray(persist_after, dtype=float)
    if before.shape != after.shape or before.shape[0] != len(families):
        raise ValueError("persist vectors and families must align")
    delta = after - before
    boot = family_bootstrap(delta, families, n_boot=n_boot, seed=seed)
    return dict(
        rate_before=float(before.mean()) if len(before) else float("nan"),
        rate_after=float(after.mean()) if len(after) else float("nan"),
        delta=boot,
        n=int(len(before)),
    )


def compare_top_k_vs_random_ablation(
    persist_clean: Sequence[bool],
    persist_topk: Sequence[bool],
    persist_random: Sequence[bool],
    families: Sequence[Any],
    *,
    n_boot: int = 4000,
    seed: int = 0,
) -> dict[str, Any]:
    """PERSIST rate change for top-k stale-writing ablation vs k random neurons."""
    top = persist_rate_change(persist_clean, persist_topk, families, n_boot=n_boot, seed=seed)
    rnd = persist_rate_change(persist_clean, persist_random, families, n_boot=n_boot, seed=seed + 1)
    # Difference of deltas at the item level: (after_topk - clean) - (after_rand - clean)
    d_top = np.asarray(persist_topk, float) - np.asarray(persist_clean, float)
    d_rnd = np.asarray(persist_random, float) - np.asarray(persist_clean, float)
    contrast = family_bootstrap(d_top - d_rnd, families, n_boot=n_boot, seed=seed + 2)
    return dict(topk=top, random=rnd, topk_minus_random=contrast)


def lora_delta_neuron_share(
    delta_down: np.ndarray,
    neurons: Sequence[int],
    *,
    n_random: int = 64,
    seed: int = 0,
) -> dict[str, Any]:
    """Share of LoRA delta norm on MLP down-projection columns for top-k vs random neurons.

    ``delta_down`` is [d_model, d_mlp] (adapter delta on the down projection, or the
    effective column-wise delta). Column norms are the per-neuron contributions.
    """
    D = np.asarray(delta_down, dtype=np.float64)
    if D.ndim != 2:
        raise ValueError(f"delta_down must be [d_model, d_mlp], got {D.shape}")
    col_norm = np.linalg.norm(D, axis=0)
    total = float(col_norm.sum()) + 1e-12
    idx = np.array([int(i) for i in neurons], dtype=int)
    top_share = float(col_norm[idx].sum() / total)
    rng = np.random.default_rng(seed)
    rand_shares = []
    for _ in range(n_random):
        ridx = rng.choice(D.shape[1], size=len(idx), replace=False)
        rand_shares.append(float(col_norm[ridx].sum() / total))
    rand_shares_a = np.asarray(rand_shares, dtype=np.float64)
    return dict(
        top_k_share=top_share,
        random_share_mean=float(rand_shares_a.mean()),
        random_share_std=float(rand_shares_a.std()),
        excess_over_random=float(top_share - rand_shares_a.mean()),
        k=len(idx),
        n_random=n_random,
        total_col_norm=float(col_norm.sum()),
    )


def attribution_from_cached_pass(
    mlp_act_clean: np.ndarray,
    mlp_act_dirty: np.ndarray,
    grad_margin: np.ndarray,
    *,
    layer: int,
    position: str,
    top_k: int = 50,
) -> list[NeuronScore]:
    """Convenience: attribution patching on one layer's cached mlp_act [n, M]."""
    attr = attribution_patching_scores(mlp_act_clean, mlp_act_dirty, grad_margin)
    if attr.ndim == 1:
        return rank_neurons(attr, layer=layer, position=position, top_k=top_k)
    return aggregate_neuron_ranks(attr, layer=layer, position=position, top_k=top_k)


def dry_run_cost(
    n_items: int = 400,
    n_layers: int = 36,
    d_mlp: int = 9728,
    top_k: int = 50,
    positions: Sequence[str] = DEFAULT_POSITIONS,
) -> dict[str, Any]:
    """Dry-run cost sketch for neuron ranking + ablation (mostly reuse of E0 cache)."""
    bytes_acts = n_items * n_layers * len(positions) * d_mlp * 2
    # Ablation forwards: 2 (topk + random) * n_items
    extra_forwards = 2 * n_items
    return dict(
        n_items=n_items,
        n_layers=n_layers,
        d_mlp=d_mlp,
        positions=list(positions),
        top_k=top_k,
        activation_bytes=bytes_acts,
        ablation_forwards=extra_forwards,
        note="ranking is offline on cached mlp_act; ablation needs forwards",
        gpu_hours_ablation_est=extra_forwards * 0.3 / 3600,  # ~0.3s log-like pass
        rupees_ablation_est=extra_forwards * 0.3 / 3600 * 84.0,
    )
