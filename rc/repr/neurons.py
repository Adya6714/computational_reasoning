"""I3: MLP-neuron attribution (Arora et al., arXiv 2601.22594; Anthropic neuron-basis 2026).

Attribution patching over MLP neurons at ``pos_read`` and ``pos_pre_answer``, ranking
neurons by their effect on the (true minus stale) logit margin. Top-k output vectors are
interpreted with the J-lens (J-share against random directions). Causal check: ablate the
top-k stale-writing neurons versus k random neurons and measure the PERSIST rate change.
Bridge to E4: share of the LoRA delta norm that lands on the top-k neurons, versus random.

Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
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
    """Fraction of J-lens row scores on ``token_ids`` vs the same for random directions.

    ``vectors`` is [d, k]. For each column v, scores = J @ v ([K] over lens.token_ids);
    share is the softmax mass on ``token_ids`` within the K-set (plus a small random
    background when those tokens are a subset). ``W_U`` is accepted for API stability
    but unused when the lens already stores target-token rows.
    """
    del W_U  # fitted J-lens rows already encode W_U[k] via the VJP
    V = np.asarray(vectors, dtype=np.float64)
    if V.ndim != 2:
        raise ValueError(f"vectors must be [d, k], got {V.shape}")
    d, k = V.shape
    toks = [int(t) for t in token_ids]
    rng = np.random.default_rng(seed)
    lens_index = {int(t): i for i, t in enumerate(lens.token_ids)}

    def share_of(cols: np.ndarray) -> np.ndarray:
        scores = jlens_mod.apply_jlens(lens, cols.T)  # [m, K]
        # Softmax over the K J-lens tokens; mass on the requested subset.
        shifted = scores - scores.max(axis=-1, keepdims=True)
        p = np.exp(shifted)
        p = p / p.sum(axis=-1, keepdims=True)
        mass = np.zeros(cols.shape[1], dtype=np.float64)
        for t in toks:
            if int(t) in lens_index:
                mass += p[:, lens_index[int(t)]]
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


def _mlp_down(loaded, layer: int):
    from rc.run.cache import _mlp_down as down

    return down(loaded, layer)


def margin_grads_mlp_act(
    loaded,
    ids: Sequence[int],
    positions: Mapping[str, int] | Sequence[int],
    true_token: int,
    stale_token: int,
    *,
    layers: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Gradients of (true - stale) final logit margin wrt MLP post-activations.

    Uses a forward pre-hook on each layer's MLP down-projection (same site as
    ``rc.run.cache`` mlp_act logging) so grads land on the post-activation neuron basis
    at ``pos_read`` and ``pos_pre_answer``. Relies on ``rc.run.hooks`` hygiene only for
    residual patches elsewhere; this path registers temporary pre-hooks itself.
    """
    import torch

    if isinstance(positions, Mapping):
        pos_read = int(positions["pos_read"])
        pos_pre = int(positions["pos_pre_answer"])
        pos_list = [pos_read, pos_pre]
        pos_names = [POS_READ, POS_PRE_ANSWER]
    else:
        pos_list = [int(p) for p in positions]
        pos_names = [POS_READ, POS_PRE_ANSWER][: len(pos_list)]
        if len(pos_list) < 2:
            raise ValueError("need pos_read and pos_pre_answer")

    layer_list = list(range(loaded.n_layers)) if layers is None else [int(L) for L in layers]
    store: dict[tuple[str, int], Any] = {}
    handles = []

    def make_hook(L: int):
        def hook(mod, inp):
            h = inp[0] if isinstance(inp, tuple) else inp
            # Keep a view that requires grad for backward.
            h.retain_grad()
            store[("mlp_act", L)] = h

        return hook

    for L in layer_list:
        handles.append(_mlp_down(loaded, L).register_forward_pre_hook(make_hook(L)))

    try:
        input_ids = torch.tensor([list(ids)], device=loaded.device)
        with torch.enable_grad():
            # Frozen weights: requires-grad embeds so grads reach MLP post-activations.
            embeds = loaded.model.get_input_embeddings()(input_ids).detach().requires_grad_(True)
            out = loaded.model(inputs_embeds=embeds, use_cache=False)
            logits = out.logits[0, -1]  # final prompt position
            margin = logits[int(true_token)] - logits[int(stale_token)]
            margin.backward()
        grads = {}
        acts = {}
        for L in layer_list:
            h = store[("mlp_act", L)]
            g = h.grad
            if g is None:
                continue
            # [P, M] at the named positions
            acts[L] = h[0, pos_list].detach().float().cpu().numpy()
            grads[L] = g[0, pos_list].detach().float().cpu().numpy()
        return dict(
            layers=layer_list,
            positions=pos_names,
            position_ids=pos_list,
            acts=acts,
            grads=grads,
            margin=float(margin.detach().cpu()),
        )
    finally:
        for h in handles:
            h.remove()


def attribution_patching_twins(
    stale_acts: np.ndarray,
    none_acts: np.ndarray,
    grad_margin: np.ndarray,
    *,
    layer: int,
    position: str,
    top_k: int = 50,
) -> list[NeuronScore]:
    """Attribution patching = (stale-twin acts - none-twin acts) x grad, ranked."""
    attr = attribution_patching_scores(none_acts, stale_acts, grad_margin)
    if attr.ndim == 1:
        return rank_neurons(attr, layer=layer, position=position, top_k=top_k)
    return aggregate_neuron_ranks(attr, layer=layer, position=position, top_k=top_k)


def ablate_mlp_neurons_forward(
    loaded,
    ids: Sequence[int],
    layer: int,
    positions: Sequence[int],
    neurons: Sequence[int],
    *,
    mode: str = "mean",
    mean_value: np.ndarray | float | None = None,
) -> Any:
    """Forward with top-k (or random) MLP neurons ablated at ``positions``.

    ``mode='mean'`` replaces activations with ``mean_value`` (default 0 if unset);
    ``mode='zero'`` zeros them. Uses a forward pre-hook on the MLP down-projection.
    Returns the model output (logits available as ``.logits``).
    """
    import torch

    from rc.run import hooks

    if mode not in ("mean", "zero"):
        raise ValueError(f"mode must be 'mean' or 'zero', got {mode!r}")
    idx = [int(i) for i in neurons]
    fill = 0.0 if mode == "zero" or mean_value is None else mean_value

    def edit_pre(mod, inp):
        h = inp[0] if isinstance(inp, tuple) else inp
        new = h.clone()
        pos = [int(p) for p in positions]
        if isinstance(fill, (float, int)):
            new[:, pos, idx] = float(fill)
        else:
            v = torch.as_tensor(fill, device=h.device, dtype=h.dtype)
            if v.ndim == 0:
                new[:, pos, idx] = v
            elif v.ndim == 1:
                new[:, pos, idx] = v[idx].view(1, 1, -1)
            else:
                new[:, pos, idx] = v.to(h.dtype)
        return (new, *inp[1:]) if isinstance(inp, tuple) else new

    handle = _mlp_down(loaded, layer).register_forward_pre_hook(edit_pre)
    try:
        with torch.no_grad():
            out = loaded.model(input_ids=torch.tensor([list(ids)], device=loaded.device), use_cache=False)
        return out
    finally:
        handle.remove()
        hooks.assert_no_hooks(loaded.model)


def random_neuron_ids(n_mlp: int, k: int, *, seed: int = 0, exclude: Sequence[int] | None = None) -> list[int]:
    """Sample ``k`` distinct neuron indices, optionally avoiding ``exclude``."""
    rng = np.random.default_rng(seed)
    ban = set(int(i) for i in (exclude or ()))
    pool = [i for i in range(int(n_mlp)) if i not in ban]
    if k > len(pool):
        raise ValueError(f"k={k} exceeds available neurons {len(pool)}")
    return [int(i) for i in rng.choice(pool, size=k, replace=False)]


def dry_run_cost(
    n_items: int = 400,
    n_layers: int = 36,
    d_mlp: int = 9728,
    top_k: int = 50,
    positions: Sequence[str] = DEFAULT_POSITIONS,
) -> dict[str, Any]:
    """Dry-run cost sketch for neuron ranking + ablation on Qwen3-4B."""
    bytes_acts = n_items * n_layers * len(positions) * d_mlp * 2
    # Grad pass once per item + ablation forwards: topk + random (+ optional zero variant)
    grad_forwards = n_items
    ablation_forwards = 3 * n_items  # clean already cached; topk mean, topk zero, random
    hours = (grad_forwards * 0.5 + ablation_forwards * 0.3) / 3600 + 0.1
    rupees = hours * 84.0
    return dict(
        n_items=n_items,
        n_layers=n_layers,
        d_mlp=d_mlp,
        positions=list(positions),
        top_k=top_k,
        activation_bytes=bytes_acts,
        grad_forwards=grad_forwards,
        ablation_forwards=ablation_forwards,
        note="grads + ablation re-runs; ranking offline on cached mlp_act",
        gpu_hours=hours,
        rupees_before_gst=rupees,
        rupees_with_gst=rupees * 1.18,
        gpu_hours_ablation_est=ablation_forwards * 0.3 / 3600,
        rupees_ablation_est=ablation_forwards * 0.3 / 3600 * 84.0,
    )
