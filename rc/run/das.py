"""Distributed alignment search: learn an orthonormal basis R [d, k] for a subspace interchange.

For each example, the residual after ``layer`` at the base positions becomes h + (s - h) R R^T, where
s is the source run's residual at the source positions (hooks.patch_subspace). R is trained so the
patched base run assigns high teacher-forced log-probability to the example's counterfactual target
(the answer the source value should produce). The loss is -logP(target answer string), averaged over a
minibatch. R stays orthonormal through torch's orthogonal parametrisation. The model is frozen; only R
gets gradients. Ranks 1, 4 and 16 are the ones the runbook asks for; any rank below d works.

Examples run one at a time (prompts differ in length); gradients accumulate over a minibatch.

Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from rc.run import hooks
from rc.run.prompts import encode
from rc.run.score import answer_text, continuation_logprobs

RANKS = (1, 4, 16)


@dataclass(frozen=True)
class DASExample:
    """A base and a source prompt, the aligned positions in each, and the counterfactual target value."""

    base_ids: list[int]
    source_ids: list[int]
    base_positions: list[int]
    source_positions: list[int]
    target: int


@dataclass
class DASResult:
    """Learned basis R [d, rank] (float32, CPU), the site it was trained at and per-epoch mean loss."""

    R: Any
    layer: int
    rank: int
    losses: list[float] = field(default_factory=list)


def source_states(loaded, layer: int, examples: Sequence[DASExample]) -> list:
    """Residual after ``layer`` at each example's source positions, [P, d] in the model dtype."""
    import torch

    out = []
    for ex in examples:
        store: dict = {}
        with torch.no_grad(), hooks.capture(loaded, "resid", [layer], store, ex.source_positions):
            loaded.model(input_ids=torch.tensor([ex.source_ids], device=loaded.device))
        out.append(store[("resid", layer)][0])
    return out


def target_logprob(loaded, layer: int, R, ex: DASExample, source) -> Any:
    """Teacher-forced logP(target) on the base prompt with the subspace interchanged (differentiable in R)."""
    tgt = encode(loaded.tok, answer_text(ex.target))
    with hooks.patch_subspace(loaded, layer, ex.base_positions, R, source):
        return continuation_logprobs(loaded, ex.base_ids, [tgt])[0]


def fit(
    loaded,
    layer: int,
    examples: Sequence[DASExample],
    rank: int,
    epochs: int = 10,
    lr: float = 1e-2,
    batch_size: int = 8,
    seed: int = 0,
) -> DASResult:
    """Train an orthonormal R of ``rank`` at the residual after ``layer`` on ``examples``."""
    import torch
    from torch.nn.utils.parametrizations import orthogonal

    if not examples:
        raise ValueError("no examples")
    if not 0 < rank < loaded.d_model:
        raise ValueError(f"rank must be in (0, {loaded.d_model}), got {rank}")
    for ex in examples:
        if len(ex.base_positions) != len(ex.source_positions):
            raise ValueError("base_positions and source_positions must have equal length")
    sources = source_states(loaded, layer, examples)

    torch.manual_seed(seed)
    basis = orthogonal(torch.nn.Linear(rank, loaded.d_model, bias=False)).to(loaded.device)
    opt = torch.optim.Adam(basis.parameters(), lr=lr)
    result = DASResult(R=None, layer=layer, rank=rank)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        order = torch.randperm(len(examples), generator=g).tolist()
        total = 0.0
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            opt.zero_grad()
            for i in batch:
                loss = -target_logprob(loaded, layer, basis.weight, examples[i], sources[i]) / len(batch)
                loss.backward()
                total += loss.detach().item() * len(batch)
            opt.step()
        result.losses.append(total / len(examples))
    hooks.assert_no_hooks(loaded.model)
    result.R = cast("torch.Tensor", basis.weight).detach().float().cpu()
    return result
