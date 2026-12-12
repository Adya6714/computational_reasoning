"""Plant a known mechanism into a toy model so methods can be checked against ground truth.

A plant is a fine-tune of a trained base model in which every parameter outside the chosen set is
frozen, so the location of the change is known by construction:

- ``qk``: only query and key projections train
- ``ov``: only value and output projections train
- ``mlp``: only MLP weights train
- ``full``: every parameter trains

The default plant target is the stale answer (aliasing ignored), so a plant teaches the model a
behaviour its base training contradicts.
"""
from __future__ import annotations

import copy
from collections.abc import Callable, Sequence

from rc.toy.model import ToyTransformer, param_group
from rc.toy.train import Example, TrainConfig, train

MODES: dict[str, frozenset[str] | None] = {
    "qk": frozenset({"QK"}),
    "ov": frozenset({"OV"}),
    "mlp": frozenset({"MLP"}),
    "full": None,
}


def trainable_names(model: ToyTransformer, mode: str) -> list[str]:
    """Names of the parameters a plant in ``mode`` is allowed to change."""
    if mode not in MODES:
        raise ValueError(f"unknown plant mode {mode!r}; choose from {sorted(MODES)}")
    groups = MODES[mode]
    return [n for n, _ in model.named_parameters() if groups is None or param_group(n) in groups]


def freeze_for_mode(model: ToyTransformer, mode: str) -> list[str]:
    """Set ``requires_grad`` so only the parameters of ``mode`` train; return their names."""
    names = set(trainable_names(model, mode))
    for n, p in model.named_parameters():
        p.requires_grad_(n in names)
    return sorted(names)


def plant(
    base: ToyTransformer,
    examples: Sequence[Example],
    mode: str,
    cfg: TrainConfig,
    pad_id: int,
    log: Callable[[int, float], None] | None = None,
) -> tuple[ToyTransformer, list[str], list[float]]:
    """Fine-tune a copy of ``base`` in ``mode``. Returns the tuned model (all parameters unfrozen again),
    the names that were trainable, and the per-step losses. ``base`` is not modified."""
    tuned = copy.deepcopy(base)
    names = freeze_for_mode(tuned, mode)
    losses = train(tuned, examples, cfg, pad_id, log=log)
    for p in tuned.parameters():
        p.requires_grad_(True)
    return tuned, names, losses
