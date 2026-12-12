"""Removal-and-rescue attribution of a fine-tune's gain to QK, OV, MLP and other weight deltas.

Given a base model and a tuned model of the same shape, the weight delta is split into groups (by
default QK, OV, MLP and other — embeddings, layer norms, unembedding — see ``rc.toy.model.GROUP_PATTERNS``).
For a set S of groups, the model ``base + sum of deltas in S`` is scored with a metric, and ``v(S)``
is its gain over the base model. Parameters outside the requested groups stay at their base values in
all of these models.

For each group g the report gives:

- rescue: ``v({g})``, the gain from adding only g's delta to the base model
- removal: ``v(all) - v(all without g)``, the gain lost by removing only g's delta from the tuned groups
- shapley: g's exact Shapley value of the game v; the values sum to ``total_gain = v(all)``
- share: shapley divided by total_gain

``residual_gain`` is the tuned model's gain minus ``total_gain``, i.e. what any unrequested parameters
add on top. It is zero when all changed parameters are covered by the requested groups.
"""
from __future__ import annotations

import copy
import itertools
import math
from collections.abc import Callable, Sequence

import torch

from rc.toy.model import GROUP_PATTERNS, ToyTransformer, param_group
from rc.toy.train import Example, evaluate

Metric = Callable[[ToyTransformer], float]
MAX_GROUPS = 10


def answer_logprob_metric(examples: Sequence[Example], pad_id: int) -> Metric:
    """Metric = mean answer-token log-probability (negative answer loss); higher is better."""
    return lambda model: -evaluate(model, examples, pad_id)["answer_loss"]


def group_deltas(
    base: ToyTransformer, tuned: ToyTransformer, groups: Sequence[str] = tuple(GROUP_PATTERNS)
) -> tuple[dict[str, dict[str, torch.Tensor]], list[str]]:
    """Split ``tuned - base`` into per-group deltas. Also return the names of changed parameters that
    belong to no requested group."""
    b, t = base.state_dict(), tuned.state_dict()
    if b.keys() != t.keys():
        raise ValueError("base and tuned models have different parameters")
    deltas: dict[str, dict[str, torch.Tensor]] = {g: {} for g in groups}
    ungrouped = []
    for name in b:
        d = t[name] - b[name]
        g = param_group(name)
        if g in deltas:
            deltas[g][name] = d
        elif torch.any(d != 0):
            ungrouped.append(name)
    return deltas, ungrouped


def subset_values(
    base: ToyTransformer, deltas: dict[str, dict[str, torch.Tensor]], metric: Metric
) -> dict[frozenset[str], float]:
    """Gain ``v(S)`` over the base model for every subset S of the delta groups."""
    groups = list(deltas)
    if len(groups) > MAX_GROUPS:
        raise ValueError(f"exact Shapley needs 2^n evaluations; at most {MAX_GROUPS} groups")
    base_state = {k: v.clone() for k, v in base.state_dict().items()}
    work = copy.deepcopy(base)
    raw: dict[frozenset[str], float] = {}
    with torch.no_grad():
        for r in range(len(groups) + 1):
            for subset in itertools.combinations(groups, r):
                state = {k: v.clone() for k, v in base_state.items()}
                for g in subset:
                    for name, d in deltas[g].items():
                        state[name] += d
                work.load_state_dict(state)
                raw[frozenset(subset)] = metric(work)
    v0 = raw[frozenset()]
    return {s: val - v0 for s, val in raw.items()}


def shapley(values: dict[frozenset[str], float], players: Sequence[str]) -> dict[str, float]:
    """Exact Shapley values of the game ``values`` (which must contain every subset of ``players``)."""
    n = len(players)
    out = {}
    for p in players:
        others = [q for q in players if q != p]
        phi = 0.0
        for r in range(n):
            weight = math.factorial(r) * math.factorial(n - r - 1) / math.factorial(n)
            for subset in itertools.combinations(others, r):
                s = frozenset(subset)
                phi += weight * (values[s | {p}] - values[s])
        out[p] = phi
    return out


def removal_rescue(
    base: ToyTransformer,
    tuned: ToyTransformer,
    metric: Metric,
    groups: Sequence[str] = tuple(GROUP_PATTERNS),
) -> dict:
    """Attribute the tuned model's gain over ``base`` to the weight-delta groups; see the module doc."""
    deltas, ungrouped = group_deltas(base, tuned, groups)
    values = subset_values(base, deltas, metric)
    delta_l2 = {g: math.sqrt(sum(float((d.double() ** 2).sum()) for d in deltas[g].values())) for g in groups}
    return summarize(values, list(groups), metric(tuned) - metric(base), delta_l2, ungrouped)


def summarize(
    values: dict[frozenset[str], float],
    players: Sequence[str],
    tuned_gain: float,
    delta_l2: dict[str, float],
    ungrouped: Sequence[str] = (),
) -> dict:
    """Removal, rescue, Shapley and share per group from the subset gains ``values`` (see the module doc).

    Model-agnostic: rc.exp.e5_attrib builds ``values`` from LoRA deltas and calls this same function."""
    everything = frozenset(players)
    total = values[everything]
    phi = shapley(values, players)
    per_group = {
        g: {
            "rescue": values[frozenset({g})],
            "removal": total - values[everything - {g}],
            "shapley": phi[g],
            "share": phi[g] / total if total != 0 else float("nan"),
            "delta_l2": delta_l2[g],
        }
        for g in players
    }
    return {
        "groups": per_group,
        "total_gain": total,
        "tuned_gain": tuned_gain,
        "residual_gain": tuned_gain - total,
        "shapley_sum": sum(phi.values()),
        "ungrouped_changed": list(ungrouped),
        "subset_gains": {"+".join(sorted(s)) or "none": v for s, v in sorted(values.items(), key=lambda kv: len(kv[0]))},
    }
