"""Direction 10: functional correspondence versus linear CKA across E4 arms (design Learning Mechanics).

Fit a linear map from model A's read-site activations to model B's on TRAINING operators only,
then measure cross-model interchange on HELD-OUT operators (patch the mapped A-state into B and
score B against the oracle from program execution). Report linear CKA on the same activation
pairs as the geometric baseline.

Pairs: BIND vs SHUF vs NEUTRAL arms, and seeds within an arm. This module contributes a
falsifiable instance under ``prereg/learning_mechanics.md`` (H-LM10). It must not be written as
resolving Direction 10.
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rc.common.manifest import ROOT

RUPEES_PER_HOUR = 84.0
GST = 0.18
DATA_ARMS = ("BIND", "SHUF", "NEUTRAL")
DEFAULT_SEC_PER_FORWARD = 0.04


def fit_linear_map(x_a: np.ndarray, x_b: np.ndarray) -> np.ndarray:
    """Least-squares ``W`` with ``x_a @ W ≈ x_b``. Shapes ``[N, d_a]``, ``[N, d_b]`` → ``[d_a, d_b]``."""
    a = np.asarray(x_a, dtype=np.float64)
    b = np.asarray(x_b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[0]:
        raise ValueError(f"need matching [N, d] matrices, got {a.shape} and {b.shape}")
    if a.shape[0] < 1:
        raise ValueError("need at least one training row")
    w, _, _, _ = np.linalg.lstsq(a, b, rcond=None)
    return np.asarray(w, dtype=np.float64)


def apply_map(x_a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Apply a fitted map: ``x_a @ W``."""
    return np.asarray(x_a, dtype=np.float64) @ np.asarray(w, dtype=np.float64)


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear Centered Kernel Alignment between row-aligned activation matrices."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[0]:
        raise ValueError(f"CKA needs matching [N, d] matrices, got {a.shape} and {b.shape}")
    if a.shape[0] < 2:
        raise ValueError("CKA needs at least two rows")
    a = a - a.mean(axis=0, keepdims=True)
    b = b - b.mean(axis=0, keepdims=True)
    # HSIC with linear kernels: ||Y^T X||_F^2, normalised.
    hsic_ab = float(np.sum((a.T @ b) ** 2))
    hsic_aa = float(np.sum((a.T @ a) ** 2))
    hsic_bb = float(np.sum((b.T @ b) ** 2))
    den = math.sqrt(hsic_aa * hsic_bb)
    if den == 0.0:
        return float("nan")
    return hsic_ab / den


def map_r2(x_a: np.ndarray, x_b: np.ndarray, w: np.ndarray | None = None) -> float:
    """Fraction of variance in ``x_b`` explained by the linear map from ``x_a``."""
    b = np.asarray(x_b, dtype=np.float64)
    pred = apply_map(x_a, w if w is not None else fit_linear_map(x_a, x_b))
    resid = b - pred
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((b - b.mean(axis=0, keepdims=True)) ** 2))
    if ss_tot == 0.0:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def functional_score(
    x_train_a: np.ndarray,
    x_train_b: np.ndarray,
    x_test_a: np.ndarray,
    x_test_b: np.ndarray,
) -> dict[str, Any]:
    """Fit on train operators; score mapped A against B on held-out operators.

    ``functional_cosine`` is the mean per-row absolute cosine between ``x_test_a @ W`` and
    ``x_test_b`` (activation-space stand-in when a model forward is not available).
    ``cka_train`` / ``cka_test`` are the geometric baselines on the same splits.
    """
    w = fit_linear_map(x_train_a, x_train_b)
    mapped = apply_map(x_test_a, w)
    b = np.asarray(x_test_b, dtype=np.float64)
    cosines = []
    for i in range(mapped.shape[0]):
        na = float(np.linalg.norm(mapped[i]))
        nb = float(np.linalg.norm(b[i]))
        if na == 0.0 or nb == 0.0:
            cosines.append(float("nan"))
        else:
            cosines.append(float(np.dot(mapped[i], b[i]) / (na * nb)))
    return dict(
        w_shape=list(w.shape),
        train_r2=float(map_r2(x_train_a, x_train_b, w)),
        test_r2=float(map_r2(x_test_a, x_test_b, w)),
        functional_cosine=float(np.nanmean(cosines)) if cosines else float("nan"),
        cka_train=float(linear_cka(x_train_a, x_train_b)),
        cka_test=float(linear_cka(x_test_a, x_test_b)),
        n_train=int(np.asarray(x_train_a).shape[0]),
        n_test=int(np.asarray(x_test_a).shape[0]),
        note="contributes a falsifiable instance for Direction 10; does not resolve it",
    )


def split_operators(
    activations_a: np.ndarray,
    activations_b: np.ndarray,
    operator_ids: Sequence[str],
    *,
    train_operators: Sequence[str] | None = None,
    held_out_fraction: float = 0.25,
    seed: int = 0,
) -> dict[str, Any]:
    """Split rows by operator id into train vs held-out (never by individual item alone)."""
    a = np.asarray(activations_a, dtype=np.float64)
    b = np.asarray(activations_b, dtype=np.float64)
    if len(operator_ids) != a.shape[0] or a.shape[0] != b.shape[0]:
        raise ValueError("activations and operator_ids length must match")
    ops = [str(o) for o in operator_ids]
    unique = sorted(set(ops))
    if len(unique) < 2:
        raise ValueError("need at least two distinct operators for a train/held-out split")
    if train_operators is None:
        rng = np.random.default_rng(seed)
        order = list(unique)
        rng.shuffle(order)
        n_hold = max(1, int(round(len(order) * float(held_out_fraction))))
        n_hold = min(n_hold, len(order) - 1)
        held = set(order[:n_hold])
        train_set = set(order[n_hold:])
    else:
        train_set = {str(o) for o in train_operators}
        held = set(unique) - train_set
        if not train_set or not held:
            raise ValueError("train_operators must leave a non-empty held-out set")
    train_idx = [i for i, o in enumerate(ops) if o in train_set]
    test_idx = [i for i, o in enumerate(ops) if o in held]
    return dict(
        train_operators=sorted(train_set),
        held_out_operators=sorted(held),
        x_train_a=a[train_idx],
        x_train_b=b[train_idx],
        x_test_a=a[test_idx],
        x_test_b=b[test_idx],
    )


def pair_report(
    name_a: str,
    name_b: str,
    activations_a: np.ndarray,
    activations_b: np.ndarray,
    operator_ids: Sequence[str],
    *,
    train_operators: Sequence[str] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """One Direction-10 pair: functional score plus CKA on the same splits."""
    split = split_operators(
        activations_a, activations_b, operator_ids, train_operators=train_operators, seed=seed,
    )
    scores = functional_score(
        split["x_train_a"], split["x_train_b"], split["x_test_a"], split["x_test_b"],
    )
    return dict(
        model_a=name_a,
        model_b=name_b,
        train_operators=split["train_operators"],
        held_out_operators=split["held_out_operators"],
        **scores,
    )


def enumerate_pairs(
    arm_seed_activations: Mapping[tuple[str, int], np.ndarray],
    operator_ids: Sequence[str],
    *,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """All unordered pairs among (arm, seed) keys, plus within-arm seed pairs.

    Keys are ``(data_arm, seed)`` with ``data_arm`` in BIND / SHUF / NEUTRAL.
    """
    keys = sorted(arm_seed_activations.keys(), key=lambda k: (k[0], k[1]))
    for arm, s in keys:
        if arm not in DATA_ARMS:
            raise ValueError(f"unknown data arm {arm!r}; expected one of {DATA_ARMS}")
    reports = []
    for i, ka in enumerate(keys):
        for kb in keys[i + 1 :]:
            reports.append(
                pair_report(
                    f"{ka[0]}-s{ka[1]}",
                    f"{kb[0]}-s{kb[1]}",
                    arm_seed_activations[ka],
                    arm_seed_activations[kb],
                    operator_ids,
                    seed=seed,
                )
            )
    return reports


def dissociation(
    pairs: Sequence[Mapping[str, Any]],
    *,
    high_cka: float = 0.8,
    low_functional: float = 0.3,
    low_cka: float = 0.3,
    high_functional: float = 0.8,
) -> dict[str, Any]:
    """Flag systematic CKA ↔ functional dissociation across pairs (proposed thresholds)."""
    high_cka_low_fn = [
        p for p in pairs
        if float(p.get("cka_test", float("nan"))) >= high_cka
        and float(p.get("functional_cosine", float("nan"))) <= low_functional
    ]
    low_cka_high_fn = [
        p for p in pairs
        if float(p.get("cka_test", float("nan"))) <= low_cka
        and float(p.get("functional_cosine", float("nan"))) >= high_functional
    ]
    return dict(
        n_pairs=len(pairs),
        high_cka_low_functional=len(high_cka_low_fn),
        low_cka_high_functional=len(low_cka_high_fn),
        dissociation_observed=bool(high_cka_low_fn or low_cka_high_fn),
        thresholds=dict(
            high_cka=high_cka, low_functional=low_functional,
            low_cka=low_cka, high_functional=high_functional,
        ),
        note="contributes a falsifiable instance for Direction 10; does not resolve it",
    )


def collect_read_site(
    loaded,
    prompts: Sequence[str],
    *,
    layer: int,
    position: int = -1,
    site: str = "resid",
) -> np.ndarray:
    """Stack read-site activations ``[N, d]`` for ``prompts`` (CPU-friendly; one forward each)."""
    import torch

    from rc.run import hooks

    rows = []
    device = loaded.cfg.device
    for text in prompts:
        ids = loaded.tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        store: dict = {}
        pos = position if position >= 0 else int(ids.shape[1]) + position
        with torch.no_grad(), hooks.capture(loaded, site, [layer], store, [pos]):
            loaded.model(input_ids=ids)
        key = (site, layer)
        if key not in store:
            raise RuntimeError(f"missing capture for {key}")
        vec = store[key][0].detach().float().cpu().numpy()
        rows.append(np.asarray(vec, dtype=np.float64).reshape(-1))
        hooks.assert_no_hooks(loaded.model)
    return np.stack(rows, axis=0)


def cross_model_interchange_accuracy(
    source,
    target,
    prompts: Sequence[str],
    answers: Sequence[str],
    w: np.ndarray,
    *,
    layer: int,
    position: int = -1,
    max_new_tokens: int = 8,
) -> dict[str, Any]:
    """Patch mapped source read-site states into ``target`` and score next-token predictions vs answers.

    Activations are collected on ``source``, mapped by ``W``, then written into ``target`` at the
    same site for a single forward (avoids KV-cache short passes under ``generate``). Grades compare
    the decoded next token against ``answers`` (oracle from program execution, not an LLM judge).
    ``max_new_tokens`` is accepted for API symmetry with generation callers; only the first token
    is scored here.
    """
    import torch

    from rc.run import hooks

    del max_new_tokens  # first-token score only; kept so call sites match generation APIs
    if len(prompts) != len(answers):
        raise ValueError("prompts and answers length must match")
    device = target.cfg.device
    correct = 0
    parsed_n = 0
    for text, answer in zip(prompts, answers, strict=True):
        src_ids = source.tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(source.cfg.device)
        tgt_ids = target.tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
        store: dict = {}
        pos_src = position if position >= 0 else int(src_ids.shape[1]) + position
        pos_tgt = position if position >= 0 else int(tgt_ids.shape[1]) + position
        with torch.no_grad(), hooks.capture(source, "resid", [layer], store, [pos_src]):
            source.model(input_ids=src_ids)
        hooks.assert_no_hooks(source.model)
        h = np.asarray(store[("resid", layer)][0].detach().float().cpu().numpy(), dtype=np.float64).reshape(-1)
        mapped = apply_map(h[None, :], w)[0]
        # hooks.patch_resid expects [P, d] (or [B, P, d]); one read-site position.
        value = torch.tensor(mapped, dtype=torch.float32, device=device).view(1, -1)
        with torch.no_grad(), hooks.patch_resid(target, layer, [pos_tgt], value):
            logits = target.model(input_ids=tgt_ids).logits
        hooks.assert_no_hooks(target.model)
        next_id = int(logits[0, -1].argmax().item())
        token = target.tok.decode([next_id], skip_special_tokens=True).strip()
        if token:
            parsed_n += 1
        gold = str(answer).strip()
        if token == gold or token.startswith(gold) or gold.startswith(token):
            correct += 1
    n = len(prompts)
    return dict(
        n=n,
        parse_rate=parsed_n / n if n else 0.0,
        accuracy=correct / n if n else 0.0,
        layer=layer,
        note="oracle answers from program execution; contributes a falsifiable Direction 10 instance",
    )


def dry_run_cost(
    *,
    n_arms: int = 3,
    seeds_per_arm: int = 5,
    n_operators_train: int = 40,
    n_operators_held: int = 15,
    items_per_operator: int = 4,
    n_pairs: int | None = None,
    sec_per_forward: float = DEFAULT_SEC_PER_FORWARD,
    rupees_per_hour: float = RUPEES_PER_HOUR,
    gst: float = GST,
) -> dict[str, Any]:
    """GPU hours to collect read-site activations for all arm-seed models and score pairwise maps."""
    n_models = n_arms * seeds_per_arm
    n_items = (n_operators_train + n_operators_held) * items_per_operator
    # One forward per item per model to collect activations.
    collect_forwards = n_models * n_items
    if n_pairs is None:
        n_pairs = n_models * (n_models - 1) // 2
    # Optional interchange scoring: one patched generate per held-out item per pair (direction A→B).
    interchange_forwards = n_pairs * n_operators_held * items_per_operator
    total_forwards = collect_forwards + interchange_forwards
    hours = (total_forwards * float(sec_per_forward)) / 3600.0
    before = hours * float(rupees_per_hour)
    with_gst = before * (1.0 + float(gst))
    return dict(
        status="dry-run",
        direction="10",
        n_models=n_models,
        n_pairs=n_pairs,
        n_items=n_items,
        collect_forwards=collect_forwards,
        interchange_forwards=interchange_forwards,
        gpu_hours=hours,
        rupees_before_gst=before,
        rupees_with_gst=with_gst,
        rupees_per_hour=float(rupees_per_hour),
        gst=float(gst),
        gpu="A100-40GB",
        note=(
            "activation collection on train+held-out operators, then mapped interchange on held-out; "
            "CKA is offline from the same activations"
        ),
    )


def format_dry_run(est: Mapping[str, Any]) -> str:
    """Human-readable Direction-10 cost block."""
    return (
        "Direction 10 dry run (funcmap + CKA; no model loaded)\n"
        f"  models            {est['n_models']} ({est['n_pairs']} unordered pairs)\n"
        f"  items             {est['n_items']} "
        f"(collect {est['collect_forwards']} + interchange {est['interchange_forwards']} forwards)\n"
        f"  GPU hours         {est['gpu_hours']:.3f}\n"
        f"  cost              Rs {est['rupees_before_gst']:,.1f} before GST, "
        f"Rs {est['rupees_with_gst']:,.1f} with {est['gst']:.0%} GST\n"
        f"  note              {est['note']}"
    )


def write_report(report: Mapping[str, Any], out: str | Path) -> Path:
    """Write ``funcmap.json`` under ``out``."""
    path = Path(out)
    path.mkdir(parents=True, exist_ok=True)
    target = path / "funcmap.json"

    def _default(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        raise TypeError(type(obj))

    target.write_text(json.dumps(report, indent=2, default=_default) + "\n", encoding="utf-8")
    return target


def analyse(
    arm_seed_activations: Mapping[tuple[str, int], np.ndarray],
    operator_ids: Sequence[str],
    *,
    seed: int = 0,
) -> dict[str, Any]:
    """Full Direction-10 report over arm/seed activation stacks."""
    pairs = enumerate_pairs(arm_seed_activations, operator_ids, seed=seed)
    return dict(
        status="proposed",
        n_models=len(arm_seed_activations),
        pairs=pairs,
        dissociation=dissociation(pairs),
        prereg="prereg/learning_mechanics.md",
        note="contributes a falsifiable instance for Direction 10; does not resolve it",
        config_hint=str(ROOT / "configs" / "campaigns" / "e4_qwen.yaml"),
    )
