"""I4 address vs payload lookbacks (Prakash et al., ICLR 2026).

On E2 binding-labelled triads at a frozen residual site, fit two DAS subspaces:

- **address**: trained so interchanging the subspace transfers *which key is read*
  (donor key identity / binding prediction; payload held).
- **payload**: trained so interchanging transfers the *stored value*
  (same key, donor value / value prediction).

Interchange address alone, payload alone, and both; label each triad's three donor
answers with ``triad_rule``; report address-only vs payload-only vs both rates with
family-bootstrap CIs and random-subspace controls.

Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from rc.analysis import triad_rule
from rc.run.das import DASExample, DASResult

CONDITIONS = ("address", "payload", "both", "random_address", "random_payload", "clean")
DEFAULT_RANK = 4
DEFAULT_LAYER = 3
DEFAULT_POSITION = "pos_read"


@dataclass(frozen=True)
class LookbackTriad:
    """One E2 triad reduced to what I4 needs: prompts, site positions, rival predictions, family."""

    triad_id: str
    family: str
    # Recipient prompt ids and absolute position of the frozen site.
    base_ids: list[int]
    base_pos: int
    # One donor prompt per slot (D1, D2, D3) with aligned site positions.
    donor_ids: tuple[list[int], list[int], list[int]]
    donor_pos: tuple[int, int, int]
    # Rival predictions: each maps to three integers (one per donor).
    predictions: dict[str, tuple[int, int, int]]


def address_examples(triads: Sequence[LookbackTriad]) -> list[DASExample]:
    """DAS examples whose counterfactual target is the **binding** (address / key-identity) answer."""
    out: list[DASExample] = []
    for t in triads:
        preds = t.predictions.get("binding")
        if preds is None:
            continue
        for d_ids, d_pos, target in zip(t.donor_ids, t.donor_pos, preds, strict=True):
            out.append(DASExample(
                base_ids=list(t.base_ids),
                source_ids=list(d_ids),
                base_positions=[int(t.base_pos)],
                source_positions=[int(d_pos)],
                target=int(target),
            ))
    return out


def payload_examples(triads: Sequence[LookbackTriad]) -> list[DASExample]:
    """DAS examples whose counterfactual target is the **value** (payload) answer."""
    out: list[DASExample] = []
    for t in triads:
        preds = t.predictions.get("value")
        if preds is None:
            continue
        for d_ids, d_pos, target in zip(t.donor_ids, t.donor_pos, preds, strict=True):
            out.append(DASExample(
                base_ids=list(t.base_ids),
                source_ids=list(d_ids),
                base_positions=[int(t.base_pos)],
                source_positions=[int(d_pos)],
                target=int(target),
            ))
    return out


def fit_address_payload(
    loaded,
    triads: Sequence[LookbackTriad],
    *,
    layer: int = DEFAULT_LAYER,
    rank: int = DEFAULT_RANK,
    epochs: int = 4,
    lr: float = 5e-2,
    batch_size: int = 8,
    seed: int = 0,
) -> dict[str, DASResult]:
    """Fit address and payload DAS bases at ``layer``."""
    from rc.run import das

    addr = address_examples(triads)
    pay = payload_examples(triads)
    if not addr:
        raise ValueError("no address (binding) DAS examples")
    if not pay:
        raise ValueError("no payload (value) DAS examples")
    return {
        "address": das.fit(loaded, layer, addr, rank=rank, epochs=epochs, lr=lr,
                           batch_size=batch_size, seed=seed),
        "payload": das.fit(loaded, layer, pay, rank=rank, epochs=epochs, lr=lr,
                           batch_size=batch_size, seed=seed + 1),
    }


def _compose_R(R_a, R_b):
    """Stack two orthonormal bases and re-orthonormalise (thin QR) for the 'both' condition."""
    import torch

    stacked = torch.cat([R_a.to(dtype=torch.float32), R_b.to(dtype=torch.float32)], dim=1)
    q, _ = torch.linalg.qr(stacked, mode="reduced")
    return q[:, : R_a.shape[1] + R_b.shape[1]].contiguous()


def _answer_under_patch(loaded, layer: int, R, base_ids: list[int], base_pos: int,
                        source_ids: list[int], source_pos: int, rivals: Mapping[str, int]) -> int | None:
    """Generate under a subspace patch and parse the first integer (or None)."""
    import torch

    from rc.run import das, generate, hooks

    ex = DASExample(base_ids, source_ids, [base_pos], [source_pos], target=0)
    src = das.source_states(loaded, layer, [ex])[0]
    with torch.no_grad(), hooks.patch_subspace(loaded, layer, [base_pos], R, src):
        gen = generate.generate(loaded, base_ids, dict(rivals), max_new_tokens=4)
    return gen.value


def interchange_conditions(
    loaded,
    triads: Sequence[LookbackTriad],
    bases: Mapping[str, DASResult],
    *,
    layer: int | None = None,
    seed: int = 0,
    echo: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Run clean / address / payload / both / random controls; label each with triad_rule."""
    from rc.run import hooks

    layer = int(layer if layer is not None else next(iter(bases.values())).layer)
    R_a = bases["address"].R
    R_p = bases["payload"].R
    R_both = _compose_R(R_a, R_p)
    d_model, rank = int(R_a.shape[0]), int(R_a.shape[1])
    R_rand_a = hooks.random_subspaces(d_model, rank, [seed])[0]
    R_rand_p = hooks.random_subspaces(d_model, rank, [seed + 1])[0]

    rows: list[dict[str, Any]] = []
    for ti, t in enumerate(triads):
        if echo and ti % 10 == 0:
            echo(f"lookback triad {ti + 1}/{len(triads)}")
        preds = {k: list(v) for k, v in t.predictions.items() if k in triad_rule.COMPLETE_LABELS}
        # Rival set for generate labelling: union of predicted integers.
        rival_vals = sorted({int(x) for v in t.predictions.values() for x in v})
        rivals = {f"r{i}": v for i, v in enumerate(rival_vals)}

        condition_R = {
            "clean": None,
            "address": R_a,
            "payload": R_p,
            "both": R_both,
            "random_address": R_rand_a,
            "random_payload": R_rand_p,
        }
        for cond, R in condition_R.items():
            answers: list[int | None] = []
            for d_ids, d_pos in zip(t.donor_ids, t.donor_pos, strict=True):
                if R is None:
                    from rc.run import generate

                    gen = generate.generate(loaded, t.base_ids, rivals, max_new_tokens=4)
                    answers.append(gen.value)
                else:
                    answers.append(_answer_under_patch(
                        loaded, layer, R, t.base_ids, t.base_pos, list(d_ids), int(d_pos), rivals,
                    ))
            label = triad_rule.label_triad(answers, preds)
            rows.append({
                "triad_id": t.triad_id,
                "family": t.family,
                "condition": cond,
                "answers": answers,
                "label": label,
            })
        hooks.assert_no_hooks(loaded.model)
    return rows


def summarise_lookback(
    rows: Sequence[Mapping[str, Any]],
    *,
    n_boot: int = 4000,
    seed: int = 0,
) -> dict[str, Any]:
    """Address-only / payload-only / both binding+value rates with family-bootstrap CIs vs random."""
    from rc.analysis.stats import family_bootstrap

    by_cond: dict[str, list[Mapping[str, Any]]] = {}
    for r in rows:
        by_cond.setdefault(str(r["condition"]), []).append(r)

    def rate(cond: str, pattern: str) -> dict[str, Any]:
        rs = by_cond.get(cond, [])
        if not rs:
            return {"rate": float("nan"), "n": 0, "boot": None}
        y = np.asarray([1.0 if r["label"] == pattern else 0.0 for r in rs], dtype=np.float64)
        fam = [r["family"] for r in rs]
        boot = family_bootstrap(y, fam, n_boot=n_boot, seed=seed, weighting="family")
        return {"rate": float(y.mean()), "n": int(len(y)), "boot": boot}

    def contrast(cond_a: str, cond_b: str, pattern: str) -> dict[str, Any]:
        a = by_cond.get(cond_a, [])
        b = by_cond.get(cond_b, [])
        if not a or len(a) != len(b):
            return {"delta": float("nan"), "boot": None, "n": 0}
        # Pair by triad_id.
        b_by = {r["triad_id"]: r for r in b}
        deltas, fams = [], []
        for r in a:
            o = b_by.get(r["triad_id"])
            if o is None:
                continue
            deltas.append((1.0 if r["label"] == pattern else 0.0) - (1.0 if o["label"] == pattern else 0.0))
            fams.append(r["family"])
        if not deltas:
            return {"delta": float("nan"), "boot": None, "n": 0}
        boot = family_bootstrap(np.asarray(deltas), fams, n_boot=n_boot, seed=seed + 3, weighting="family")
        return {"delta": float(np.mean(deltas)), "boot": boot, "n": len(deltas)}

    conditions: dict[str, Any] = {}
    for cond in CONDITIONS:
        conditions[cond] = {
            "binding": rate(cond, "binding"),
            "value": rate(cond, "value"),
            "instruction": rate(cond, "instruction"),
            "none": rate(cond, "none"),
        }
    contrasts: dict[str, Any] = {
        "address_binding_vs_random": contrast("address", "random_address", "binding"),
        "payload_value_vs_random": contrast("payload", "random_payload", "value"),
        "both_binding_vs_clean": contrast("both", "clean", "binding"),
        "both_value_vs_clean": contrast("both", "clean", "value"),
        "address_vs_payload_binding": contrast("address", "payload", "binding"),
        "payload_vs_address_value": contrast("payload", "address", "value"),
    }
    return {
        "n_triads": len({r["triad_id"] for r in rows}),
        "conditions": conditions,
        "contrasts": contrasts,
    }


def dry_run_cost(
    *,
    n_triads: int = 200,
    n_train: int = 400,
    rank: int = DEFAULT_RANK,
    epochs: int = 8,
    n_params: float = 4.02e9,
    tokens_per_prompt: float = 220.0,
    setup_hours: float = 0.2,
) -> dict[str, Any]:
    """Rough A100-h / rupees for fitting two DAS bases and six interchange conditions."""
    # Fit: ~2 bases × epochs × n_train forward+backward ≈ 4× forward tokens.
    fit_tokens = 2 * epochs * n_train * tokens_per_prompt * 4.0
    # Interchange: 6 conditions × 3 donors × n_triads generate passes (~4 new tokens each).
    gen_tokens = 6 * 3 * n_triads * (tokens_per_prompt + 4.0)
    tokens = fit_tokens + gen_tokens
    flops = 2.0 * n_params * tokens
    peak = 312e12 * 0.35
    hours = setup_hours + flops / peak / 3600.0
    rupees = hours * 84.0
    return {
        "gpu_hours": hours,
        "rupees": rupees,
        "rupees_with_gst": rupees * 1.18,
        "n_triads": n_triads,
        "n_train": n_train,
        "rank": rank,
        "note": f"address+payload DAS rank={rank}; 6 interchange conditions",
    }


def _triple_int(values: Sequence[Any]) -> tuple[int, int, int]:
    xs = [int(x) for x in values]
    if len(xs) != 3:
        raise ValueError(f"expected 3 values, got {len(xs)}")
    return xs[0], xs[1], xs[2]


def triad_from_json(row: Mapping[str, Any]) -> LookbackTriad:
    """Parse one LookbackTriad from a JSON object (lists → tuples)."""
    donor_raw = list(row["donor_ids"])
    if len(donor_raw) != 3:
        raise ValueError("donor_ids must have length 3")
    preds = {str(k): _triple_int(v) for k, v in dict(row["predictions"]).items()}
    return LookbackTriad(
        triad_id=str(row["triad_id"]),
        family=str(row["family"]),
        base_ids=[int(x) for x in row["base_ids"]],
        base_pos=int(row["base_pos"]),
        donor_ids=(
            [int(x) for x in donor_raw[0]],
            [int(x) for x in donor_raw[1]],
            [int(x) for x in donor_raw[2]],
        ),
        donor_pos=_triple_int(row["donor_pos"]),
        predictions=preds,
    )


def lookback_triads_from_fake_items(
    loaded, *, layer_pos: str = "end", prompt_id: str | None = None,
) -> list[LookbackTriad]:
    """CPU-smoke helper: build tiny synthetic lookback triads from ``prompts.FAKE_ITEMS``."""
    del layer_pos  # reserved for named site tags once program_positions is wired
    from rc.run import prompts

    items = list(prompts.FAKE_ITEMS)
    pid = prompt_id or prompts.PROMPT_ID_P1B
    built = [(it, prompts.build(loaded, it, prompt_id=pid).ids) for it in items]
    out: list[LookbackTriad] = []
    # Use item 0 as recipient; next three as donors.
    if len(built) < 4:
        return out
    (_rec, rids) = built[0]
    donors = built[1:4]
    r_pos = len(rids) - 1
    d_ids = (donors[0][1], donors[1][1], donors[2][1])
    d_pos = (len(donors[0][1]) - 1, len(donors[1][1]) - 1, len(donors[2][1]) - 1)
    # Synthetic diagnostic predictions: value = donor currents; binding = shifted; instruction = other.
    value = _triple_int([int(it.rivals["current"]) for it, _ in donors])
    binding = _triple_int([int(it.rivals.get("stale", it.rivals["current"] + 1)) for it, _ in donors])
    instruction = _triple_int([int(it.rivals.get("distractor", it.rivals["current"] + 2)) for it, _ in donors])
    # Ensure diagnostic (three distinct triples).
    if len({value, binding, instruction}) < 3:
        binding = _triple_int([v + 10 for v in value])
        instruction = _triple_int([v + 20 for v in value])
    out.append(LookbackTriad(
        triad_id="fake-lookback-0",
        family="fake",
        base_ids=list(rids),
        base_pos=r_pos,
        donor_ids=d_ids,
        donor_pos=d_pos,
        predictions={"value": value, "binding": binding, "instruction": instruction},
    ))
    return out
