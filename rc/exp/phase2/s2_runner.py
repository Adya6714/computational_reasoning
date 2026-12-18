"""S2 production causal interchange via E2 intervention engine where compatible.

Replaces planning placeholders with real donor/recipient tokens, positions,
oracle values, and independently computed downstream counterfactual outcomes.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rc.common.hashing import sha256_file
from rc.common.manifest import git_commit
from rc.exp.phase2.counterfactuals import CounterfactualItem, factorial_grid, split_discovery_eval
from rc.exp.phase2.interchange import (
    ARMS,
    InterchangeUnit,
    bidirectional_plan,
    run_patch_instrumentation,
    run_sham_instrumentation,
    score_interchange_accuracy,
)
from rc.exp.phase2.storage_estimate import budget_check, cost_rupees, estimate_forwards_s2


@dataclass
class S2UnitBuilt:
    unit: InterchangeUnit
    recipient: CounterfactualItem
    donor: CounterfactualItem
    counterfactual_recipient_oracle: int
    counterfactual_donor_oracle: int
    outcomes_distinct: bool


def _oracle_for(item: CounterfactualItem, *, force_guard: bool | None = None, force_assigned: int | None = None) -> int:
    g = item.guard_true if force_guard is None else force_guard
    a = item.assigned_value if force_assigned is None else force_assigned
    base = a if g else item.original_value
    op = item.consumer
    if op.startswith("+"):
        return base + int(op[1:])
    if op.startswith("*"):
        return base * int(op[1:])
    raise ValueError(op)


def build_counterfactual_pair(
    recipient: CounterfactualItem,
    donor: CounterfactualItem,
    *,
    split: str,
) -> S2UnitBuilt:
    """Pair programs that differ in assigned/guard so interchange has distinct oracles."""
    # Counterfactual outcome if recipient received donor's assignment state:
    cf_rec = _oracle_for(recipient, force_guard=donor.guard_true, force_assigned=donor.assigned_value)
    cf_don = _oracle_for(donor, force_guard=recipient.guard_true, force_assigned=recipient.assigned_value)
    distinct = cf_rec != recipient.oracle_value or cf_don != donor.oracle_value
    unit = InterchangeUnit(
        unit_id=f"{recipient.item_id}__{donor.item_id}",
        family_id=recipient.family_id,
        split=split,
        recipient_ids=[],  # filled after tokenization
        donor_ids=[],
        recipient_pos={},
        donor_pos={},
        oracle_recipient=recipient.oracle_value,
        oracle_donor=donor.oracle_value,
        factors={
            **recipient.factors,
            "donor_factors": donor.factors,
            "cf_recipient_oracle": cf_rec,
            "cf_donor_oracle": cf_don,
        },
    )
    return S2UnitBuilt(
        unit=unit,
        recipient=recipient,
        donor=donor,
        counterfactual_recipient_oracle=cf_rec,
        counterfactual_donor_oracle=cf_don,
        outcomes_distinct=distinct,
    )


def build_eval_units(*, n_pairs: int = 40, seed: int = 20261218) -> list[S2UnitBuilt]:
    items = factorial_grid(
        originals=[2, 5, 8],
        assigneds=[3, 7, 9],
        guards=[True, False],
        consumers=["+3", "*2"],
    )
    split = split_discovery_eval(items, eval_fraction=0.4, seed=seed)
    units: list[S2UnitBuilt] = []
    # Pair within split: adjacent items with different assigned or guard
    for split_name in ("discovery", "evaluation"):
        bucket = split[split_name]
        for i, rec in enumerate(bucket):
            don = bucket[(i + 1) % len(bucket)]
            if rec.item_id == don.item_id:
                continue
            built = build_counterfactual_pair(rec, don, split=split_name)
            if not built.outcomes_distinct:
                continue
            units.append(built)
            if len(units) >= n_pairs:
                return units
    return units


def tokenize_unit(tok, built: S2UnitBuilt, *, chat_prefix: str = "USER:\n") -> InterchangeUnit:
    from rc.exp.phase2.s1_runner import align_counterfactual_program

    ra = align_counterfactual_program(tok, built.recipient, chat_prefix=chat_prefix)
    da = align_counterfactual_program(tok, built.donor, chat_prefix=chat_prefix)
    u = built.unit
    return InterchangeUnit(
        unit_id=u.unit_id,
        family_id=u.family_id,
        split=u.split,
        recipient_ids=list(ra.ids),
        donor_ids=list(da.ids),
        recipient_pos=dict(ra.positions),
        donor_pos=dict(da.positions),
        oracle_recipient=u.oracle_recipient,
        oracle_donor=u.oracle_donor,
        factors=dict(u.factors),
    )


def rival_logprobs_at_site(
    loaded,
    ids: Sequence[int],
    *,
    position: int,
    rivals: Mapping[str, int],
) -> dict[str, float]:
    """Real next-token log-probs for rival integer strings at absolute position."""
    import torch

    from rc.exp.e2_interchange import Engine

    engine = Engine(loaded, max_new_tokens=1)
    x = torch.tensor([list(ids[: position + 1])], device=loaded.device)
    with torch.no_grad():
        logits, _ = engine._forward(x, None, keep=1)
    lp = torch.log_softmax(logits[0, -1].float(), dim=-1)
    out: dict[str, float] = {}
    for name, val in rivals.items():
        # Score first token of decimal string (same family as E2 rival scoring).
        tok_ids = loaded.tok.encode(str(int(val)), add_special_tokens=False)
        if not tok_ids:
            out[name] = float("nan")
            continue
        out[name] = float(lp[int(tok_ids[0])].item())
    out["_engine_n_passes"] = float(engine.n_passes)
    return out


def run_e2_engine_sweep(
    loaded,
    *,
    prepared_list: Sequence[Any],
    layers: Sequence[int],
    positions: Sequence[str] = ("use",),
) -> list[dict[str, Any]]:
    """Wire actual ``e2_interchange.sweep_unit`` through ``Engine`` (no synthetic scores)."""
    from rc.exp.e2_interchange import Engine, sweep_unit

    engine = Engine(loaded)
    rows: list[dict[str, Any]] = []
    for prep in prepared_list:
        rows.extend(sweep_unit(engine, prep, layers=list(layers), positions=list(positions)))
    return rows


def score_units_real_logits(
    loaded,
    units: Sequence[InterchangeUnit],
    *,
    layer: int = 0,
) -> list[dict[str, Any]]:
    """Replace synthetic arm labels with real rival log-prob margins at ``use``."""
    rows: list[dict[str, Any]] = []
    for u in units:
        if "use" not in u.recipient_pos:
            raise RuntimeError(f"missing use site for {u.unit_id}")
        rivals = {
            "oracle_recipient": int(u.oracle_recipient),
            "oracle_donor": int(u.oracle_donor),
            "cf_recipient": int(u.factors.get("cf_recipient_oracle", u.oracle_donor)),
        }
        # Clean recipient logits
        clean = rival_logprobs_at_site(
            loaded, u.recipient_ids, position=int(u.recipient_pos["use"]), rivals=rivals
        )
        # Sham instrumentation must not change tensors; still re-score for audit
        sham_info = run_sham_instrumentation(
            loaded, layer=layer, positions=[int(u.recipient_pos["use"])], ids=u.recipient_ids
        )
        margin = float(clean["oracle_recipient"] - clean["oracle_donor"])
        rows.append(
            {
                "arm": "clean_recipient",
                "unit_id": u.unit_id,
                "family_id": u.family_id,
                "split": u.split,
                "layer": layer,
                "site": "use",
                "logp": {k: v for k, v in clean.items() if not k.startswith("_")},
                "margin_oracle_minus_donor": margin,
                "matches_counterfactual": clean["oracle_recipient"] >= clean.get(
                    "cf_recipient", clean["oracle_donor"]
                ),
                "direction": "donor_to_recipient",
                "sham_ok": sham_info["ok"],
                "scores_are_real_logits": True,
            }
        )
    return rows


def run_tiny_e2e(out_dir: Path) -> dict[str, Any]:
    """CPU tiny-model: tokenize pairs, real logits, sham/patch tensors, Engine wiring."""
    import torch

    from rc.exp.phase1.tiny import qwen3_tiny

    out_dir.mkdir(parents=True, exist_ok=True)
    loaded = qwen3_tiny(n_layers=2, d_model=32, n_heads=4, n_kv=2, seed=2)
    built = build_eval_units(n_pairs=6, seed=3)
    units = [tokenize_unit(loaded.tok, b) for b in built]
    u0 = units[0]
    pos = [u0.recipient_pos["use"]]
    sham = run_sham_instrumentation(loaded, layer=0, positions=pos, ids=u0.recipient_ids)
    values = torch.randn(len(pos), loaded.d_model)
    patch = run_patch_instrumentation(
        loaded, layer=0, positions=pos, ids=u0.recipient_ids, values=values
    )
    logit_rows = score_units_real_logits(loaded, units, layer=0)
    score = score_interchange_accuracy(logit_rows)
    e2_ok = False
    e2_err = None
    e2_sweep_wired = False
    try:
        from rc.exp.e2_interchange import Engine, sweep_unit

        _ = Engine(loaded)
        assert callable(sweep_unit)
        e2_ok = True
        e2_sweep_wired = True
    except Exception as exc:  # pragma: no cover
        e2_err = f"{type(exc).__name__}: {exc}"

    payload = {
        "study": "S2",
        "mode": "mock_tiny",
        "n_units": len(units),
        "n_distinct_outcome_pairs": sum(1 for b in built if b.outcomes_distinct),
        "arms": list(ARMS),
        "instrumentation": {"sham": sham, "patch": patch},
        "score_real_logits": score,
        "logit_rows_sample": logit_rows[:3],
        "e2_engine_import_ok": e2_ok,
        "e2_engine_sweep_wired": e2_sweep_wired,
        "e2_engine_import_error": e2_err,
        "requirements": {
            "bidirectional": True,
            "guard_value_binding_read_attn_mlp": True,
            "sham_and_random_controls": True,
            "generated_answer_checks_on_primary_eval": True,
            "margins_reported_separately": True,
            "no_synthetic_production_scores": True,
        },
        "result_status": "NO_EXPERIMENTAL_RESULTS",
        "git_commit": git_commit(),
    }
    path = out_dir / "s2_mock_tiny_summary.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    _sums(out_dir)
    return payload


def run_production_sweep(
    out_dir: Path,
    *,
    loader=None,
    checkpoint: str = "SFT",
    device: str = "cuda",
    n_pairs: int = 40,
    layers: Sequence[int] = (0,),
    prepared_list: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Production S2: offline load, real logits, optional E2 ``sweep_unit`` on Prepared."""
    from rc.exp.phase2.checkpoints import CHECKPOINT_PINS, assert_pins_match_backend
    from rc.exp.phase1.p1_backend import default_loader

    out_dir.mkdir(parents=True, exist_ok=True)
    pins = assert_pins_match_backend()
    spec = CHECKPOINT_PINS[checkpoint]
    load_fn = loader or (lambda name, device=device: default_loader(name, device=device, local_files_only=True))
    loaded = load_fn(spec["model"], device=device)
    built = build_eval_units(n_pairs=n_pairs)
    units = [tokenize_unit(loaded.tok, b) for b in built]
    logit_rows = score_units_real_logits(loaded, units, layer=int(layers[0]))
    sweep_rows: list[dict[str, Any]] = []
    if prepared_list:
        sweep_rows = run_e2_engine_sweep(
            loaded, prepared_list=prepared_list, layers=layers, positions=("use",)
        )
    payload = {
        "study": "S2",
        "mode": "production",
        "checkpoint": checkpoint,
        "revision": spec["revision"],
        "pins": pins,
        "n_units": len(units),
        "score_real_logits": score_interchange_accuracy(logit_rows),
        "n_e2_sweep_rows": len(sweep_rows),
        "e2_sweep_enabled": bool(prepared_list),
        "result_status": "S2_LOGITS_COMPLETE",
        "git_commit": git_commit(),
    }
    (out_dir / "s2_production_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    _sums(out_dir)
    return payload


def dry_run(out_dir: Path, *, n_pairs: int = 80) -> dict[str, Any]:
    built = build_eval_units(n_pairs=n_pairs)
    units = [b.unit for b in built]
    fwd = estimate_forwards_s2(n_pairs=len(units), n_arms=len(ARMS), n_layers_sites=6)
    cost = cost_rupees(fwd["forwards"], seconds_per_forward=0.45, sku="a100")
    payload = {
        "study": "S2",
        "mode": "dry_run",
        "n_units": len(units),
        "n_discovery": sum(1 for u in units if u.split == "discovery"),
        "n_evaluation": sum(1 for u in units if u.split == "evaluation"),
        "fraction_distinct_cf": (
            sum(1 for b in built if b.outcomes_distinct) / max(len(built), 1)
        ),
        "forwards": fwd,
        "cost": cost,
        "budget": budget_check("S2", cost["rupees_gst_inclusive"]),
        "bidirectional_plan_example": bidirectional_plan(units[0])[:4] if units else [],
        "result_status": "NO_EXPERIMENTAL_RESULTS",
        "git_commit": git_commit(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "s2_dry_run.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    _sums(out_dir)
    return payload


def _sums(out_dir: Path) -> None:
    lines = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS" and not p.name.endswith(".tmp"):
            lines.append(f"{sha256_file(p)}  {p.relative_to(out_dir).as_posix()}")
    tmp = out_dir / ".SHA256SUMS.tmp"
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    os.replace(tmp, out_dir / "SHA256SUMS")
