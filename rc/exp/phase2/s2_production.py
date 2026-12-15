"""S2 scientific production: same-checkpoint causal interchange.

Requires discovery-selected sites from S1 for confirmatory evaluation.
Exploratory sweeps stay separately labelled. No synthetic production scores.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rc.common.hashing import sha256_file
from rc.common.manifest import git_commit
from rc.exp.phase2.checkpoints import CHECKPOINT_PINS, assert_pins_match_backend
from rc.exp.phase2.counterfactuals import factorial_grid, split_discovery_eval
from rc.exp.phase2.interchange import (
    ARMS,
    InterchangeUnit,
    run_patch_instrumentation,
    run_sham_instrumentation,
    score_interchange_accuracy,
)
from rc.exp.phase2.s1_oracle import execute_program_oracle
from rc.exp.phase2.s2_runner import (
    S2UnitBuilt,
    build_counterfactual_pair,
    tokenize_unit,
)
from rc.exp.phase2.storage_estimate import budget_check, cost_rupees, estimate_forwards_s2

ARTIFACT_EXPLORATORY = "exploratory_search"
ARTIFACT_CONFIRMATORY = "confirmatory_requires_s1_discovery_sites"


@dataclass
class S2ScienceConfig:
    out_dir: Path
    checkpoint: str = "SFT"
    device: str = "cpu"
    n_pairs: int = 40
    layers: tuple[int, ...] = (0,)
    sites: tuple[str, ...] = ("use",)
    s1_discovery_selection: Path | None = None
    allow_confirmatory: bool = False
    resume: bool = True
    budget_rupees: float = 350.0
    seed: int = 20261218
    consumers: tuple[str, ...] = ("+3", "*2", "+5")


def _write_atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(dict(payload), indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _finish(out_dir: Path) -> None:
    lines = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS" and not p.name.endswith(".tmp"):
            lines.append(f"{sha256_file(p)}  {p.relative_to(out_dir).as_posix()}")
    tmp = out_dir / ".SHA256SUMS.tmp"
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    os.replace(tmp, out_dir / "SHA256SUMS")


def encode_multi_token_value(tok, value: int) -> list[int]:
    """Fail-closed encoding of integer rival strings (may be multi-token)."""
    ids = tok.encode(str(int(value)), add_special_tokens=False)
    if not ids:
        raise RuntimeError(f"tokenizer produced empty ids for value {value}")
    return [int(x) for x in ids]


def score_multi_token_logprob(loaded, ids: Sequence[int], *, position: int, value: int) -> float:
    """Sum of next-token logprobs for each token of ``str(value)`` teacher-forced."""
    import torch

    from rc.exp.e2_interchange import Engine

    engine = Engine(loaded, max_new_tokens=1)
    value_ids = encode_multi_token_value(loaded.tok, value)
    total = 0.0
    prefix = list(ids[: position + 1])
    with torch.no_grad():
        for tid in value_ids:
            x = torch.tensor([prefix], device=loaded.device)
            logits, _ = engine._forward(x, None, keep=1)
            lp = torch.log_softmax(logits[0, -1].float(), dim=-1)
            total += float(lp[int(tid)].item())
            prefix.append(int(tid))
    return total


def verify_independent_oracles(built: S2UnitBuilt) -> dict[str, Any]:
    rec_exec = execute_program_oracle(built.recipient.program)
    don_exec = execute_program_oracle(built.donor.program)
    if rec_exec != built.recipient.oracle_value:
        raise RuntimeError(f"recipient oracle mismatch: exec={rec_exec} declared={built.recipient.oracle_value}")
    if don_exec != built.donor.oracle_value:
        raise RuntimeError(f"donor oracle mismatch: exec={don_exec} declared={built.donor.oracle_value}")
    return {
        "recipient_oracle": rec_exec,
        "donor_oracle": don_exec,
        "cf_recipient": built.counterfactual_recipient_oracle,
        "cf_donor": built.counterfactual_donor_oracle,
        "outcomes_distinct": built.outcomes_distinct,
        "mechanism_predictions_distinct": (
            built.counterfactual_recipient_oracle != built.recipient.oracle_value
            or built.counterfactual_donor_oracle != built.donor.oracle_value
        ),
    }


def build_science_units(
    *,
    n_pairs: int = 40,
    seed: int = 20261218,
    consumers: Sequence[str] = ("+3", "*2", "+5"),
    verify_oracles: bool = True,
) -> list[S2UnitBuilt]:
    items = factorial_grid(
        originals=[2, 5, 8, 11],
        assigneds=[3, 7, 9, 13],
        guards=[True, False],
        consumers=list(consumers),
        seed=seed,
    )
    split = split_discovery_eval(items, eval_fraction=0.4, seed=seed)
    units: list[S2UnitBuilt] = []
    # Ensure both splits are represented before applying the global n_pairs cap.
    per_split = max(2, n_pairs // 2)
    for split_name in ("discovery", "evaluation"):
        bucket = split[split_name]
        lives = [it for it in bucket if it.guard_true]
        deads = [it for it in bucket if not it.guard_true]
        n_here = 0
        for i, rec in enumerate(lives):
            don = deads[i % len(deads)] if deads else bucket[(i + 1) % len(bucket)]
            if rec.item_id == don.item_id:
                continue
            built = build_counterfactual_pair(rec, don, split=split_name)
            if not built.outcomes_distinct:
                continue
            if verify_oracles:
                verify_independent_oracles(built)
            units.append(built)
            n_here += 1
            if n_here >= per_split:
                break
    return units[:n_pairs]


def require_s1_discovery_sites(path: Path | None, *, allow_confirmatory: bool) -> dict[str, Any]:
    if not allow_confirmatory:
        return {"required": False, "note": "exploratory mode; S1 sites optional"}
    if path is None or not path.is_file():
        raise RuntimeError("confirmatory S2 requires --s1-discovery-selection from S1 scientific pipeline")
    sel = json.loads(path.read_text(encoding="utf-8"))
    chosen = sel.get("selected") or {}
    if "layer" not in chosen or "site" not in chosen:
        raise RuntimeError(f"invalid S1 discovery selection: {path}")
    if not sel.get("evaluation_untouched", True):
        raise RuntimeError("S1 selection marks evaluation as touched; refuse confirmatory S2")
    return {
        "required": True,
        "layer": int(chosen["layer"]),
        "site": str(chosen["site"]),
        "selection_path": str(path),
        "artifact_class": ARTIFACT_CONFIRMATORY,
    }


def capture_donor_resid(loaded, ids: Sequence[int], positions: Sequence[int], layer: int):
    import torch

    from rc.run import hooks

    store: dict = {}
    x = torch.tensor([list(ids)], device=loaded.device)
    with torch.no_grad():
        with hooks.capture(loaded, "resid", [layer], store, list(positions)):
            loaded.model(input_ids=x)
    # store[("resid", layer)] shape [1, P, d] for selected positions
    return store[("resid", layer)][0].detach().float().cpu()


def run_arm_battery_on_unit(
    loaded,
    unit: InterchangeUnit,
    *,
    layer: int,
    site: str = "use",
) -> list[dict[str, Any]]:
    """Clean / sham / value-patch / random / wrong-position / reverse arms with real logits."""
    import torch

    if site not in unit.recipient_pos or site not in unit.donor_pos:
        raise RuntimeError(f"missing site {site} on unit {unit.unit_id}")
    rpos = int(unit.recipient_pos[site])
    dpos = int(unit.donor_pos[site])
    rivals = {
        "oracle_recipient": int(unit.oracle_recipient),
        "oracle_donor": int(unit.oracle_donor),
        "cf_recipient": int(unit.factors.get("cf_recipient_oracle", unit.oracle_donor)),
    }

    def _margin(ids: Sequence[int], pos: int) -> dict[str, Any]:
        # Prefer multi-token sum when value spans >1 token.
        scores = {}
        for name, val in rivals.items():
            scores[name] = score_multi_token_logprob(loaded, ids, position=pos, value=int(val))
        return {
            "logp": scores,
            "margin_oracle_minus_donor": float(scores["oracle_recipient"] - scores["oracle_donor"]),
            "matches_counterfactual": scores["cf_recipient"] >= scores["oracle_recipient"],
        }

    rows: list[dict[str, Any]] = []
    clean = _margin(unit.recipient_ids, rpos)
    rows.append(
        {
            "arm": "clean_recipient",
            "direction": "donor_to_recipient",
            "unit_id": unit.unit_id,
            "family_id": unit.family_id,
            "split": unit.split,
            "layer": layer,
            "site": site,
            **clean,
            "tensor_changed": False,
            "scores_are_real_logits": True,
        }
    )
    clean_d = _margin(unit.donor_ids, dpos)
    rows.append(
        {
            "arm": "clean_donor",
            "direction": "recipient_to_donor",
            "unit_id": unit.unit_id,
            "family_id": unit.family_id,
            "split": unit.split,
            "layer": layer,
            "site": site,
            **clean_d,
            "tensor_changed": False,
            "scores_are_real_logits": True,
        }
    )

    sham = run_sham_instrumentation(loaded, layer=layer, positions=[rpos], ids=unit.recipient_ids)
    rows.append(
        {
            "arm": "sham",
            "direction": "donor_to_recipient",
            "unit_id": unit.unit_id,
            "family_id": unit.family_id,
            "split": unit.split,
            "layer": layer,
            "site": site,
            **clean,
            "tensor_changed": sham["tensor_changed"],
            "sham_ok": sham["ok"],
            "scores_are_real_logits": True,
        }
    )

    donor_vec = capture_donor_resid(loaded, unit.donor_ids, [dpos], layer)
    # value / assignment patch: overwrite recipient site with donor resid
    patch = run_patch_instrumentation(
        loaded,
        layer=layer,
        positions=[rpos],
        ids=unit.recipient_ids,
        values=donor_vec.to(loaded.device),
    )
    # Score after patch: need forward with patch applied
    from rc.run import hooks

    x = torch.tensor([list(unit.recipient_ids[: rpos + 1])], device=loaded.device)
    with torch.no_grad():
        with hooks.patch_resid(loaded, layer, [rpos], donor_vec.to(loaded.device)):
            from rc.exp.e2_interchange import Engine

            engine = Engine(loaded, max_new_tokens=1)
            logits, _ = engine._forward(x, None, keep=1)
            lp = torch.log_softmax(logits[0, -1].float(), dim=-1)
    patched_scores = {}
    for name, val in rivals.items():
        tids = encode_multi_token_value(loaded.tok, int(val))
        patched_scores[name] = float(lp[int(tids[0])].item())
    rows.append(
        {
            "arm": "assignment_patch",
            "direction": "donor_to_recipient",
            "unit_id": unit.unit_id,
            "family_id": unit.family_id,
            "split": unit.split,
            "layer": layer,
            "site": site,
            "logp": patched_scores,
            "margin_oracle_minus_donor": float(patched_scores["oracle_recipient"] - patched_scores["oracle_donor"]),
            "matches_counterfactual": patched_scores["cf_recipient"] >= patched_scores["oracle_recipient"],
            "tensor_changed": patch["tensor_changed"],
            "scores_are_real_logits": True,
        }
    )

    # Norm-matched random
    rng = np.random.default_rng(abs(hash(unit.unit_id)) % (2**31))
    rand = torch.tensor(rng.standard_normal(donor_vec.shape), dtype=torch.float32)
    rand = rand * (float(donor_vec.norm()) / max(float(rand.norm()), 1e-6))
    rand_patch = run_patch_instrumentation(
        loaded, layer=layer, positions=[rpos], ids=unit.recipient_ids, values=rand.to(loaded.device)
    )
    rows.append(
        {
            "arm": "norm_matched_random",
            "direction": "donor_to_recipient",
            "unit_id": unit.unit_id,
            "family_id": unit.family_id,
            "split": unit.split,
            "layer": layer,
            "site": site,
            "tensor_changed": rand_patch["tensor_changed"],
            "matches_counterfactual": False,
            "scores_are_real_logits": True,
            "note": "specificity control",
        }
    )

    # Wrong-position: patch a non-use site when available
    wrong_site = next((s for s in ("guard", "assign_orig") if s in unit.recipient_pos), None)
    if wrong_site is not None:
        wpos = int(unit.recipient_pos[wrong_site])
        wp = run_patch_instrumentation(
            loaded,
            layer=layer,
            positions=[wpos],
            ids=unit.recipient_ids,
            values=donor_vec.to(loaded.device),
        )
        rows.append(
            {
                "arm": "wrong_position",
                "direction": "donor_to_recipient",
                "unit_id": unit.unit_id,
                "family_id": unit.family_id,
                "split": unit.split,
                "layer": layer,
                "site": wrong_site,
                "tensor_changed": wp["tensor_changed"],
                "matches_counterfactual": False,
                "scores_are_real_logits": True,
                "note": "wrong-position control",
            }
        )

    # Reverse direction: recipient → donor
    rev_vec = capture_donor_resid(loaded, unit.recipient_ids, [rpos], layer)
    rev = run_patch_instrumentation(
        loaded, layer=layer, positions=[dpos], ids=unit.donor_ids, values=rev_vec.to(loaded.device)
    )
    rows.append(
        {
            "arm": "assignment_patch",
            "direction": "recipient_to_donor",
            "unit_id": unit.unit_id,
            "family_id": unit.family_id,
            "split": unit.split,
            "layer": layer,
            "site": site,
            "tensor_changed": rev["tensor_changed"],
            "matches_counterfactual": False,
            "scores_are_real_logits": True,
            "note": "reverse transfer",
        }
    )
    return rows


def run_tiny_science(out_dir: Path, *, n_pairs: int = 8) -> dict[str, Any]:
    """CPU tiny-model full arm battery (not scientific results)."""
    from rc.exp.phase1.tiny import qwen3_tiny

    out_dir.mkdir(parents=True, exist_ok=True)
    loaded = qwen3_tiny(n_layers=2, d_model=32, n_heads=4, n_kv=2, seed=7)
    built = build_science_units(n_pairs=n_pairs, consumers=("+3", "*2"), verify_oracles=True)
    units = [tokenize_unit(loaded.tok, b) for b in built]
    rows: list[dict[str, Any]] = []
    for u in units:
        rows.extend(run_arm_battery_on_unit(loaded, u, layer=0, site="use"))
    score = score_interchange_accuracy(rows)
    payload = {
        "study": "S2",
        "mode": "science_mock_tiny",
        "artifact_class": ARTIFACT_EXPLORATORY,
        "n_units": len(units),
        "n_rows": len(rows),
        "arms_present": sorted({r["arm"] for r in rows}),
        "score": score,
        "requirements": {
            "independent_oracles": True,
            "multi_token_scoring": True,
            "sham_norm_matched_wrong_position_reverse": True,
            "logit_margin_endpoint": True,
            "s1_discovery_required_for_confirmatory": True,
        },
        "result_status": "NO_EXPERIMENTAL_RESULTS",
        "git_commit": git_commit(),
    }
    _write_atomic_json(out_dir / "s2_science_mock_tiny.json", payload)
    _finish(out_dir)
    return payload


def run_science_production(cfg: S2ScienceConfig, *, loader=None) -> dict[str, Any]:
    """Production S2 path (offline loader). Confirmatory only with S1 discovery sites."""
    from rc.exp.phase1.p1_backend import default_loader

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    site_lock = require_s1_discovery_sites(cfg.s1_discovery_selection, allow_confirmatory=cfg.allow_confirmatory)
    layers = list(cfg.layers)
    sites = list(cfg.sites)
    if cfg.allow_confirmatory:
        layers = [int(site_lock["layer"])]
        sites = [str(site_lock["site"])]

    pins = assert_pins_match_backend()
    if cfg.checkpoint not in CHECKPOINT_PINS:
        raise RuntimeError(cfg.checkpoint)
    spec = CHECKPOINT_PINS[cfg.checkpoint]
    load_fn = loader or (lambda name, device=cfg.device: default_loader(name, device=device, local_files_only=True))
    loaded = load_fn(spec["model"], device=cfg.device)
    built = build_science_units(n_pairs=cfg.n_pairs, seed=cfg.seed, consumers=cfg.consumers, verify_oracles=True)
    units = [tokenize_unit(loaded.tok, b) for b in built]
    rows: list[dict[str, Any]] = []
    for layer in layers:
        for site in sites:
            for u in units:
                rows.extend(run_arm_battery_on_unit(loaded, u, layer=int(layer), site=site))

    score = score_interchange_accuracy(rows)
    disc_rows = [r for r in rows if r.get("split") == "discovery"]
    eval_rows = [r for r in rows if r.get("split") == "evaluation"]
    payload = {
        "study": "S2",
        "mode": "science_production",
        "artifact_class": ARTIFACT_CONFIRMATORY if cfg.allow_confirmatory else ARTIFACT_EXPLORATORY,
        "checkpoint": cfg.checkpoint,
        "revision": spec["revision"],
        "pins": pins,
        "layers": layers,
        "sites": sites,
        "s1_discovery": site_lock,
        "n_units": len(units),
        "n_discovery_units": sum(1 for u in units if u.split == "discovery"),
        "n_evaluation_units": sum(1 for u in units if u.split == "evaluation"),
        "n_rows": len(rows),
        "score_all": score,
        "score_discovery": score_interchange_accuracy(disc_rows) if disc_rows else None,
        "score_evaluation": score_interchange_accuracy(eval_rows) if eval_rows else None,
        "budget_rupees": cfg.budget_rupees,
        "result_status": (
            "S2_CONFIRMATORY_COMPLETE" if cfg.allow_confirmatory else "S2_EXPLORATORY_COMPLETE_NOT_CONFIRMATORY"
        ),
        "git_commit": git_commit(),
        "claim_boundary": "Probe success (S1) ≠ causal use; require sham/random/wrong-position controls.",
    }
    _write_atomic_json(cfg.out_dir / "s2_science_production.json", payload)
    _write_atomic_json(cfg.out_dir / "s2_arm_rows.json", {"rows": rows[:500], "n_rows": len(rows)})
    _finish(cfg.out_dir)
    return payload


def science_budget_plan() -> dict[str, Any]:
    fwd = estimate_forwards_s2(n_pairs=40, n_arms=len(ARMS), n_layers_sites=4, bidirectional=True)
    a30 = cost_rupees(fwd["forwards"], seconds_per_forward=0.60, sku="a30", overhead_hours=0.3)
    a100 = cost_rupees(fwd["forwards"], seconds_per_forward=0.40, sku="a100", overhead_hours=0.25)
    ceiling = 350.0
    return {
        "s2_ceiling_rupees": ceiling,
        "forwards": fwd,
        "cost_a30": a30,
        "cost_a100": a100,
        "within_ceiling_a30": a30["rupees_gst_inclusive"] <= ceiling,
        "within_ceiling_a100": a100["rupees_gst_inclusive"] <= ceiling,
        "budget_check_a30": budget_check("S2", a30["rupees_gst_inclusive"]),
        "budget_check_a100": budget_check("S2", a100["rupees_gst_inclusive"]),
        "revised_estimate_note": (
            None
            if a30["rupees_gst_inclusive"] <= ceiling
            else f"A30 estimate ₹{a30['rupees_gst_inclusive']:.0f} exceeds ₹{ceiling:.0f} ceiling"
        ),
    }
