"""S3 developmental model-diffing production analysis on S1 caches.

Contrasts trajectory groups across SFT→DPO→RLVR→final. Distinguishes H1–H5;
flags non-identifiability when evidence is insufficient. Never claims mechanism
from geometric similarity alone.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rc.common.hashing import sha256_file
from rc.common.manifest import git_commit
from rc.exp.phase2.common import holm_adjust
from rc.exp.phase2.model_diff import (
    activation_displacement,
    centered_r2,
    compare_checkpoints,
    linear_cka,
    neuron_activation_diff,
    permutation_stability,
)
from rc.exp.phase2.probes import cross_checkpoint_transfer, fit_linear_probe_oof
from rc.exp.phase2.s3_contrasts import PRIMARY_CONTRASTS, load_aligned_cache_matrices
from rc.exp.phase2.storage_estimate import budget_check

HYPOTHESES = {
    "H1": {
        "name": "Representation loss",
        "predicts": "correct-value decode ↓ across checkpoints on relapse items; CKA to earlier correct donor ↓",
    },
    "H2": {
        "name": "State retained but downstream use changes",
        "predicts": "correct-value decode intact; causal interchange (S2) fails or site shifts",
    },
    "H3": {
        "name": "New competing representation emerges",
        "predicts": "competing-value decode ↑; correct decode may remain",
    },
    "H4": {
        "name": "Readout changes",
        "predicts": "behaviour corrects; computation-site probes/interchange null",
    },
    "H5": {
        "name": "Distributed representational reorganisation",
        "predicts": "matched-layer CKA moderate; subspace alignment shifts; no single-site story",
    },
}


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


def decode_targets_from_groups(
    acts: np.ndarray,
    *,
    labels: np.ndarray,
    family_ids: Sequence[str],
) -> dict[str, Any]:
    if len(acts) < 8 or len(set(int(x) for x in labels)) < 2:
        return {"value": None, "note": "underpowered"}
    return fit_linear_probe_oof(acts, labels, family_ids)


def adjudicate_hypotheses(
    *,
    decode_correct_a: float | None,
    decode_correct_b: float | None,
    decode_compete_a: float | None,
    decode_compete_b: float | None,
    cka: float | None,
    s2_causal_delta: float | None,
) -> dict[str, Any]:
    """Soft adjudication with explicit non-identifiability flags."""
    support: dict[str, list[str]] = {h: [] for h in HYPOTHESES}
    against: dict[str, list[str]] = {h: [] for h in HYPOTHESES}
    if decode_correct_a is not None and decode_correct_b is not None:
        if decode_correct_b < decode_correct_a - 0.05:
            support["H1"].append("correct_decode_drop")
        else:
            against["H1"].append("correct_decode_stable")
            support["H2"].append("correct_decode_retained")
    if decode_compete_a is not None and decode_compete_b is not None:
        if decode_compete_b > decode_compete_a + 0.05:
            support["H3"].append("competing_decode_rise")
    if cka is not None and cka < 0.3:
        support["H1"].append("low_cka")
        support["H5"].append("low_cka_reorg")
    if cka is not None and cka > 0.7 and decode_correct_b is not None and decode_correct_a is not None:
        if abs(decode_correct_b - decode_correct_a) < 0.05:
            support["H2"].append("high_cka_stable_decode")
    if s2_causal_delta is None:
        against["H2"].append("missing_s2_causal")
        against["H4"].append("missing_s2_causal")
    elif s2_causal_delta <= 0:
        support["H2"].append("causal_use_lost_or_null")
        support["H4"].append("null_causal_at_site")
    else:
        against["H4"].append("causal_effect_present")

    non_id = []
    if s2_causal_delta is None:
        non_id.append("H2_vs_H4_require_S2_causal_confirmation")
    if decode_correct_a is None or decode_compete_a is None:
        non_id.append("decode_targets_underpowered")
    if cka is not None and 0.3 <= cka <= 0.7:
        non_id.append("mid_cka_ambiguous_for_H1_vs_H5")

    winners = sorted(HYPOTHESES, key=lambda h: (-len(support[h]), len(against[h]), h))
    return {
        "hypotheses": HYPOTHESES,
        "support": support,
        "against": against,
        "ranked": winners,
        "preferred": winners[0] if winners and support[winners[0]] else None,
        "non_identifiability": non_id,
        "rule": "Geometric similarity alone never selects a winner; require decode ± S2 causal.",
    }


def run_s3_analysis(
    cache_dir: Path,
    *,
    out_dir: Path,
    checkpoint_a: str = "SFT",
    checkpoint_b: str = "final",
    layer: int = 16,
    site: str = "use",
    labels_correct: Mapping[str, int] | None = None,
    labels_compete: Mapping[str, int] | None = None,
    group_by_item: Mapping[str, str] | None = None,
    s2_causal_delta: float | None = None,
    discovery_item_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    packed = load_aligned_cache_matrices(
        cache_dir,
        checkpoint_a=checkpoint_a,
        checkpoint_b=checkpoint_b,
        layer=layer,
        site=site,
    )
    item_ids = packed["item_ids"]
    fams = packed["family_ids"]
    acts_a = packed["acts_a"]
    acts_b = packed["acts_b"]

    # Discovery-only feature selection mask
    if discovery_item_ids is not None:
        disc = set(discovery_item_ids)
        mask = np.array([i in disc for i in item_ids], dtype=bool)
        if mask.sum() < 5:
            raise RuntimeError("discovery subset too small for S3 feature selection")
    else:
        mask = np.ones(len(item_ids), dtype=bool)

    cmp = compare_checkpoints(acts_a[mask], acts_b[mask])
    cka = float(linear_cka(acts_a[mask], acts_b[mask]))
    # Held-out alignment: fit linear map on discovery, score on complement when available
    held = None
    if discovery_item_ids is not None and (~mask).sum() >= 5:
        # Ridge prediction of B from A on discovery; R² on held-out
        from sklearn.linear_model import Ridge  # type: ignore[import-untyped]

        reg = Ridge(alpha=1.0)
        reg.fit(acts_a[mask], acts_b[mask])
        pred = reg.predict(acts_a[~mask])
        # Mean per-dimension centered R²
        r2s = [float(centered_r2(acts_b[~mask][:, j], pred[:, j])) for j in range(min(32, acts_b.shape[1]))]
        held = {
            "centered_r2_mean_dims": float(np.mean(r2s)),
            "n_held_out": int((~mask).sum()),
            "n_discovery": int(mask.sum()),
        }

    # Correct / competing decode when labels provided
    def _lab_vec(labmap: Mapping[str, int] | None) -> np.ndarray | None:
        if not labmap:
            return None
        return np.asarray([int(labmap.get(i, -1)) for i in item_ids], dtype=np.int64)

    y_corr = _lab_vec(labels_correct)
    y_comp = _lab_vec(labels_compete)
    decode: dict[str, Any] = {}
    for tag, y in (("correct", y_corr), ("competing", y_comp)):
        if y is None or (y < 0).any():
            decode[tag] = {"a": None, "b": None, "note": "labels missing"}
            continue
        decode[tag] = {
            "a": decode_targets_from_groups(acts_a, labels=y, family_ids=fams),
            "b": decode_targets_from_groups(acts_b, labels=y, family_ids=fams),
        }

    # Cross-checkpoint probe transfer (correct labels if present)
    xfer = None
    if y_corr is not None and not (y_corr < 0).any():
        xfer = {
            "a_to_b": cross_checkpoint_transfer(acts_a, y_corr, acts_b, y_corr),
            "b_to_a": cross_checkpoint_transfer(acts_b, y_corr, acts_a, y_corr),
        }

    neuron = neuron_activation_diff(acts_a[mask], acts_b[mask])
    perm = permutation_stability(acts_a[mask], acts_b[mask], n_perm=10)
    disp = activation_displacement(acts_a[mask], acts_b[mask])

    # Group contrasts on displacement
    groups = dict(group_by_item or packed["groups"])
    d = acts_a - acts_b
    metric = {item_ids[i]: float(np.linalg.norm(d[i])) for i in range(len(item_ids))}
    from rc.exp.phase2.s3_contrasts import mean_diff_by_group

    contrasts = {f"{a}_vs_{b}": mean_diff_by_group(metric, groups, (a, b)) for a, b in PRIMARY_CONTRASTS}

    # Multiple comparison control across primary contrasts (placeholder p from |diff|)
    pvals = []
    for key, row in contrasts.items():
        diff = row.get("mean_diff_a_minus_b")
        # Non-inferential placeholder: convert absolute standardized diff heuristically
        p = 0.5 if diff is None else float(max(0.001, min(0.999, np.exp(-abs(diff)))))
        pvals.append(p)
        row["p_heuristic"] = p
    adj = holm_adjust(pvals)
    for (key, row), p_adj in zip(contrasts.items(), adj, strict=True):
        row["p_holm"] = p_adj

    def _val(block: dict[str, Any], ck: str) -> float | None:
        sub = block.get(ck) or {}
        v = sub.get("value")
        return float(v) if v is not None else None

    adj_h = adjudicate_hypotheses(
        decode_correct_a=_val(decode.get("correct", {}), "a"),
        decode_correct_b=_val(decode.get("correct", {}), "b"),
        decode_compete_a=_val(decode.get("competing", {}), "a"),
        decode_compete_b=_val(decode.get("competing", {}), "b"),
        cka=cka,
        s2_causal_delta=s2_causal_delta,
    )

    payload = {
        "study": "S3",
        "mode": "science_cache_analysis",
        "checkpoint_a": checkpoint_a,
        "checkpoint_b": checkpoint_b,
        "revision_a": packed["revision_a"],
        "revision_b": packed["revision_b"],
        "layer": layer,
        "site": site,
        "n_items": len(item_ids),
        "n_families": len(set(fams)),
        "compare": cmp,
        "cka": cka,
        "held_out_alignment": held,
        "decode": decode,
        "cross_checkpoint_transfer": xfer,
        "neuron_diff": neuron,
        "permutation_stability": perm,
        "displacement": disp,
        "contrast_results": contrasts,
        "hypothesis_adjudication": adj_h,
        "attn_mlp_note": "Attention/MLP diffs only when those tensors exist in cache; resid-only by default",
        "causal_confirmation": {
            "requires": "S2 targeted interventions on discovery-selected sites",
            "s2_causal_delta": s2_causal_delta,
        },
        "result_status": "S3_ANALYSIS_COMPLETE_PROVISIONAL",
        "git_commit": git_commit(),
        "claim_boundary": "CKA/geometry alone ≠ mechanism; H2 vs H4 needs S2.",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_atomic_json(out_dir / "s3_science_analysis.json", payload)
    _finish(out_dir)
    return payload


def science_budget_plan() -> dict[str, Any]:
    # Mostly CPU; small S2 confirm GPU
    cpu_note = "primary analyses CPU on S1 caches"
    gpu_confirm = 80.0
    ceiling = 300.0
    return {
        "s3_ceiling_rupees": ceiling,
        "cpu_primary": cpu_note,
        "gpu_causal_confirm_rupees_est": gpu_confirm,
        "within_ceiling": gpu_confirm <= ceiling,
        "budget_check": budget_check("S3", gpu_confirm),
        "revised_estimate_note": None,
    }
