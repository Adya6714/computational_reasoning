"""S1 scientific analysis: discovery layer selection, frozen eval, multi-target probes.

Engineering pilot artifacts must never be silently treated as scientific results.
This module labels every payload with ``artifact_class`` and refuses confirmatory
claims without an explicit freeze flag (default: refuse).
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from rc.common.hashing import sha256_file
from rc.common.manifest import git_commit
from rc.exp.phase2.act_cache import ActivationCache
from rc.exp.phase2.checkpoints import CHECKPOINT_PINS
from rc.exp.phase2.probes import (
    family_clustered_accuracy_ci,
    fit_linear_probe_oof,
    paired_live_dead_consistency,
    run_probe_battery,
)
from rc.exp.phase2.s1_endpoints import DISCOVERY_LAYER_CANDIDATES, FORBIDDEN_FOR_STATE_CLAIMS, primary_endpoint_spec
from rc.exp.phase2.s1_manifest import ManifestItem, S1Manifest, load_manifest

ARTIFACT_ENGINEERING = "engineering_only_not_scientific"
ARTIFACT_SCIENTIFIC_ANALYSIS = "scientific_analysis_provisional"
ARTIFACT_CONFIRMATORY = "confirmatory_requires_freeze"


def _write_atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(dict(payload), indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _load_matrix_for_layer_site(
    cache: ActivationCache,
    man: S1Manifest,
    *,
    checkpoint: str,
    layer: int,
    site: str,
    split: str | None,
) -> dict[str, Any]:
    if checkpoint not in CHECKPOINT_PINS:
        raise RuntimeError(checkpoint)
    revision = CHECKPOINT_PINS[checkpoint]["revision"]
    xs: list[np.ndarray] = []
    meta: list[ManifestItem] = []
    token_ids: list[list[int]] = []
    positions: list[int] = []
    lengths: list[int] = []
    candidates: list[int] = []
    templates: list[str] = []
    missing: list[str] = []

    for it in man.items:
        if split is not None and it.split != split:
            continue
        hit = None
        for entry in cache._known.values():
            if (
                entry.key.item_id == it.item_id
                and entry.key.checkpoint == checkpoint
                and entry.key.revision == revision
                and site in (entry.positions or {})
                and layer in entry.key.layers
            ):
                hit = entry
                break
        if hit is None:
            missing.append(it.item_id)
            continue
        arrays = cache.load(hit.key)
        resid = arrays["resid"]
        site_order = [str(s) for s in arrays["position_keys"].tolist()]
        if site not in site_order:
            missing.append(it.item_id)
            continue
        layer_list = [int(L) for L in arrays["layers"].tolist()]
        if layer not in layer_list:
            missing.append(it.item_id)
            continue
        si = site_order.index(site)
        li = layer_list.index(layer)
        xs.append(np.asarray(resid[li, si], dtype=np.float64).ravel())
        meta.append(it)
        positions.append(int(hit.positions[site]))
        # Token ids / lengths not always cached; use placeholders from factors when absent.
        tok = (hit.extra or {}).get("token_ids")
        token_ids.append(list(tok) if isinstance(tok, list) else [it.original_value, it.assigned_value])
        lengths.append(int((hit.extra or {}).get("n_tokens") or max(positions[-1] + 1, 1)))
        candidates.append(int(it.assigned_value))
        templates.append(str(it.factors.get("template") or it.consumer or "default"))

    if missing and len(xs) == 0:
        raise RuntimeError(f"no cache rows for {checkpoint} L{layer} {site} split={split}; missing={missing[:5]}")
    return {
        "x": np.stack(xs, axis=0) if xs else np.zeros((0, 1)),
        "items": meta,
        "token_ids": token_ids,
        "positions": positions,
        "lengths": lengths,
        "candidates": candidates,
        "templates": templates,
        "n_missing": len(missing),
        "revision": revision,
    }


def _label_vectors(items: Sequence[ManifestItem]) -> dict[str, np.ndarray]:
    """Multi-target labels at the use-site representation evaluation."""
    oracle = np.asarray([int(it.oracle_value) for it in items], dtype=np.int64)
    exec_status = np.asarray([1 if it.exec_live else 0 for it in items], dtype=np.int64)
    # Correct-value = oracle; competing-value = the non-oracle rival when identifiable.
    competing = []
    for it in items:
        rivals = {int(it.original_value), int(it.assigned_value)}
        rivals.discard(int(it.oracle_value))
        competing.append(next(iter(rivals)) if rivals else int(it.assigned_value))
    return {
        "oracle_value": oracle,
        "execution_status": exec_status,
        "correct_value": oracle.copy(),
        "competing_value": np.asarray(competing, dtype=np.int64),
    }


def _dense_class_map(y: np.ndarray) -> tuple[np.ndarray, list[int]]:
    classes = sorted(set(int(v) for v in y))
    y_idx = np.asarray([classes.index(int(v)) for v in y], dtype=np.int64)
    return y_idx, classes


def leakage_audit(pack: dict[str, Any], y: np.ndarray, family_ids: Sequence[str]) -> dict[str, Any]:
    """Check label leakage from candidate identity, position, length, family."""
    from rc.exp.phase2.probes import (
        candidate_identity_baseline,
        family_membership_baseline,
        positional_baseline,
        prompt_length_baseline,
    )

    return {
        "candidate_identity": candidate_identity_baseline(pack["candidates"], y, family_ids),
        "token_position": positional_baseline(pack["positions"], y, family_ids),
        "prompt_length": prompt_length_baseline(pack["lengths"], y, family_ids),
        "family_membership": family_membership_baseline(family_ids, y),
        "disqualify_if": (
            "any leakage baseline ≥ linear probe without selectivity gap; "
            "or answer/forbidden site used for state claims"
        ),
    }


def select_discovery_layer_site(
    cache_dir: Path,
    manifest_path: Path,
    *,
    checkpoint: str = "SFT",
    site_candidates: Sequence[str] = ("use",),
    layer_candidates: Sequence[int] | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Select ≤1 (layer, site) on discovery families only; never touch evaluation."""
    man = load_manifest(manifest_path)
    if site_candidates and any(s in FORBIDDEN_FOR_STATE_CLAIMS for s in site_candidates):
        raise RuntimeError(f"forbidden site in discovery candidates: {site_candidates}")
    layers = list(layer_candidates or DISCOVERY_LAYER_CANDIDATES)
    cache = ActivationCache(cache_dir)
    scored: list[dict[str, Any]] = []
    for site in site_candidates:
        for layer in layers:
            try:
                pack = _load_matrix_for_layer_site(
                    cache, man, checkpoint=checkpoint, layer=int(layer), site=site, split="discovery"
                )
            except RuntimeError:
                continue
            if len(pack["items"]) < 8:
                continue
            y, classes = _dense_class_map(_label_vectors(pack["items"])["oracle_value"])
            fams = [it.family_id for it in pack["items"]]
            fit = fit_linear_probe_oof(pack["x"], y, fams)
            scored.append(
                {
                    "layer": int(layer),
                    "site": site,
                    "metric": fit["metric"],
                    "value": float(fit["value"]),
                    "n": int(fit["n"]),
                    "n_families": len(set(fams)),
                    "classes": classes,
                }
            )
    if not scored:
        raise RuntimeError("discovery layer selection found no usable (layer, site)")
    scored.sort(key=lambda r: (-r["value"], r["layer"], r["site"]))
    chosen = scored[0]
    payload = {
        "study": "S1",
        "mode": "discovery_layer_selection",
        "artifact_class": ARTIFACT_SCIENTIFIC_ANALYSIS,
        "checkpoint": checkpoint,
        "selected": {"layer": chosen["layer"], "site": chosen["site"]},
        "selection_rule": "max discovery OOF linear accuracy for oracle_value; freeze before eval",
        "candidates_scored": scored,
        "evaluation_untouched": True,
        "primary_endpoint": primary_endpoint_spec(),
        "result_status": "DISCOVERY_SELECTION_COMPLETE_EVAL_NOT_RUN",
        "git_commit": git_commit(),
    }
    if out_dir is not None:
        _write_atomic_json(out_dir / "s1_discovery_selection.json", payload)
    return payload


def evaluate_frozen_split(
    cache_dir: Path,
    manifest_path: Path,
    *,
    checkpoint: str,
    layer: int,
    site: str,
    split: str,
    selection_path: Path | None = None,
    allow_confirmatory: bool = False,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run multi-target probe battery on a frozen (layer, site) for one split."""
    if site in FORBIDDEN_FOR_STATE_CLAIMS:
        raise RuntimeError(f"site {site!r} forbidden for state claims")
    if selection_path is not None:
        sel = json.loads(selection_path.read_text(encoding="utf-8"))
        frozen = sel.get("selected") or {}
        if int(frozen.get("layer", -1)) != int(layer) or str(frozen.get("site")) != site:
            raise RuntimeError(f"eval (layer, site)=({layer},{site}) != frozen selection {frozen}; refusing")
        if split == "evaluation" and not sel.get("evaluation_untouched", True):
            raise RuntimeError("selection artifact marks evaluation as touched")

    man = load_manifest(manifest_path)
    cache = ActivationCache(cache_dir)
    pack = _load_matrix_for_layer_site(cache, man, checkpoint=checkpoint, layer=layer, site=site, split=split)
    items: list[ManifestItem] = pack["items"]
    if len(items) < 8:
        raise RuntimeError(f"insufficient rows for split={split}: {len(items)}")

    labels = _label_vectors(items)
    fams = [it.family_id for it in items]
    target_reports: dict[str, Any] = {}
    pred_oracle: dict[str, int] = {}

    for target_name, y_raw in labels.items():
        y_idx, classes = _dense_class_map(y_raw)
        probes = run_probe_battery(
            pack["x"],
            y_idx,
            fams,
            token_ids=pack["token_ids"],
            positions=pack["positions"],
            prompt_lengths=pack["lengths"],
            candidate_ids=pack["candidates"],
            templates=pack["templates"],
            n_perm=20,
        )
        fit = fit_linear_probe_oof(pack["x"], y_idx, fams)
        preds = fit["predictions"]
        ci = family_clustered_accuracy_ci(y_idx, preds, fams)
        if target_name == "oracle_value":
            for it, p in zip(items, preds, strict=True):
                if np.isfinite(p):
                    pred_oracle[it.item_id] = classes[int(p)]
        target_reports[target_name] = {
            "classes": classes,
            "probes": [asdict(p) for p in probes],
            "family_clustered_ci": ci,
            "leakage": leakage_audit(pack, y_idx, fams),
        }

    paired = paired_live_dead_consistency(
        pred_oracle,
        {it.item_id: int(it.oracle_value) for it in items},
        {it.item_id: it.pair_role for it in items},
        {it.item_id: it.pair_id for it in items},
    )

    artifact = ARTIFACT_CONFIRMATORY if (split == "evaluation" and allow_confirmatory) else ARTIFACT_SCIENTIFIC_ANALYSIS
    if split == "evaluation" and not allow_confirmatory:
        claim = "EVAL_COMPUTED_BUT_NOT_CONFIRMATORY_PENDING_FREEZE"
    elif split == "discovery":
        claim = "DISCOVERY_ANALYSIS_ONLY"
    else:
        claim = "CONFIRMATORY_AUTHORIZED"

    payload = {
        "study": "S1",
        "mode": "scientific_probe_eval",
        "artifact_class": artifact,
        "checkpoint": checkpoint,
        "revision": pack["revision"],
        "layer": layer,
        "site": site,
        "split": split,
        "n": len(items),
        "n_families": len(set(fams)),
        "n_missing_cache": pack["n_missing"],
        "targets": target_reports,
        "paired_live_dead": paired,
        "primary_endpoint": primary_endpoint_spec(),
        "result_status": claim,
        "git_commit": git_commit(),
        "note": (
            "Do not treat engineering pilot plumbing as scientific confirmation. "
            "Confirmatory eval requires allow_confirmatory=True after PI freeze."
        ),
    }
    if out_dir is not None:
        name = f"s1_science_{split}_{checkpoint}_L{layer}_{site}.json"
        _write_atomic_json(out_dir / name, payload)
    return payload


def run_scientific_probe_pipeline(
    *,
    cache_dir: Path,
    manifest_path: Path,
    out_dir: Path,
    checkpoint: str = "SFT",
    allow_confirmatory: bool = False,
) -> dict[str, Any]:
    """Discovery selection → frozen discovery report → frozen eval (non-confirmatory by default)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    selection = select_discovery_layer_site(cache_dir, manifest_path, checkpoint=checkpoint, out_dir=out_dir)
    layer = int(selection["selected"]["layer"])
    site = str(selection["selected"]["site"])
    sel_path = out_dir / "s1_discovery_selection.json"
    discovery = evaluate_frozen_split(
        cache_dir,
        manifest_path,
        checkpoint=checkpoint,
        layer=layer,
        site=site,
        split="discovery",
        selection_path=sel_path,
        allow_confirmatory=False,
        out_dir=out_dir,
    )
    evaluation = evaluate_frozen_split(
        cache_dir,
        manifest_path,
        checkpoint=checkpoint,
        layer=layer,
        site=site,
        split="evaluation",
        selection_path=sel_path,
        allow_confirmatory=allow_confirmatory,
        out_dir=out_dir,
    )
    summary = {
        "study": "S1",
        "mode": "scientific_probe_pipeline",
        "artifact_class": ARTIFACT_SCIENTIFIC_ANALYSIS,
        "selection": selection["selected"],
        "discovery_status": discovery["result_status"],
        "evaluation_status": evaluation["result_status"],
        "allow_confirmatory": allow_confirmatory,
        "git_commit": git_commit(),
        "manifest_sha256": sha256_file(manifest_path) if manifest_path.is_file() else None,
    }
    _write_atomic_json(out_dir / "s1_science_summary.json", summary)
    return summary


def science_budget_plan() -> dict[str, Any]:
    """S1 scientific residual budget after ₹40 engineering pilot within ₹250 total."""
    from rc.exp.phase2.storage_estimate import (
        budget_check,
        cost_rupees,
        estimate_forwards_s1,
        estimate_storage,
    )

    # Production CF grid ~64 items × 4 ckpts; every-2nd layer capture.
    n_items = 64
    storage = estimate_storage(n_items=n_items, n_checkpoints=4, n_sites=4, n_layers=16)
    fwd = estimate_forwards_s1(n_items=n_items, n_checkpoints=4)
    a30 = cost_rupees(fwd["forwards"], seconds_per_forward=0.55, sku="a30", overhead_hours=0.25)
    a100 = cost_rupees(fwd["forwards"], seconds_per_forward=0.35, sku="a100", overhead_hours=0.20)
    total_ceiling = 250.0
    pilot = 40.0
    residual = total_ceiling - pilot
    return {
        "s1_total_ceiling_rupees": total_ceiling,
        "engineering_pilot_rupees": pilot,
        "scientific_residual_rupees": residual,
        "n_items": n_items,
        "expected_cache_entries": n_items * 4,
        "storage": storage.__dict__,
        "forwards": fwd,
        "cost_a30": a30,
        "cost_a100": a100,
        "within_residual_a30": a30["rupees_gst_inclusive"] <= residual,
        "within_residual_a100": a100["rupees_gst_inclusive"] <= residual,
        "budget_check_a30": budget_check("S1", a30["rupees_gst_inclusive"]),
        "budget_check_a100": budget_check("S1", a100["rupees_gst_inclusive"]),
        "revised_estimate_note": (
            None
            if a30["rupees_gst_inclusive"] <= residual
            else (
                f"A30 scientific extract estimate ₹{a30['rupees_gst_inclusive']:.0f} "
                f"exceeds residual ₹{residual:.0f}; raise S1 ceiling or shrink grid."
            )
        ),
    }
