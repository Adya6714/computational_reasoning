"""S1 activation archive verification and probe plumbing validation."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rc.common.hashing import sha256_file
from rc.common.manifest import git_commit
from rc.exp.phase2.act_cache import ActivationCache, CacheKey
from rc.exp.phase2.checkpoints import CHECKPOINT_PINS
from rc.exp.phase2.probes import run_probe_battery
from rc.exp.phase2.s1_endpoints import primary_endpoint_spec
from rc.exp.phase2.s1_manifest import load_manifest, verify_fingerprints
from rc.exp.phase2.s1_runner import PRODUCTION_LAYERS, PRIMARY_SITE_KEYS, _write_atomic_json


def expected_cache_keys(
    *,
    n_items: int,
    checkpoints: Sequence[str],
) -> int:
    return int(n_items) * len(tuple(checkpoints))


def verify_activation_cache(
    run_dir: Path,
    *,
    manifest_path: Path,
    checkpoints: Sequence[str],
    layers: Sequence[int] | None = None,
    site_keys: Sequence[str] | None = None,
    expected_entries: int | None = None,
    allow_recorded_failures: bool = True,
) -> dict[str, Any]:
    """Verify every expected cache entry: checksum, shape, dtype, finite, revision, sites."""
    man = load_manifest(manifest_path)
    verify_fingerprints(man)
    layers = tuple(layers if layers is not None else PRODUCTION_LAYERS)
    site_keys = tuple(site_keys if site_keys is not None else PRIMARY_SITE_KEYS)
    cache = ActivationCache(run_dir / "cache")
    meta_path = run_dir / "cache" / "phase2_cache_meta.json"
    if not meta_path.is_file():
        raise RuntimeError("missing phase2_cache_meta.json — metadata alone is not enough later either")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("fingerprints") != man.fingerprints:
        raise RuntimeError("cache meta manifest fingerprint mismatch")

    recorded_failures_path = run_dir / "recorded_failures.json"
    recorded: list[dict[str, Any]] = []
    if recorded_failures_path.is_file():
        recorded = list(json.loads(recorded_failures_path.read_text(encoding="utf-8")).get("failures") or [])

    expect = expected_entries
    if expect is None:
        expect = expected_cache_keys(n_items=len(man.items), checkpoints=checkpoints)

    verified: list[dict[str, Any]] = []
    missing: list[str] = []
    corrupt: list[str] = []

    for ck in checkpoints:
        if ck not in CHECKPOINT_PINS:
            raise RuntimeError(f"unknown checkpoint {ck}")
        rev = CHECKPOINT_PINS[ck]["revision"]
        for it in man.items:
            # Find entry for this item/checkpoint/revision
            hit = None
            for entry in cache._known.values():
                if (
                    entry.key.item_id == it.item_id
                    and entry.key.checkpoint == ck
                    and entry.key.revision == rev
                ):
                    hit = entry
                    break
            tag = f"{ck}:{it.item_id}"
            if hit is None:
                if allow_recorded_failures and any(
                    f.get("checkpoint") == ck and f.get("item_id") == it.item_id for f in recorded
                ):
                    continue
                missing.append(tag)
                continue
            # Checksum
            path = cache.root / hit.path
            if not path.is_file():
                missing.append(tag)
                continue
            got_sha = sha256_file(path)
            if got_sha != hit.sha256:
                corrupt.append(f"{tag}:checksum")
                continue
            if hit.key.revision != rev:
                corrupt.append(f"{tag}:revision")
                continue
            if not hit.positions or any(s not in hit.positions for s in site_keys):
                corrupt.append(f"{tag}:sites")
                continue
            if not (hit.extra or {}).get("family_id"):
                corrupt.append(f"{tag}:family_id")
                continue
            try:
                arrays = cache.load(hit.key)
            except Exception as exc:
                corrupt.append(f"{tag}:load:{exc}")
                continue
            resid = np.asarray(arrays["resid"])
            if resid.ndim != 3:
                corrupt.append(f"{tag}:shape_ndim")
                continue
            if resid.dtype not in (np.float16, np.float32, np.float64):
                corrupt.append(f"{tag}:dtype")
                continue
            if not np.isfinite(resid.astype(np.float32)).all():
                corrupt.append(f"{tag}:nonfinite")
                continue
            # layers × sites × d
            if resid.shape[0] < 1 or resid.shape[1] != len(hit.positions):
                corrupt.append(f"{tag}:shape")
                continue
            verified.append(
                {
                    "item_id": it.item_id,
                    "checkpoint": ck,
                    "revision": rev,
                    "sha256": hit.sha256,
                    "shape": list(resid.shape),
                    "dtype": str(resid.dtype),
                    "family_id": hit.extra.get("family_id"),
                    "pair_id": hit.extra.get("pair_id"),
                }
            )

    n_ok = len(verified)
    n_recorded = len(recorded)
    if n_ok + n_recorded < expect:
        raise RuntimeError(
            f"activation archive incomplete: verified={n_ok} recorded_failures={n_recorded} "
            f"expected={expect}; missing={missing[:8]} corrupt={corrupt[:8]}"
        )
    if missing or corrupt:
        raise RuntimeError(
            f"activation archive defects: missing={missing[:12]} corrupt={corrupt[:12]}"
        )

    payload = {
        "ok": True,
        "n_verified": n_ok,
        "n_recorded_failures": n_recorded,
        "expected_entries": expect,
        "manifest_fingerprints": man.fingerprints,
        "checkpoints": list(checkpoints),
        "result_status": "ACTIVATION_ARCHIVE_VERIFIED",
        "git_commit": git_commit(),
    }
    _write_atomic_json(run_dir / "activation_verify.json", payload)
    return payload


def run_probe_plumbing(
    *,
    run_dir: Path,
    manifest_path: Path,
    checkpoint: str = "SFT",
    layer: int = 0,
    site: str = "use",
    min_families_for_estimate: int = 6,
) -> dict[str, Any]:
    """End-to-end probe plumbing on real pilot cache. Engineering only — no science."""
    from dataclasses import asdict

    man = load_manifest(manifest_path)
    cache = ActivationCache(run_dir / "cache")
    if checkpoint not in CHECKPOINT_PINS:
        raise RuntimeError(checkpoint)
    revision = CHECKPOINT_PINS[checkpoint]["revision"]

    xs: list[np.ndarray] = []
    ys: list[int] = []
    fams: list[str] = []
    pair_ids: list[str] = []
    roles: list[str] = []
    used: list[str] = []

    for it in man.items:
        hit = None
        for entry in cache._known.values():
            if (
                entry.key.item_id == it.item_id
                and entry.key.checkpoint == checkpoint
                and entry.key.revision == revision
                and site in (entry.positions or {})
            ):
                hit = entry
                break
        if hit is None:
            continue
        arrays = cache.load(hit.key)
        site_order = [str(s) for s in arrays["position_keys"].tolist()]
        layer_list = [int(L) for L in arrays["layers"].tolist()]
        if site not in site_order or layer not in layer_list:
            continue
        vec = np.asarray(arrays["resid"][layer_list.index(layer), site_order.index(site)], dtype=np.float64).ravel()
        xs.append(vec)
        ys.append(int(it.oracle_value))
        fams.append(it.family_id)
        pair_ids.append(it.pair_id)
        roles.append(it.pair_role)
        used.append(it.item_id)

    joins = {
        "n_feature_rows": len(xs),
        "n_labels": len(ys),
        "n_families": len(set(fams)),
        "n_pairs": len(set(pair_ids)),
        "n_live": sum(1 for r in roles if r == "live"),
        "n_dead": sum(1 for r in roles if r == "dead"),
        "paired_counterfactual_ids_ok": len(set(pair_ids)) >= 1 and len(xs) >= 2,
        "family_grouping_ok": len(set(fams)) >= 1,
    }

    out_dir = run_dir / "probes"
    out_dir.mkdir(parents=True, exist_ok=True)

    if joins["n_feature_rows"] < 4 or joins["n_families"] < min_families_for_estimate:
        payload = {
            "study": "S1",
            "mode": "probe_plumbing",
            "checkpoint": checkpoint,
            "revision": revision,
            "layer": layer,
            "site": site,
            "joins": joins,
            "probes": None,
            "baselines_invoked": False,
            "permutation_controls_invoked": False,
            "result_status": "ENGINEERING_PLUMBING_ONLY_INSUFFICIENT_FAMILIES",
            "scientific_conclusions": False,
            "primary_endpoint": primary_endpoint_spec(),
            "git_commit": git_commit(),
            "note": (
                f"Insufficient families ({joins['n_families']}<{min_families_for_estimate}) "
                "for meaningful probe estimate; plumbing join checks only."
            ),
        }
        _write_atomic_json(out_dir / "s1_probe_plumbing.json", payload)
        return payload

    x = np.stack(xs, axis=0)
    classes = sorted(set(ys))
    y_idx = np.array([classes.index(int(v)) for v in ys], dtype=np.int64)
    probes = run_probe_battery(x, y_idx, fams, n_perm=10)
    payload = {
        "study": "S1",
        "mode": "probe_plumbing",
        "checkpoint": checkpoint,
        "revision": revision,
        "layer": layer,
        "site": site,
        "joins": joins,
        "classes": classes,
        "probes": [asdict(p) if hasattr(p, "__dataclass_fields__") else p.__dict__ for p in probes],
        "baselines_invoked": True,
        "permutation_controls_invoked": True,
        "sample_counts": {"n": len(used), "n_families": joins["n_families"]},
        "result_status": "PROBE_PLUMBING_OK_NOT_SCIENTIFIC",
        "scientific_conclusions": False,
        "primary_endpoint": primary_endpoint_spec(),
        "git_commit": git_commit(),
    }
    _write_atomic_json(out_dir / "s1_probe_plumbing.json", payload)
    return payload


def check_deadline(deadline_path: Path | None, *, where: str) -> dict[str, Any]:
    """Raise if past inference deadline. Used between checkpoints and in item loop."""
    import time

    if deadline_path is None or not Path(deadline_path).is_file():
        return {"checked": False, "where": where}
    d = json.loads(Path(deadline_path).read_text(encoding="utf-8"))
    now = time.time()
    remain = float(d["inference_deadline_unix"]) - now
    if remain < 0:
        raise RuntimeError(
            f"inference deadline exhausted mid-run at {where}: "
            f"remain_s={remain:.1f} started={d.get('started_unix')}"
        )
    return {
        "checked": True,
        "where": where,
        "remain_s": remain,
        "budget_rupees": d.get("budget_rupees"),
        "rupees_per_hour": d.get("rupees_per_hour_gst_inclusive") or d.get("rupees_per_hour"),
    }


def verify_local_sha256sums(run_or_extract_dir: Path) -> dict[str, Any]:
    """Verify every file listed in SHA256SUMS (scientific sums)."""
    sums = run_or_extract_dir / "SHA256SUMS"
    if not sums.is_file():
        raise RuntimeError("missing SHA256SUMS")
    bad = []
    n = 0
    for line in sums.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        digest, rel = parts[0], parts[-1]
        if rel == "SHA256SUMS":
            continue
        path = run_or_extract_dir / rel
        if not path.is_file():
            bad.append(f"missing:{rel}")
            continue
        got = sha256_file(path)
        if got != digest:
            bad.append(f"mismatch:{rel}")
        n += 1
    if bad:
        raise RuntimeError(f"SHA256SUMS verification failed: {bad[:12]}")
    return {"ok": True, "n_checked": n}
