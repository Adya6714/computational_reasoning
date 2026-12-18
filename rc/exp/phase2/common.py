"""Shared Phase 2 helpers: manifests, splits, multiple comparisons, diagnostics."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rc.common.hashing import sha256_file
from rc.common.manifest import git_commit


def write_dataset_manifest(
    out_dir: Path,
    *,
    name: str,
    item_ids: Sequence[str],
    family_ids: Sequence[str],
    split: Mapping[str, Sequence[str]],
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": name,
        "n_items": len(item_ids),
        "n_families": len(set(family_ids)),
        "item_ids_sha256": _list_hash(item_ids),
        "family_ids_sha256": _list_hash(sorted(set(family_ids))),
        "split": {k: list(v) for k, v in split.items()},
        "split_sha256": {
            k: _list_hash(list(v)) for k, v in split.items()
        },
        "git_commit": git_commit(),
        "immutable": True,
        **(dict(extra) if extra else {}),
    }
    path = out_dir / f"{name}_manifest.json"
    if path.exists():
        raise FileExistsError(f"refusing overwrite of immutable manifest: {path}")
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8")
    payload["path"] = str(path)
    payload["manifest_sha256"] = sha256_file(path)
    return payload


def _list_hash(values: Sequence[str]) -> str:
    import hashlib

    blob = "\n".join(map(str, values)).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm–Bonferroni adjusted p-values for primary endpoint families."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        factor = m - rank
        cand = min(1.0, p_values[idx] * factor)
        running = max(running, cand)
        adj[idx] = running
    return adj


def primary_vs_exploratory() -> dict[str, list[str]]:
    return {
        "S1_primary": [
            "family_cv_probe_above_permutation",
            "lexical_baseline_gap",
            "correct_state_given_incorrect_output",
        ],
        "S1_exploratory": [
            "nonlinear_capacity_sweep",
            "cross_checkpoint_transfer",
        ],
        "S2_primary": [
            "bidirectional_interchange_minus_sham",
            "live_preservation",
        ],
        "S2_exploratory": [
            "transfer_heldout_ops",
        ],
        "S3_primary": [
            "group_by_checkpoint_interaction",
            "heldout_cka_or_r2",
        ],
        "S3_exploratory": [
            "crosscoder",
            "coactive_neuron_groups",
        ],
    }


def archive_integrity(path: Path, expected_sha256: str | None = None) -> dict[str, Any]:
    if not path.is_file():
        return {"ok": False, "error": f"missing archive: {path}"}
    digest = sha256_file(path)
    ok = expected_sha256 is None or digest == expected_sha256
    return {"ok": ok, "path": str(path), "sha256": digest, "expected": expected_sha256}


def failure_diagnostics(exc: BaseException) -> dict[str, str]:
    return {
        "type": type(exc).__name__,
        "message": str(exc),
        "hint": (
            "Check tokenizer alignment, project venv python, revision pins, "
            "and refuse guessed answer positions."
        ),
    }
