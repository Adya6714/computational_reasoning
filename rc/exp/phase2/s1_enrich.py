"""Program enrichment for retrospective historical / panel manifests.

Historical ``dead_labels.csv`` lacks program text. Enrich from fingerprintable
``exec_status_v3`` items (LIVE+DEAD). Panel manifests already embed programs.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

from rc.exp.phase2.s1_manifest import ManifestItem, S1Manifest, fingerprint_path

# Search order for historical programs (first existing wins).
HIST_ITEMS_CANDIDATES = (
    Path("store/exec_status_v3/items.jsonl.zst"),
    Path(os.environ.get("S1_HISTORICAL_ITEMS", "")),
    Path("/Users/adya/Projects/cr-exec-status-v3/store/exec_status_v3/items.jsonl.zst"),
)


def resolve_historical_items_path(explicit: Path | None = None) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"historical items missing: {explicit}")
        return explicit
    env = os.environ.get("S1_HISTORICAL_ITEMS", "").strip()
    if env:
        p = Path(env)
        if p.is_file():
            return p
    for cand in HIST_ITEMS_CANDIDATES:
        if str(cand) and cand.is_file():
            return cand
    raise FileNotFoundError(
        "historical program corpus not found; set S1_HISTORICAL_ITEMS to "
        "exec_status_v3/items.jsonl.zst (or symlink store/exec_status_v3)"
    )


def _load_items_jsonl_zst(path: Path) -> list[dict[str, Any]]:
    import zstandard

    raw = zstandard.ZstdDecompressor().decompress(path.read_bytes()).decode("utf-8")
    rows: list[dict[str, Any]] = []
    for line in raw.splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def index_exec_status_by_pair(path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """pair_id → {live|dead → row}."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for row in _load_items_jsonl_zst(path):
        pair_id = str(row.get("pair_id") or "")
        role = str(row.get("pair_role") or "").lower()
        if not pair_id or role not in ("live", "dead"):
            continue
        out.setdefault(pair_id, {})[role] = row
    return out


def _program_text(row: Mapping[str, Any]) -> str:
    item = row.get("item") or {}
    prog = item.get("program")
    if isinstance(prog, dict):
        text = str(prog.get("text") or "")
    else:
        text = str(prog or "")
    if not text.strip():
        raise ValueError(f"empty program for pair {row.get('pair_id')}")
    return text if text.endswith("\n") else text + "\n"


def _oracle_from_row(row: Mapping[str, Any], *, role: str) -> tuple[int, int, int]:
    rivals = row.get("rivals") or {}
    assigned = int(rivals.get("assigned") or 0)
    baseline = int(rivals.get("baseline") or rivals.get("original") or 0)
    oracle = assigned if role == "live" else baseline
    return oracle, baseline, assigned


def enrich_historical_manifest(
    man: S1Manifest,
    *,
    items_path: Path | None = None,
    include_live: bool = True,
) -> S1Manifest:
    """Attach executable programs to historical DEAD labels; optionally add LIVE matches."""
    if man.source != "historical":
        raise ValueError("enrich_historical_manifest requires source=historical")
    path = resolve_historical_items_path(items_path)
    fp = fingerprint_path(path)
    by_pair = index_exec_status_by_pair(path)

    enriched: list[ManifestItem] = []
    missing: list[str] = []
    for it in man.items:
        pair_id = it.pair_id or it.item_id
        bucket = by_pair.get(pair_id)
        if not bucket or "dead" not in bucket:
            missing.append(pair_id)
            continue
        dead = bucket["dead"]
        prog = _program_text(dead)
        oracle, baseline, assigned = _oracle_from_row(dead, role="dead")
        item = dead.get("item") or {}
        enriched.append(
            ManifestItem(
                item_id=str(item.get("item_id") or it.item_id),
                family_id=str(item.get("family_id") or it.family_id),
                source="historical",
                program=prog,
                oracle_value=oracle,
                original_value=baseline,
                assigned_value=assigned,
                guard_true=False,
                exec_live=False,
                consumer=str(it.factors.get("consumer") or it.consumer or "historical"),
                pair_id=pair_id,
                pair_role="dead",
                split="retrospective",
                panel_id=None,
                factors={
                    **dict(it.factors),
                    "trajectory_group": it.factors.get("group"),
                    "enriched_from": str(path),
                    "oracle_provenance": "rivals_baseline_dead",
                },
            )
        )
        if include_live and "live" in bucket:
            live = bucket["live"]
            lprog = _program_text(live)
            loracle, lbase, lassigned = _oracle_from_row(live, role="live")
            litem = live.get("item") or {}
            enriched.append(
                ManifestItem(
                    item_id=str(litem.get("item_id") or f"{pair_id}-live"),
                    family_id=str(litem.get("family_id") or it.family_id),
                    source="historical",
                    program=lprog,
                    oracle_value=loracle,
                    original_value=lbase,
                    assigned_value=lassigned,
                    guard_true=True,
                    exec_live=True,
                    consumer=str(it.factors.get("consumer") or it.consumer or "historical"),
                    pair_id=pair_id,
                    pair_role="live",
                    split="retrospective",
                    panel_id=None,
                    factors={
                        **dict(it.factors),
                        "trajectory_group": it.factors.get("group"),
                        "enriched_from": str(path),
                        "oracle_provenance": "rivals_assigned_live",
                    },
                )
            )

    if missing:
        raise RuntimeError(
            f"historical enrichment missing programs for {len(missing)} pairs (e.g. {missing[:5]}); corpus={path}"
        )
    if not enriched:
        raise RuntimeError("historical enrichment produced zero items")

    notes = dict(man.notes)
    notes.update(
        {
            "enriched": True,
            "include_live": include_live,
            "n_items": len(enriched),
            "n_pairs": len({m.pair_id for m in enriched}),
            "historical_items_path": str(path),
            "programs_embedded": len(enriched),
        }
    )
    fps = dict(man.fingerprints)
    fps["historical_items_jsonl_zst"] = fp
    out = S1Manifest(
        source="historical",
        items=enriched,
        fingerprints=fps,
        design=man.design,
        n_pairs=len({m.pair_id for m in enriched}),
        discovery_families=sorted({m.family_id for m in enriched}),
        evaluation_families=[],
        git_commit=man.git_commit,
        notes=notes,
    )
    out.validate()
    return out


def pilot_family_ids_from_manifest(man: S1Manifest) -> set[str]:
    return {m.family_id for m in man.items}


def exclude_families(man: S1Manifest, exclude: set[str], *, note: str) -> S1Manifest:
    kept = [m for m in man.items if m.family_id not in exclude]
    if not kept:
        raise RuntimeError("exclude_families removed all items")
    disc = sorted({m.family_id for m in kept if m.split == "discovery"})
    ev = sorted({m.family_id for m in kept if m.split == "evaluation"})
    # Re-fingerprint CF item list when applicable
    import hashlib

    canon = json.dumps(
        [asdict(m) for m in sorted(kept, key=lambda x: x.item_id)],
        sort_keys=True,
        separators=(",", ":"),
    )
    fps = dict(man.fingerprints)
    if man.source == "counterfactual":
        fps["counterfactual_items_sha256"] = hashlib.sha256(canon.encode()).hexdigest()
    notes = dict(man.notes)
    notes["pilot_family_exclusion"] = {
        "n_excluded_families": len(exclude),
        "n_items_kept": len(kept),
        "note": note,
    }
    out = S1Manifest(
        source=man.source,
        items=kept,
        fingerprints=fps,
        design=man.design,
        n_pairs=len({m.pair_id for m in kept}),
        discovery_families=disc or sorted({m.family_id for m in kept}),
        evaluation_families=ev,
        git_commit=man.git_commit,
        notes=notes,
    )
    out.validate()
    return out
