"""S1 production input manifests: mandatory items + dataset fingerprints.

Sources: historical | panel_a | panel_b | counterfactual | val_c.
Never invents empty grids. Never silent mock.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from rc.common.hashing import sha256_file
from rc.common.manifest import git_commit
from rc.exp.phase2.counterfactuals import CounterfactualItem, factorial_grid, split_discovery_eval

SourceName = Literal["historical", "panel_a", "panel_b", "counterfactual", "val_c"]

VALID_SOURCES: tuple[str, ...] = (
    "historical",
    "panel_a",
    "panel_b",
    "counterfactual",
    "val_c",
)

# Panel item archives used for fingerprints / retrospective programs.
PANEL_ITEMS = {
    "panel_a": Path("research/p1/outputs/datasets/panel_a/main/items.jsonl.zst"),
    "panel_b": Path("research/p1/outputs/datasets/panel_b/main/items.jsonl.zst"),
}
HIST_LABELS = Path("research/p1/outputs/persistence/dead_labels.csv")


@dataclass(frozen=True)
class ManifestItem:
    item_id: str
    family_id: str
    source: str
    program: str
    oracle_value: int
    original_value: int
    assigned_value: int
    guard_true: bool
    exec_live: bool
    consumer: str
    pair_id: str
    pair_role: str  # live | dead
    split: str  # discovery | evaluation | pilot | retrospective
    panel_id: str | None = None
    factors: dict[str, Any] = field(default_factory=dict)

    def to_counterfactual(self) -> CounterfactualItem:
        return CounterfactualItem(
            item_id=self.item_id,
            family_id=self.family_id,
            program=self.program,
            original_value=self.original_value,
            assigned_value=self.assigned_value,
            oracle_value=self.oracle_value,
            exec_live=self.exec_live,
            guard_true=self.guard_true,
            consumer=self.consumer,
            factors={
                **dict(self.factors),
                "pair_id": self.pair_id,
                "pair_role": self.pair_role,
                "source": self.source,
                "panel_id": self.panel_id,
                "split": self.split,
            },
        )


@dataclass
class S1Manifest:
    source: str
    items: list[ManifestItem]
    fingerprints: dict[str, str]
    design: str
    n_pairs: int
    discovery_families: list[str]
    evaluation_families: list[str]
    git_commit: str
    notes: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.source not in VALID_SOURCES:
            raise ValueError(f"invalid source {self.source!r}; want one of {VALID_SOURCES}")
        if not self.items:
            raise ValueError("manifest items empty — refusing production fallback")
        for it in self.items:
            if not it.item_id or not it.family_id or not it.program.strip():
                raise ValueError(f"incomplete manifest item: {it.item_id!r}")
            if it.source != self.source and self.source != "val_c":
                # Allow val_c to tag nested provenance later; others must match.
                if self.source not in ("historical", "panel_a", "panel_b"):
                    raise ValueError(f"item source mismatch {it.source} vs {self.source}")
        missing_fp = [k for k, v in self.fingerprints.items() if not v]
        if missing_fp:
            raise ValueError(f"missing fingerprints: {missing_fp}")


def _write_atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(dict(payload), indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def fingerprint_path(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"fingerprint source missing: {path}")
    return sha256_file(path)


def _cf_to_manifest_item(
    it: CounterfactualItem,
    *,
    source: str,
    split: str,
    pair_id: str,
    pair_role: str,
) -> ManifestItem:
    return ManifestItem(
        item_id=it.item_id,
        family_id=it.family_id,
        source=source,
        program=it.program,
        oracle_value=it.oracle_value,
        original_value=it.original_value,
        assigned_value=it.assigned_value,
        guard_true=it.guard_true,
        exec_live=bool(it.guard_true),  # LIVE when assignment executes
        consumer=it.consumer,
        pair_id=pair_id,
        pair_role=pair_role,
        split=split,
        panel_id=None,
        factors=dict(it.factors),
    )


def build_counterfactual_manifest(
    *,
    design: str = "pilot",
    originals: Sequence[int] | None = None,
    assigneds: Sequence[int] | None = None,
    consumers: Sequence[str] | None = None,
    eval_fraction: float = 0.4,
    seed: int = 20261215,
    family_prefix: str = "p2cf",
) -> S1Manifest:
    """Build matched LIVE/DEAD CF pairs (guard True/False) with fingerprints."""
    if design == "pilot":
        originals = list(originals or (2, 5, 8))
        assigneds = list(assigneds or (3, 7, 9))
        consumers = list(consumers or ("+3",))
    else:
        originals = list(originals or (2, 5, 8, 11))
        assigneds = list(assigneds or (3, 7, 9, 13))
        consumers = list(consumers or ("+3", "*2"))

    raw = factorial_grid(
        originals=list(originals),
        assigneds=list(assigneds),
        guards=[True, False],
        consumers=list(consumers),
        family_prefix=family_prefix,
        seed=seed,
    )
    if not raw:
        raise RuntimeError("counterfactual grid produced zero items")

    # Pair id = shared family (LIVE/DEAD matched); family_id already excludes guard.
    items: list[ManifestItem] = []
    pair_ids: set[str] = set()
    for it in raw:
        pair_id = it.family_id
        pair_role = "live" if it.guard_true else "dead"
        pair_ids.add(pair_id)
        items.append(
            _cf_to_manifest_item(
                it,
                source="counterfactual",
                split="pilot" if design == "pilot" else "unassigned",
                pair_id=pair_id,
                pair_role=pair_role,
            )
        )

    if design == "pilot":
        # Cap to 8–16 matched pairs (16–32 items).
        ordered_pairs = sorted(pair_ids)
        keep = set(ordered_pairs[:16])
        if len(keep) < 8:
            raise RuntimeError(f"pilot needs ≥8 pairs, got {len(keep)}")
        items = [m for m in items if m.pair_id in keep]
        for i, m in enumerate(items):
            items[i] = ManifestItem(**{**asdict(m), "split": "pilot"})
        disc_fams: list[str] = sorted({m.family_id for m in items})
        eval_fams: list[str] = []
    else:
        # Family-disjoint discovery/eval; LIVE/DEAD of a pair stay together.
        split = split_discovery_eval(
            [m.to_counterfactual() for m in items],
            eval_fraction=eval_fraction,
            seed=seed,
        )
        disc_fams_set = {it.family_id for it in split["discovery"]}
        eval_fams_set = {it.family_id for it in split["evaluation"]}
        rebuilt: list[ManifestItem] = []
        for m in items:
            if m.family_id in disc_fams_set:
                sp = "discovery"
            elif m.family_id in eval_fams_set:
                sp = "evaluation"
            else:
                raise RuntimeError(f"item family not in discovery/eval split: {m.family_id}")
            rebuilt.append(ManifestItem(**{**asdict(m), "split": sp}))
        items = rebuilt
        disc_fams = sorted(disc_fams_set)
        eval_fams = sorted(eval_fams_set)
        # Spec minima (S1_PRODUCTION_SPEC §9)
        n_disc_items = sum(1 for m in items if m.split == "discovery")
        n_eval_items = sum(1 for m in items if m.split == "evaluation")
        if len(disc_fams) < 8 or n_disc_items < 24:
            raise RuntimeError(f"production discovery too small: families={len(disc_fams)} items={n_disc_items}")
        if len(eval_fams) < 6 or n_eval_items < 16:
            raise RuntimeError(f"production evaluation too small: families={len(eval_fams)} items={n_eval_items}")

    n_pairs = len({m.pair_id for m in items})
    # Fingerprint: hash of canonical item list (deterministic).
    canon = json.dumps(
        [asdict(m) for m in sorted(items, key=lambda x: x.item_id)],
        sort_keys=True,
        separators=(",", ":"),
    )
    fp = hashlib.sha256(canon.encode()).hexdigest()
    man = S1Manifest(
        source="counterfactual",
        items=items,
        fingerprints={
            "counterfactual_items_sha256": fp,
            "design": design,
        },
        design=design,
        n_pairs=n_pairs,
        discovery_families=disc_fams,
        evaluation_families=eval_fams,
        git_commit=git_commit() or "UNKNOWN",
        notes={
            "matched_live_dead": True,
            "n_items": len(items),
            "n_pairs": n_pairs,
            "pilot_pair_range": "8-16" if design == "pilot" else "n/a",
        },
    )
    man.validate()
    return man


def build_panel_manifest(source: Literal["panel_a", "panel_b"], *, max_items: int | None = None) -> S1Manifest:
    """Load panel programs with preserved pair/family identity + file fingerprint."""
    import zstandard

    path = PANEL_ITEMS[source]
    fp = fingerprint_path(path)
    raw = zstandard.ZstdDecompressor().decompress(path.read_bytes()).decode("utf-8")
    items: list[ManifestItem] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        item = row["item"]
        prog = item["program"]
        text = prog["text"] if isinstance(prog, dict) else str(prog)
        rivals = row.get("rivals") or {}
        assigned = int(rivals.get("assigned") or rivals.get("baseline") or 0)
        baseline = int(rivals.get("baseline") or assigned)
        role = str(row.get("pair_role") or "unknown")
        pair_id = str(row.get("pair_id") or item["item_id"])
        family_id = str(item.get("family_id") or pair_id)
        oracle = assigned if role == "live" else baseline
        items.append(
            ManifestItem(
                item_id=str(item["item_id"]),
                family_id=family_id,
                source=source,
                program=text if text.endswith("\n") else text + "\n",
                oracle_value=int(oracle),
                original_value=baseline,
                assigned_value=assigned,
                guard_true=role == "live",
                exec_live=role == "live",
                consumer="panel_native",
                pair_id=pair_id,
                pair_role="live" if role == "live" else "dead",
                split="retrospective",
                panel_id=source,
                factors={"v3": row.get("v3"), "split": item.get("split")},
            )
        )
        if max_items is not None and len(items) >= max_items:
            break
    if not items:
        raise RuntimeError(f"{source} yielded zero items")
    n_pairs = len({m.pair_id for m in items})
    man = S1Manifest(
        source=source,
        items=items,
        fingerprints={f"{source}_items_jsonl_zst": fp},
        design="retrospective",
        n_pairs=n_pairs,
        discovery_families=sorted({m.family_id for m in items}),
        evaluation_families=[],
        git_commit=git_commit() or "UNKNOWN",
        notes={"panel_identity_preserved": True, "n_items": len(items)},
    )
    man.validate()
    return man


def build_historical_manifest() -> S1Manifest:
    """Retrospective discovery labels; programs may be absent — refuse extract without program."""
    from rc.exp.phase2.trajectories import load_historical_dead_labels

    fp = fingerprint_path(HIST_LABELS)
    rows = load_historical_dead_labels(HIST_LABELS)
    items: list[ManifestItem] = []
    for r in rows:
        # Historical dead_labels may not embed full programs; mark empty program
        # so production extract fails closed unless enriched.
        prog = str(getattr(r, "program", "") or "")
        items.append(
            ManifestItem(
                item_id=str(r.item_id),
                family_id=str(r.family_id),
                source="historical",
                program=prog,
                oracle_value=int(getattr(r, "oracle_value", 0) or 0),
                original_value=0,
                assigned_value=0,
                guard_true=False,
                exec_live=False,
                consumer="historical",
                pair_id=str(r.item_id),
                pair_role="dead",
                split="retrospective",
                panel_id=None,
                factors={
                    "group": r.group.value if hasattr(r.group, "value") else str(r.group),
                    "tier": (r.meta or {}).get("tier"),
                },
            )
        )
    if not items:
        raise RuntimeError("historical labels empty")
    man = S1Manifest(
        source="historical",
        items=items,
        fingerprints={"historical_dead_labels_csv": fp},
        design="retrospective",
        n_pairs=0,
        discovery_families=sorted({m.family_id for m in items}),
        evaluation_families=[],
        git_commit=git_commit() or "UNKNOWN",
        notes={
            "programs_embedded": sum(1 for m in items if m.program.strip()),
            "n_items": len(items),
            "extract_requires_nonempty_program": True,
            "enrichment_required": True,
        },
    )
    # Programs are empty until enrich_historical_manifest; skip validate here.
    return man


def build_val_c_stub_manifest() -> S1Manifest:
    """Feasibility stub only — zero items; validate() would fail for extract.

    Callers must not run production extract on Val-C until approval + freeze.
    """
    return S1Manifest(
        source="val_c",
        items=[],  # intentional — extract must refuse
        fingerprints={"val_c_status": "PROPOSED_NO_ITEMS"},
        design="prospective_validation",
        n_pairs=0,
        discovery_families=[],
        evaluation_families=[],
        git_commit=git_commit() or "UNKNOWN",
        notes={
            "status": "PROPOSED",
            "do_not_generate_or_inspect_outcomes": True,
            "see": "research/phase2/S1_PRODUCTION_SPEC.md",
        },
    )


def build_manifest(
    source: str,
    *,
    design: str = "pilot",
    max_items: int | None = None,
    enrich_historical: bool = True,
    exclude_pilot_families: bool = False,
    pilot_manifest_path: Path | None = None,
    verify_oracles: bool = True,
) -> S1Manifest:
    if source == "counterfactual":
        man = build_counterfactual_manifest(design=design)
    elif source == "panel_a":
        man = build_panel_manifest("panel_a", max_items=max_items)
    elif source == "panel_b":
        man = build_panel_manifest("panel_b", max_items=max_items)
    elif source == "historical":
        man = build_historical_manifest()
        if enrich_historical:
            from rc.exp.phase2.s1_enrich import enrich_historical_manifest

            man = enrich_historical_manifest(man)
    elif source == "val_c":
        return build_val_c_stub_manifest()
    else:
        raise ValueError(f"unknown source {source!r}")

    if exclude_pilot_families and source == "counterfactual" and design != "pilot":
        from rc.exp.phase2.s1_enrich import exclude_families, pilot_family_ids_from_manifest

        if pilot_manifest_path is None:
            raise ValueError("exclude_pilot_families requires pilot_manifest_path")
        pilot = load_manifest(pilot_manifest_path)
        man = exclude_families(
            man,
            pilot_family_ids_from_manifest(pilot),
            note="exclude engineering-pilot families from scientific production",
        )

    if verify_oracles and source == "counterfactual":
        from rc.exp.phase2.s1_oracle import verify_manifest_oracles

        man.notes["oracle_verification"] = verify_manifest_oracles(man.items)
    return man


def manifest_to_dict(man: S1Manifest) -> dict[str, Any]:
    return {
        "source": man.source,
        "design": man.design,
        "n_pairs": man.n_pairs,
        "n_items": len(man.items),
        "fingerprints": man.fingerprints,
        "discovery_families": man.discovery_families,
        "evaluation_families": man.evaluation_families,
        "git_commit": man.git_commit,
        "notes": man.notes,
        "items": [asdict(it) for it in man.items],
    }


def write_manifest(man: S1Manifest, path: Path) -> Path:
    if man.source != "val_c":
        man.validate()
    _write_atomic_json(path, manifest_to_dict(man))
    return path


def load_manifest(path: Path, *, allow_empty_val_c: bool = False) -> S1Manifest:
    if not path.is_file():
        raise FileNotFoundError(f"manifest required: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = [ManifestItem(**row) for row in raw["items"]]
    man = S1Manifest(
        source=str(raw["source"]),
        items=items,
        fingerprints=dict(raw["fingerprints"]),
        design=str(raw.get("design") or ""),
        n_pairs=int(raw.get("n_pairs") or 0),
        discovery_families=list(raw.get("discovery_families") or []),
        evaluation_families=list(raw.get("evaluation_families") or []),
        git_commit=str(raw.get("git_commit") or ""),
        notes=dict(raw.get("notes") or {}),
    )
    if man.source == "val_c" and allow_empty_val_c and not man.items:
        return man
    man.validate()
    return man


def verify_fingerprints(man: S1Manifest, *, recompute_counterfactual: bool = True) -> dict[str, bool]:
    """Re-check fingerprints; raise on mismatch for file-backed sources."""
    ok: dict[str, bool] = {}
    if man.source in PANEL_ITEMS:
        key = f"{man.source}_items_jsonl_zst"
        got = fingerprint_path(PANEL_ITEMS[man.source])
        exp = man.fingerprints.get(key)
        if exp != got:
            raise RuntimeError(f"fingerprint mismatch {key}: manifest={exp} disk={got}")
        ok[key] = True
    if man.source == "historical":
        key = "historical_dead_labels_csv"
        got = fingerprint_path(HIST_LABELS)
        exp = man.fingerprints.get(key)
        if exp != got:
            raise RuntimeError(f"fingerprint mismatch {key}")
        ok[key] = True
    if man.source == "counterfactual" and recompute_counterfactual:
        canon = json.dumps(
            [asdict(m) for m in sorted(man.items, key=lambda x: x.item_id)],
            sort_keys=True,
            separators=(",", ":"),
        )
        got = hashlib.sha256(canon.encode()).hexdigest()
        exp = man.fingerprints.get("counterfactual_items_sha256")
        if exp != got:
            raise RuntimeError("counterfactual items fingerprint mismatch")
        ok["counterfactual_items_sha256"] = True
    if man.source == "val_c":
        ok["val_c_sealed"] = False
    return ok
