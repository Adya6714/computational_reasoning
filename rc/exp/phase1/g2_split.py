"""Shared family-disjoint status-direction split for G2 and G2n1.

Construction (deterministic):
1. Fit pool = units with tier in FIT_TIERS (default T2/T3).
2. Shuffle unique fit-pool family_ids with ``random.Random(seed)``.
3. Hold ≈ second half of families; train = fit-pool units outside hold.
4. Eval = all units whose family_id is in hold (any tier present in ``units``),
   sorted by (family_id, pair_id, pair_role, item_id).
5. Optional ``max_eval`` truncates by complete families in that order (no first-N
   load-order bias). ``max_eval is None`` / ``<= 0`` keeps the full holdout.

Fail closed: empty fit pool, fewer than two fit families, empty train or eval,
train/eval family overlap, or train missing live/dead roles. No silent reuse of
training units for evaluation.

Matched G2 ↔ G2n1 evaluation: pass the same ``seed`` / ``max_eval``, or pin
``eval_item_ids`` from a prior split manifest so both runs share IDs and the
same train families for status fitting.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

FIT_TIERS = ("T2", "T3")
# Compute default only. Design plan_cells targets n_dead_pairs=n_note_items=160;
# full family-holdout on exec_status_v3 early tiers is ~198 units (seed=0).
DEFAULT_MAX_EVAL = 40

# Scientifically intentional G2 vs G2n1 differences (not bugs).
INTENTIONAL_DIFFERENCES: dict[str, str] = {
    "status_fit_site": "Both fit LIVE−DEAD status at assignment residuals on train families.",
    "status_transfer_site": (
        "G2 steers dead items at condition/note span (fallback assign) and live at assign; "
        "G2n1 status/random arms use the same rule when match_g2_sites=True (default). "
        "Direct status-transfer comparisons are valid under that match."
    ),
    "cvp_copy_transfer_site": (
        "G2n1 context-vs-prior and copy-suppress arms always steer at assign (last-token fit "
        "on rule-labelled text). Not comparable to G2 note-site status transfer."
    ),
    "alphas": (
        "G2 alphas=(0,0.5,1,2,4); G2n1 alphas=(0,1,2). Shared contrast subset is (0,1,2); "
        "G2-only 0.5/4 are intentional dose-response probes."
    ),
    "arms": "G2n1 adds context_vs_prior and copy_suppress direction arms absent from G2.",
}


class SplitError(RuntimeError):
    """Cannot construct a scientifically valid family-disjoint split."""


def stable_int_seed(*parts: Any) -> int:
    """Process-independent non-negative seed from SHA-256 (lower 63 bits)."""
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:16], 16) % (2**63)


def fingerprint_ids(ids: Sequence[str]) -> str:
    blob = "\n".join(sorted(str(i) for i in ids)).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def direction_fingerprint(directions: Mapping[int, Any]) -> str:
    """Stable digest of layer→vector map (float64 little-endian bytes)."""
    import numpy as np

    parts: list[str] = []
    for layer in sorted(directions):
        arr = np.ascontiguousarray(np.asarray(directions[layer], dtype=np.float64).ravel())
        parts.append(f"{layer}:{hashlib.sha256(arr.tobytes()).hexdigest()[:16]}")
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


def unit_sort_key(u: Any) -> tuple[str, str, str, str]:
    return (
        str(getattr(u, "family_id", "") or ""),
        str(getattr(u, "pair_id", "") or ""),
        str(getattr(u, "pair_role", "") or ""),
        str(getattr(u, "item_id", "") or ""),
    )


def _family_id(u: Any) -> str:
    return str(getattr(u, "family_id", "") or "")


def _item_id(u: Any) -> str:
    return str(getattr(u, "item_id", "") or "")


def _role_counts(units: Sequence[Any]) -> dict[str, int]:
    return dict(Counter(str(getattr(u, "pair_role", "") or "") for u in units))


def _tier_counts(units: Sequence[Any]) -> dict[str, int]:
    return dict(Counter(str(getattr(u, "tier", "") or "") for u in units))


def _truncate_by_complete_families(units: list[Any], max_eval: int) -> list[Any]:
    """Keep whole families in sorted order until adding another would exceed max_eval."""
    if max_eval <= 0 or len(units) <= max_eval:
        return list(units)
    by_fam: dict[str, list[Any]] = {}
    order: list[str] = []
    for u in units:
        fid = _family_id(u)
        if fid not in by_fam:
            by_fam[fid] = []
            order.append(fid)
        by_fam[fid].append(u)
    chosen: list[Any] = []
    for fid in order:
        block = by_fam[fid]
        if chosen and len(chosen) + len(block) > max_eval:
            break
        if not chosen and len(block) > max_eval:
            # Single family larger than budget: take sorted head (still deterministic).
            return block[:max_eval]
        chosen.extend(block)
        if len(chosen) >= max_eval:
            break
    if not chosen:
        raise SplitError(f"max_eval={max_eval} left evaluation empty after family truncation")
    return chosen


@dataclass(frozen=True)
class StatusSplit:
    train: tuple[Any, ...]
    eval: tuple[Any, ...]
    hold_families: tuple[str, ...]
    train_families: tuple[str, ...]
    seed: int
    max_eval: int | None
    fit_tiers: tuple[str, ...]
    split_fingerprint: str
    eval_item_ids: tuple[str, ...]
    train_item_ids: tuple[str, ...]

    def overlap_item_ids(self) -> list[str]:
        return sorted(set(self.train_item_ids) & set(self.eval_item_ids))

    def overlap_families(self) -> list[str]:
        return sorted(set(self.train_families) & set(self.hold_families))

    def manifest(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "max_eval": self.max_eval,
            "fit_tiers": list(self.fit_tiers),
            "hold_families": list(self.hold_families),
            "train_families": list(self.train_families),
            "train_item_ids": list(self.train_item_ids),
            "eval_item_ids": list(self.eval_item_ids),
            "split_fingerprint": self.split_fingerprint,
            "n_train": len(self.train),
            "n_eval": len(self.eval),
            "n_train_families": len(self.train_families),
            "n_eval_families": len(self.hold_families),
            "intentional_differences": dict(INTENTIONAL_DIFFERENCES),
        }

    def audit_counts(self) -> dict[str, Any]:
        return {
            "n_train": len(self.train),
            "n_eval": len(self.eval),
            "n_train_families": len(self.train_families),
            "n_eval_families": len({_family_id(u) for u in self.eval}),
            "train_eval_item_overlap": len(self.overlap_item_ids()),
            "train_eval_family_overlap": len(self.overlap_families()),
            "train_role_counts": _role_counts(self.train),
            "eval_role_counts": _role_counts(self.eval),
            "train_tier_counts": _tier_counts(self.train),
            "eval_tier_counts": _tier_counts(self.eval),
            "eval_item_id_fingerprint": fingerprint_ids(self.eval_item_ids),
            "train_item_id_fingerprint": fingerprint_ids(self.train_item_ids),
            "split_fingerprint": self.split_fingerprint,
            "seed": self.seed,
            "max_eval": self.max_eval,
        }


def parse_max_eval(raw: Any, default: int | None = DEFAULT_MAX_EVAL) -> int | None:
    """None / 'all' / <=0 → full holdout; otherwise positive int."""
    if raw is None:
        return default
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in {"", "all", "full", "none"}:
            return None
        return int(s)
    n = int(raw)
    return None if n <= 0 else n


def family_disjoint_status_split(
    units: Sequence[Any],
    *,
    seed: int = 0,
    fit_tiers: Sequence[str] = FIT_TIERS,
    max_eval: int | None = DEFAULT_MAX_EVAL,
    eval_item_ids: Sequence[str] | None = None,
    require_live_dead_train: bool = True,
) -> StatusSplit:
    """Build a family-disjoint status train/eval split. Raises SplitError on failure."""
    units = list(units)
    if not units:
        raise SplitError("no units available for status split")
    tiers = tuple(str(t) for t in fit_tiers)
    fit_units = [u for u in units if str(getattr(u, "tier", "") or "") in set(tiers)]
    if not fit_units:
        raise SplitError(f"no units in fit tiers {tiers}; refusing non-disjoint fallback")

    fams = sorted({_family_id(u) for u in fit_units if _family_id(u)})
    if len(fams) < 2:
        raise SplitError(
            f"need ≥2 fit-tier families for disjoint split; got {len(fams)}. "
            "Refusing to reuse training families for evaluation."
        )

    rng = random.Random(int(seed))
    shuffled = list(fams)
    rng.shuffle(shuffled)
    hold = set(shuffled[len(shuffled) // 2 :])
    train_fams = set(shuffled[: len(shuffled) // 2])
    if not hold or not train_fams:
        raise SplitError("family shuffle produced empty train or hold set")

    train = sorted(
        [u for u in fit_units if _family_id(u) in train_fams],
        key=unit_sort_key,
    )
    if not train:
        raise SplitError("train set empty after family split; refusing fallback")

    if require_live_dead_train:
        roles = {str(getattr(u, "pair_role", "") or "") for u in train}
        if "live" not in roles or "dead" not in roles:
            raise SplitError(f"train set missing live/dead roles: {sorted(roles)}")

    by_id = {_item_id(u): u for u in units}
    if eval_item_ids is not None:
        wanted = [str(i) for i in eval_item_ids]
        missing = [i for i in wanted if i not in by_id]
        if missing:
            raise SplitError(f"eval_item_ids not in units: {missing[:5]}")
        eval_units = [by_id[i] for i in wanted]
        eval_fams = {_family_id(u) for u in eval_units}
        if eval_fams & train_fams:
            raise SplitError(
                f"pinned eval_item_ids overlap train families: {sorted(eval_fams & train_fams)[:5]}"
            )
        # Hold families for the manifest are the eval families (may be a subset of split hold).
        hold = eval_fams
    else:
        eval_units = sorted(
            [u for u in units if _family_id(u) in hold],
            key=unit_sort_key,
        )
        if not eval_units:
            raise SplitError("evaluation set empty after family holdout; refusing train reuse")
        if max_eval is not None:
            eval_units = _truncate_by_complete_families(eval_units, int(max_eval))

    if set(train_fams) & {_family_id(u) for u in eval_units}:
        raise SplitError("train/eval family overlap after construction")
    train_ids = tuple(_item_id(u) for u in train)
    eval_ids = tuple(_item_id(u) for u in eval_units)
    if set(train_ids) & set(eval_ids):
        raise SplitError("train/eval item_id overlap")

    hold_sorted = tuple(sorted(hold))
    train_fam_sorted = tuple(sorted(train_fams))
    fp = fingerprint_ids(
        [
            f"seed={int(seed)}",
            f"max_eval={max_eval}",
            f"tiers={','.join(tiers)}",
            "hold:" + ",".join(hold_sorted),
            "train:" + ",".join(train_ids),
            "eval:" + ",".join(eval_ids),
        ]
    )
    return StatusSplit(
        train=tuple(train),
        eval=tuple(eval_units),
        hold_families=hold_sorted,
        train_families=train_fam_sorted,
        seed=int(seed),
        max_eval=max_eval,
        fit_tiers=tiers,
        split_fingerprint=fp,
        eval_item_ids=eval_ids,
        train_item_ids=train_ids,
    )


def coverage_report(units: Sequence[Any], *, fit_tiers: Sequence[str] = FIT_TIERS) -> dict[str, Any]:
    """Describe available sample coverage (CPU dataset / fixtures)."""
    units = list(units)
    fit = [u for u in units if str(getattr(u, "tier", "") or "") in set(fit_tiers)]
    return {
        "n_units": len(units),
        "n_families": len({_family_id(u) for u in units}),
        "n_pairs": len({str(getattr(u, "pair_id", "") or "") for u in units}),
        "role_counts": _role_counts(units),
        "tier_counts": _tier_counts(units),
        "fit_tiers": list(fit_tiers),
        "n_fit_units": len(fit),
        "n_fit_families": len({_family_id(u) for u in fit}),
        "fit_role_counts": _role_counts(fit),
        "design_notes": {
            "g2_plan_n_dead_pairs": 160,
            "g2_plan_n_note_items": 160,
            "campaign_n_held_out": 160,
            "campaign_n_held_out_meaning": "AG held-out pairs, not G2 max_eval",
            "code_default_max_eval": DEFAULT_MAX_EVAL,
            "recommended_max_eval": "all (full family-holdout eval units)",
        },
    }


def dump_split_manifest(path: Any, split: StatusSplit) -> None:
    from pathlib import Path

    Path(path).write_text(json.dumps(split.manifest(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
