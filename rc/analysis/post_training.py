"""Post-training interchange labels (design E5A, Prakash et al. CMAP 2402.14811).

Each scored triad is labelled by ``rc.analysis.triad_rule`` from the program's executed predictions.
The label is one of value, instruction, binding, none, unmatched. Shares are family means
(families weighted equally). Trained minus base, and BIND minus SHUF and BIND minus NEUTRAL, use a
family bootstrap. H-PT1, H-PT2 and H-PT3 in ``prereg/post_training.md`` are decided from those
numbers. The margin is proposed and the PI prediction is not filled in here.

Records are JSON objects, one triad each:

    arm: base | BIND | SHUF | NEUTRAL
    seed: null for base, an int for a trained arm
    family_id, unit_id, label
    direction: within (default) | base_into_trained | trained_into_base

``within`` is the model's own donor patch at the frozen site (``rc e2 test --adapter``).
The other two directions are cross-model patches (``rc e2 cmap``). Hypotheses use ``within`` only.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from rc.analysis.stats import MIN_CLUSTERS, family_bootstrap, paired_seed_ci, tost
from rc.analysis.triad_rule import LABELS
from rc.common.manifest import ROOT

ARMS = ("base", "BIND", "SHUF", "NEUTRAL")
TRAINED_ARMS = ("BIND", "SHUF", "NEUTRAL")
DIRECTIONS = ("within", "base_into_trained", "trained_into_base")
PRIMARY_LABELS = ("value", "instruction", "binding", "none")
# Proposed, same size as the G2 recovery bar (design E4). PENDING-PI. Not a result.
PROPOSED_MARGIN = 0.05
HYPOTHESES = ("H-PT1", "H-PT2", "H-PT3")


def stats_defaults(root: Path = ROOT) -> dict[str, Any]:
    """Bootstrap settings from prereg/thresholds.yaml, plus the proposed share margin."""
    path = Path(root) / "prereg" / "thresholds.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}
    stats = (data or {}).get("stats") or {}
    return dict(
        n_boot=int(stats.get("n_boot", 10000)),
        alpha=float(stats.get("alpha", 0.05)),
        min_families=int(stats.get("min_families", MIN_CLUSTERS)),
        margin=PROPOSED_MARGIN,
    )


def _seed_of(arm: str, seed: Any) -> int | None:
    if arm == "base":
        if seed is not None:
            raise ValueError("base has one distribution; seed must be null")
        return None
    if isinstance(seed, bool) or seed is None:
        raise ValueError(f"{arm} needs an integer seed")
    if isinstance(seed, float):
        if not seed.is_integer():
            raise ValueError(f"{arm} seed must be an integer")
        seed = int(seed)
    if not isinstance(seed, int):
        raise ValueError(f"{arm} seed must be an integer")
    return seed


def normalize(record: Mapping[str, Any]) -> dict[str, Any]:
    """Check one triad record and fill direction."""
    arm = record.get("arm")
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    label = record.get("label")
    if label not in LABELS:
        raise ValueError(f"label must be one of {LABELS}")
    direction = record.get("direction") or "within"
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}")
    family_id, unit_id = record.get("family_id"), record.get("unit_id")
    if not family_id or not unit_id:
        raise ValueError("family_id and unit_id are required")
    out: dict[str, Any] = dict(
        arm=str(arm), seed=_seed_of(str(arm), record.get("seed")), family_id=str(family_id),
        unit_id=str(unit_id), label=str(label), direction=str(direction),
    )
    for key in ("tf_label", "model", "adapter", "site"):
        if record.get(key) is not None:
            out[key] = record[key]
    if "gen_values" in record:
        out["gen_values"] = [None if v is None else int(v) for v in record["gen_values"]]
    return out


def from_e2_rows(
    rows: Iterable[Mapping[str, Any]], *, arm: str, seed: int | None, direction: str = "within",
) -> list[dict[str, Any]]:
    """Tag targeted rows from an E2 ``labels`` table (free-generation label) as post-training records."""
    out = []
    for row in rows:
        if row.get("condition", "targeted") != "targeted":
            continue
        if "gen_label" not in row:
            continue
        out.append(normalize(dict(
            arm=arm, seed=seed, family_id=row["family_id"], unit_id=row["unit_id"],
            label=row["gen_label"], direction=direction,
        )))
    return out


def dump_records(path: str | Path, records: Sequence[Mapping[str, Any]]) -> Path:
    """Write normalized records as JSONL. Refuses to overwrite."""
    dest = Path(path)
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(normalize(r), sort_keys=True) for r in records]
    dest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return dest


def load_records(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    """Read JSONL files. Blank lines are ignored."""
    out: list[dict[str, Any]] = []
    for path in paths:
        text = Path(path).read_text(encoding="utf-8")
        for line in text.splitlines():
            if line.strip():
                out.append(normalize(json.loads(line)))
    return out


def family_mean_share(labels: Sequence[str], families: Sequence[Any], label: str) -> float:
    """Mean across families of the within-family share of ``label``. Empty input is nan."""
    if label not in LABELS:
        raise ValueError(f"unknown label {label!r}")
    v = np.asarray([1.0 if lab == label else 0.0 for lab in labels], dtype=float)
    f = np.asarray(list(families))
    if len(v) == 0:
        return float("nan")
    if v.shape != f.shape:
        raise ValueError("labels and families must be the same length")
    return float(np.mean([v[f == fam].mean() for fam in np.unique(f)]))


def label_distribution(labels: Sequence[str], families: Sequence[Any]) -> dict[str, Any]:
    """Family-mean share of every label. Unmatched stays in the denominator, so the shares sum to 1."""
    shares = {k: family_mean_share(labels, families, k) for k in LABELS}
    return dict(
        shares=shares, n_units=len(list(labels)), n_families=len(set(families)),
        primary=_primary(shares),
    )


def _primary(shares: Mapping[str, float]) -> str:
    """Largest family-mean share among value, instruction, binding, none. Ties break in that order."""
    return max(PRIMARY_LABELS, key=lambda k: (shares[k], -PRIMARY_LABELS.index(k)))


def _aligned(a: Mapping[str, Mapping[str, Any]], b: Mapping[str, Mapping[str, Any]]) -> tuple[list[str], list[str], list[str]]:
    """Parallel labels for the same unit ids. Raises when the unit sets differ."""
    if set(a) != set(b):
        raise ValueError("comparisons need the same unit ids on both sides")
    units = sorted(set(a))
    for uid in units:
        if a[uid]["family_id"] != b[uid]["family_id"]:
            raise ValueError(f"unit {uid} has two family ids")
    return (
        [str(a[uid]["label"]) for uid in units],
        [str(b[uid]["label"]) for uid in units],
        [str(a[uid]["family_id"]) for uid in units],
    )


def _score(labels_a: Sequence[str], labels_b: Sequence[str], label: str) -> np.ndarray:
    return np.asarray([1.0 if x == label else 0.0 for x in labels_a], dtype=float) - np.asarray(
        [1.0 if x == label else 0.0 for x in labels_b], dtype=float
    )


def share_difference(
    labels_a: Sequence[str], labels_b: Sequence[str], families: Sequence[Any], label: str, *,
    n_boot: int, seed: int, alpha: float, min_families: int,
) -> dict[str, Any]:
    """Family-bootstrap of 1[A = label] - 1[B = label], families weighted equally."""
    boot = family_bootstrap(
        _score(labels_a, labels_b, label), families, n_boot=n_boot, seed=seed, alpha=alpha,
        weighting="family", min_families=min_families,
    )
    return dict(label=label, estimate=boot["estimate"], lo=boot["lo"], hi=boot["hi"],
                interval_ok=boot["interval_ok"], n_families=boot["n_families"], n_items=boot["n_items"])


def _directed(diff: Mapping[str, Any], margin: float) -> bool:
    """Point estimate at least ``margin`` and the 95% interval entirely above 0."""
    lo = diff["lo"]
    return bool(diff["interval_ok"] and diff["estimate"] >= margin and lo is not None and lo > 0)


def _buckets(records: Sequence[Mapping[str, Any]], direction: str) -> dict[tuple[str, int | None], dict[str, Mapping[str, Any]]]:
    out: dict[tuple[str, int | None], dict[str, Mapping[str, Any]]] = {}
    families: dict[str, str] = {}
    for record in records:
        if record["direction"] != direction:
            continue
        key = (str(record["arm"]), record["seed"])
        bucket = out.setdefault(key, {})
        uid = str(record["unit_id"])
        if uid in bucket:
            raise ValueError(f"duplicate {direction} {record['arm']} seed {record['seed']} unit {uid}")
        fam = str(record["family_id"])
        if uid in families and families[uid] != fam:
            raise ValueError(f"unit {uid} has two family ids")
        families[uid] = fam
        bucket[uid] = record
    return out


def _dist_of(bucket: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    units = sorted(bucket)
    return label_distribution([str(bucket[u]["label"]) for u in units], [str(bucket[u]["family_id"]) for u in units])


def _try_align(
    left: Mapping[str, Mapping[str, Any]], right: Mapping[str, Mapping[str, Any]],
) -> tuple[list[str], list[str], list[str]] | None:
    if set(left) != set(right) or not left:
        return None
    return _aligned(left, right)


def _contrasts_for(
    left: Mapping[str, Mapping[str, Any]], right: Mapping[str, Mapping[str, Any]], *,
    n_boot: int, seed: int, alpha: float, min_families: int,
) -> dict[str, Any] | None:
    aligned = _try_align(left, right)
    if aligned is None:
        return None
    a, b, families = aligned
    return {
        label: share_difference(a, b, families, label, n_boot=n_boot, seed=seed, alpha=alpha, min_families=min_families)
        for label in LABELS
    }


def _equivalence(
    arm_seeds: Sequence[Mapping[str, Mapping[str, Any]]], base: Mapping[str, Mapping[str, Any]], *,
    margin: float, alpha: float, min_families: int,
) -> dict[str, Any]:
    """TOST of BIND (seeds averaged inside each triad) minus base, one mean per family, every label."""
    if not arm_seeds or any(set(one) != set(base) for one in arm_seeds):
        return dict(equivalent=False, reason="unit mismatch between BIND and base", by_label={})
    if len({r["family_id"] for r in base.values()}) < min_families:
        return dict(equivalent=False, reason=f"fewer than {min_families} families", by_label={})
    by_label = {}
    units = sorted(base)
    families = [str(base[u]["family_id"]) for u in units]
    ok = True
    for label in LABELS:
        scores = []
        for uid in units:
            arm_mean = float(np.mean([1.0 if seed[uid]["label"] == label else 0.0 for seed in arm_seeds]))
            base_bit = 1.0 if base[uid]["label"] == label else 0.0
            scores.append(arm_mean - base_bit)
        result = tost(scores, -margin, margin, alpha=alpha, families=families)
        by_label[label] = dict(mean=result["mean"], p=result["p"], equivalent=result["equivalent"],
                               lo=result["lo"], hi=result["hi"], n=result["n"])
        ok = ok and bool(result["equivalent"])
    return dict(equivalent=ok, reason="" if ok else "TOST not inside the margin for every label", by_label=by_label)


def _paired_increase(
    bind_means: Sequence[float], other_means: Sequence[float], margin: float, alpha: float,
) -> dict[str, Any]:
    """Paired-seed interval of per-seed family-mean differences. One seed: not applied."""
    if len(bind_means) < 2:
        return dict(applied=False, ok=True, n=len(bind_means), mean=None, lo=None, hi=None)
    interval = paired_seed_ci(bind_means, other_means, alpha=alpha)
    ok = interval["lo"] is not None and interval["lo"] > 0 and interval["mean"] >= margin
    return dict(applied=True, ok=ok, n=interval["n"], mean=interval["mean"], lo=interval["lo"], hi=interval["hi"])


def _hypothesis(
    buckets: Mapping[tuple[str, int | None], Mapping[str, Mapping[str, Any]]], *,
    margin: float, n_boot: int, seed: int, alpha: float, min_families: int,
) -> dict[str, Any]:
    """H-PT1, H-PT2, H-PT3 on within-model rows. Exactly one of them can be supported."""
    base = buckets.get(("base", None))
    bind_seeds = sorted(s for arm, s in buckets if arm == "BIND" and isinstance(s, int))
    blocked: list[str] = []
    if base is None:
        blocked.append("no base rows")
    if not bind_seeds:
        blocked.append("no BIND rows")
    if blocked:
        return dict(
            **dict.fromkeys(HYPOTHESES, False), supported="inconclusive", blocked_by=blocked, detail={},
        )

    assert base is not None
    base_dist = _dist_of(base)
    p = base_dist["primary"]
    per_seed: list[dict[str, Any]] = []
    bind_buckets = []
    for s in bind_seeds:
        bind = buckets[("BIND", s)]
        bind_buckets.append(bind)
        shuf = buckets.get(("SHUF", s))
        neutral = buckets.get(("NEUTRAL", s))
        versus_base = _contrasts_for(bind, base, n_boot=n_boot, seed=seed, alpha=alpha, min_families=min_families)
        versus_shuf = None if shuf is None else _contrasts_for(
            bind, shuf, n_boot=n_boot, seed=seed + 1, alpha=alpha, min_families=min_families)
        versus_neutral = None if neutral is None else _contrasts_for(
            bind, neutral, n_boot=n_boot, seed=seed + 2, alpha=alpha, min_families=min_families)
        per_seed.append(dict(
            seed=s, distribution=_dist_of(bind), versus_base=versus_base, versus_SHUF=versus_shuf,
            versus_NEUTRAL=versus_neutral,
        ))

    def increase(row: Mapping[str, Any], which: str, label: str) -> bool:
        table = row[which]
        return table is not None and _directed(table[label], margin)

    q_values = [row["distribution"]["primary"] for row in per_seed]
    same_q = len(set(q_values)) == 1
    q = q_values[0] if same_q else None
    paired = all(row["versus_SHUF"] is not None and row["versus_NEUTRAL"] is not None for row in per_seed)

    def all_increases(label: str) -> bool:
        return all(
            increase(row, "versus_base", label) and increase(row, "versus_SHUF", label)
            and increase(row, "versus_NEUTRAL", label)
            for row in per_seed
        )

    def seed_interval(label: str, arm: str) -> dict[str, Any]:
        means_bind = []
        means_other = []
        for row in per_seed:
            other = buckets[(arm, row["seed"])]
            means_bind.append(row["distribution"]["shares"][label])
            means_other.append(_dist_of(other)["shares"][label])
        return _paired_increase(means_bind, means_other, margin, alpha)

    h1 = bool(
        p in ("value", "instruction", "binding") and same_q and q == p and paired and all_increases(p)
        and seed_interval(p, "SHUF")["ok"] and seed_interval(p, "NEUTRAL")["ok"]
    )
    h2 = bool(
        same_q and q is not None and q != p and q in ("value", "instruction", "binding") and paired
        and all_increases(q) and seed_interval(q, "SHUF")["ok"] and seed_interval(q, "NEUTRAL")["ok"]
    )
    equiv = _equivalence(bind_buckets, base, margin=margin, alpha=alpha, min_families=min_families)
    h3 = bool(equiv["equivalent"])
    flags = {"H-PT1": h1, "H-PT2": h2, "H-PT3": h3}
    n_true = sum(flags.values())
    supported = next(name for name, flag in flags.items() if flag) if n_true == 1 else "inconclusive"
    if not paired and not h3:
        blocked.append("a BIND seed is missing SHUF or NEUTRAL (attrition blocks H-PT1 and H-PT2)")
    if base_dist["n_families"] < min_families:
        blocked.append(f"fewer than {min_families} families")
    if n_true == 0:
        blocked.append("no hypothesis met its numeric result")
    if n_true > 1:
        blocked.append("more than one hypothesis met its numeric result")
    return dict(
        **flags, supported=supported, blocked_by=blocked,
        detail=dict(
            base_primary=p, bind_primary=q, per_seed=per_seed, equivalence=equiv,
            paired_seeds={
                "SHUF": seed_interval(p if h1 else (q or p), "SHUF") if paired else None,
                "NEUTRAL": seed_interval(p if h1 else (q or p), "NEUTRAL") if paired else None,
            },
        ),
    )


def summarize(
    records: Sequence[Mapping[str, Any]], *, margin: float = PROPOSED_MARGIN, n_boot: int = 10000,
    seed: int = 0, alpha: float = 0.05, min_families: int = MIN_CLUSTERS,
) -> dict[str, Any]:
    """Distributions, trained-minus-base intervals, arm contrasts, and the hypothesis call.

    Hypotheses are evaluated on ``direction=within``. Other directions are reported only.
    """
    normalized = [normalize(r) for r in records]
    by_direction: dict[str, Any] = {}
    present = {r["direction"] for r in normalized}
    for direction in DIRECTIONS:
        if direction not in present:
            continue
        buckets = _buckets(normalized, direction)
        def _order(key: tuple[str, int | None]) -> tuple[int, str, int]:
            arm, seed_i = key
            return (0 if arm == "base" else 1, arm, -1 if seed_i is None else seed_i)

        distributions = {
            "base" if seed_i is None else f"{arm}-s{seed_i}": _dist_of(bucket)
            for (arm, seed_i), bucket in sorted(buckets.items(), key=lambda kv: _order(kv[0]))
        }
        base = buckets.get(("base", None))
        trained_minus_base: dict[str, Any] = {}
        if base is not None:
            for (arm, seed_i), bucket in buckets.items():
                if arm == "base":
                    continue
                name = f"{arm}-s{seed_i}"
                trained_minus_base[name] = _contrasts_for(
                    bucket, base, n_boot=n_boot, seed=seed, alpha=alpha, min_families=min_families,
                )
        block: dict[str, Any] = dict(distributions=distributions, trained_minus_base=trained_minus_base)
        if direction == "within":
            block["hypothesis"] = _hypothesis(
                buckets, margin=margin, n_boot=n_boot, seed=seed, alpha=alpha, min_families=min_families,
            )
        by_direction[direction] = block
    hypothesis = by_direction.get("within", {}).get("hypothesis") or dict(
        **dict.fromkeys(HYPOTHESES, False), supported="inconclusive", blocked_by=["no within-model rows"], detail={},
    )
    return dict(
        status="proposed", margin=margin, alpha=alpha, n_boot=n_boot, min_families=min_families,
        weighting="family", by_direction=by_direction, hypothesis=hypothesis,
    )


def write_report(records: Sequence[Mapping[str, Any]], out: str | Path, **kwargs: Any) -> Path:
    """Write ``summary.json``. Bootstrap settings default to ``stats_defaults`` when not passed."""
    settings = stats_defaults()
    settings.update(kwargs)
    summary = summarize(records, **settings)
    dest = Path(out)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return path


def dry_run_cost(paths: Iterable[str | Path]) -> str:
    """Count records without scoring. Analysis is offline: 0 GPU hours."""
    n = 0
    arms: set[str] = set()
    directions: set[str] = set()
    families: set[str] = set()
    for record in load_records(paths):
        n += 1
        arms.add(str(record["arm"]))
        directions.add(str(record["direction"]))
        families.add(str(record["family_id"]))
    return (
        f"records={n} families={len(families)} arms={sorted(arms)} directions={sorted(directions)} "
        "gpu_hours=0.00 rupees=0 (labels already scored by program execution; no model load)"
    )
