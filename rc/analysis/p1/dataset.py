"""Task 5: build and audit fresh P1 evaluation panels (CPU only, no model outputs)."""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import subprocess
import tempfile
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from rc.analysis.p1.paths import REPO_ROOT, AnalysisPaths, default_paths
from rc.gen.e0_items_v3 import templates_of
from rc.gen.exec_status_v3 import HOST_CONFIG, generate_exec_status_v3
from rc.gen.factors import load_config
from rc.gen.names import n_slots
from rc.gen.schema import FamilySpec
from rc.gen.splits import split_of_family, zstd_jsonl

TIERS = ["T0", "T1", "T2", "T3"]


def load_blocked_families(paths: AnalysisPaths) -> set[str]:
    """Families from original historical panels (item + stale trajectories)."""
    blocked: set[str] = set()
    for path in (paths.item_trajectories, paths.stale_trajectories):
        with path.open() as f:
            for row in csv.DictReader(f):
                blocked.add(row["family_id"])
    return blocked


def enumerate_family_space(distractors: Iterable[int]) -> dict[str, tuple[FamilySpec, str]]:
    host = load_config(HOST_CONFIG)
    templates = templates_of(host)
    slots = n_slots("dev")  # slot cardinality identical across pools
    out: dict[str, tuple[FamilySpec, str]] = {}
    for t, alias, d, cons, via, hops, slot in itertools.product(
        templates,
        ("alias", "copy"),
        list(distractors),
        ("FRESH", "SNAPSHOT"),
        (False, True),
        list(host.get("alias_hops", [1, 2])),
        range(slots),
    ):
        spec = FamilySpec(
            template_id=t,
            alias=alias,  # type: ignore[arg-type]
            distractors=int(d),
            consumer=cons,  # type: ignore[arg-type]
            via_call=via,
            alias_hops=int(hops),
            slot=int(slot),
        )
        out[spec.family_id] = (spec, split_of_family(spec.family_id))
    return out


def capacity_report(blocked: set[str]) -> dict[str, Any]:
    d01 = enumerate_family_space([0, 1])
    d25 = enumerate_family_space([2, 3, 4, 5])
    def unused(space: dict[str, tuple[FamilySpec, str]], split: str | None = None) -> int:
        return sum(
            1
            for fid, (_, sp) in space.items()
            if fid not in blocked and (split is None or sp == split)
        )
    return {
        "blocked_families": len(blocked),
        "panel_a_same_distribution": {
            "distractors": [0, 1],
            "dev_unused": unused(d01, "dev"),
            "train_unused": unused(d01, "train"),
            "test_unused_do_not_touch": unused(d01, "test"),
            "note": (
                "Original experiment families occupy nearly all d0–1 DEV capacity "
                f"({unused(d01, 'dev')} unused). Train-split unused families preserve the "
                "distractor range but use the train name pool (explicit replication namespace)."
            ),
        },
        "panel_b_harder_generalisation": {
            "distractors": [2, 3, 4, 5],
            "dev_unused": unused(d25, "dev"),
            "train_unused": unused(d25, "train"),
            "overlap_with_blocked": len(set(d25) & blocked),
            "note": "d2–5 families are structurally harder (more distractors); treat as distribution shift.",
        },
        "manufactured_novelty_forbidden": [
            "changing family hashes",
            "renaming variables",
            "changing numerical literals only",
            "relabelling existing skeletons",
        ],
    }


def _repo_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()


def _need_grid(n_per_tier: int, templates: list[str]) -> dict[tuple[str, str], int]:
    """Balanced tier×template quotas summing to n_per_tier per tier."""
    need: dict[tuple[str, str], int] = {}
    n_t = len(templates)
    for i, tier in enumerate(TIERS):
        for j, tmpl in enumerate(templates):
            base = n_per_tier // n_t
            extra = 1 if (j - 3 * i) % n_t < (n_per_tier % n_t) else 0
            need[(tier, tmpl)] = base + extra
    return need


def _oracle_ok(live: dict[str, Any], dead: dict[str, Any]) -> None:
    x, y = live["v3"], dead["v3"]
    assert x["executed"] and not y["executed"]
    assert x["printed"] == x["v"] == y["v"] != x["baseline"] == y["baseline"] == y["printed"]
    assert live["pair_id"] == dead["pair_id"]
    assert live["pair_role"] == "live" and dead["pair_role"] == "dead"
    assert live["item"]["family_id"] == dead["item"]["family_id"]


def build_panel(
    *,
    panel: str,
    split: str,
    distractors: list[int],
    pilot_pairs: int,
    main_pairs_per_tier: int,
    blocked: set[str],
    out_dir: Path,
    pilot_seed: int,
    main_seed: int,
    max_per_family: int = 3,
    max_batches: int = 24,
) -> dict[str, Any]:
    """Generate pilot and production panels without touching sealed test.

    ``exec_status_v3._host_cell`` hardcodes distractors ``(0, 1)``. For Panel B we
    temporarily wrap ``_pick_family`` so the distractor argument is redrawn from the
    requested range. The production generator definition is not modified.
    """
    if split == "test":
        raise ValueError("refusing sealed test split")
    import rc.gen.exec_status_v3 as esv3

    host = load_config(HOST_CONFIG)
    templates = templates_of(host)
    commit = _repo_commit()
    used = set(blocked)
    ids: set[str] = set()
    summary: dict[str, Any] = {
        "panel": panel,
        "split": split,
        "distractors": distractors,
        "distribution_class": "same" if distractors == [0, 1] else "shift",
        "parts": {},
    }
    gen_cfg: dict[str, Any] = {"tiers": TIERS}

    original_pick = esv3._pick_family

    def _pick_with_distractors(template, rng, cfg, spl, _d, hops):
        return original_pick(template, rng, cfg, spl, rng.choice(list(distractors)), hops)

    esv3._pick_family = _pick_with_distractors  # type: ignore[assignment]
    try:
        for part, n_per_tier, seed in (
            ("pilot", max(1, pilot_pairs // 4), pilot_seed),
            ("main", main_pairs_per_tier, main_seed),
        ):
            if part == "pilot":
                target_pairs = pilot_pairs
                base, rem = divmod(target_pairs, 4)
                per_tier = {t: base + (1 if i < rem else 0) for i, t in enumerate(TIERS)}
            else:
                per_tier = {t: n_per_tier for t in TIERS}

            need: dict[tuple[str, str], int] = {}
            for tier, n in per_tier.items():
                sub = _need_grid(n, templates)
                for (ti, tmpl), v in sub.items():
                    if ti == tier:
                        need[(tier, tmpl)] = v

            rows: list[dict[str, Any]] = []
            counts: Counter[tuple[str, str]] = Counter()
            fam_counts: Counter[str] = Counter()
            n_draw = max(per_tier.values()) + 40

            for batch in range(max_batches):
                with tempfile.TemporaryDirectory() as batch_td:
                    pool = generate_exec_status_v3(
                        gen_cfg,
                        out_dir=Path(batch_td),
                        n_per_tier=n_draw,
                        seed=seed + batch * 17,
                        split=split,
                        commit=commit,
                    ).records
                for live, dead in zip(pool[::2], pool[1::2], strict=True):
                    _oracle_ok(live, dead)
                    tier = live["v3"]["tier"]
                    tmpl = live["v3"]["host_template"]
                    key = (tier, tmpl)
                    fam = live["item"]["family_id"]
                    if key not in need or counts[key] >= need[key]:
                        continue
                    if fam in used and fam not in fam_counts:
                        continue
                    if fam_counts[fam] >= max_per_family:
                        continue
                    cell_d = int(live["item"]["cell"]["distractors"])
                    if cell_d not in distractors:
                        continue
                    if split_of_family(fam) != split:
                        continue
                    for z in (live, dead):
                        iid = z["item"]["item_id"]
                        if iid in ids:
                            raise AssertionError(f"duplicate item_id {iid}")
                        ids.add(iid)
                    counts[key] += 1
                    fam_counts[fam] += 1
                    used.add(fam)
                    rows.extend([live, dead])
                if counts == Counter(need):
                    break
            if counts != Counter(need):
                raise RuntimeError(
                    f"{panel}/{part}: failed to fill quotas after {max_batches} batches; "
                    f"have={dict(counts)} need={need}"
                )

            part_dir = out_dir / panel / part
            part_dir.mkdir(parents=True, exist_ok=True)
            (part_dir / "items.jsonl.zst").write_bytes(zstd_jsonl(rows))
            roster_path = part_dir / "roster.csv"
            with roster_path.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(
                    ["pair_id", "family_id", "tier", "template", "distractors", "live_id", "dead_id", "split"]
                )
                for live, dead in zip(rows[::2], rows[1::2], strict=True):
                    w.writerow(
                        [
                            live["pair_id"],
                            live["item"]["family_id"],
                            live["v3"]["tier"],
                            live["v3"]["host_template"],
                            live["item"]["cell"]["distractors"],
                            live["item"]["item_id"],
                            dead["item"]["item_id"],
                            split,
                        ]
                    )
            families = set(fam_counts)
            summary["parts"][part] = dict(
                pairs=len(rows) // 2,
                families=len(families),
                tier_counts={t: sum(c for (ti, _), c in counts.items() if ti == t) for t in TIERS},
                template_counts={tmpl: sum(c for (_, tm), c in counts.items() if tm == tmpl) for tmpl in templates},
                distractor_counts=dict(Counter(int(r["item"]["cell"]["distractors"]) for r in rows[::2])),
                family_ids_sha256=hashlib.sha256("\n".join(sorted(families)).encode()).hexdigest(),
                items_sha256=_sha256(part_dir / "items.jsonl.zst"),
                roster_sha256=_sha256(roster_path),
            )
            used.update(families)
    finally:
        esv3._pick_family = original_pick  # type: ignore[assignment]

    (out_dir / panel / "build_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_panel(panel_dir: Path, blocked: set[str], sealed_hint: str = "test") -> dict[str, Any]:
    """Verify oracle properties, uniqueness, and leakage for a built panel."""
    import zstandard

    issues: list[str] = []
    stats: dict[str, Any] = {}
    all_item_ids: set[str] = set()
    all_pair_ids: set[str] = set()
    part_families: dict[str, set[str]] = {}
    for part in ("pilot", "main"):
        items_path = panel_dir / part / "items.jsonl.zst"
        if not items_path.exists():
            issues.append(f"missing {items_path}")
            continue
        raw = zstandard.ZstdDecompressor().decompress(items_path.read_bytes())
        rows = [json.loads(line) for line in raw.decode().splitlines() if line]
        assert len(rows) % 2 == 0
        families: set[str] = set()
        for live, dead in zip(rows[::2], rows[1::2], strict=True):
            try:
                _oracle_ok(live, dead)
            except AssertionError as exc:
                issues.append(f"oracle {live['pair_id']}: {exc}")
            for z in (live, dead):
                iid = z["item"]["item_id"]
                if iid in all_item_ids:
                    issues.append(f"duplicate item_id {iid}")
                all_item_ids.add(iid)
            pid = live["pair_id"]
            if pid in all_pair_ids:
                issues.append(f"duplicate pair_id {pid}")
            all_pair_ids.add(pid)
            fam = live["item"]["family_id"]
            families.add(fam)
            if split_of_family(fam) == sealed_hint:
                issues.append(f"sealed-split family leaked: {fam}")
        part_families[part] = families
        leak = families & blocked
        stats[part] = dict(
            pairs=len(rows) // 2,
            families=len(families),
            overlap_blocked=len(leak),
        )
        if leak:
            issues.append(f"{part} overlaps blocked families: {len(leak)}")
    if "pilot" in part_families and "main" in part_families:
        inter = part_families["pilot"] & part_families["main"]
        if inter:
            issues.append(f"pilot/main family overlap {len(inter)}")
        stats["pilot_main_overlap"] = len(inter)
    stats["issues"] = issues
    stats["ok"] = not issues
    return stats


def distribution_comparison(
    original_history: Path,
    panel_roster: Path,
) -> dict[str, Any]:
    import pandas as pd

    hist = pd.read_csv(original_history)
    rost = pd.read_csv(panel_roster)
    out: dict[str, Any] = {}
    for col, src_col in [("tier", "tier"), ("template", "template")]:
        if src_col in hist.columns and col in rost.columns:
            out[col] = {
                "original": hist[src_col].value_counts(normalize=True).to_dict(),
                "fresh": rost[col].value_counts(normalize=True).to_dict(),
            }
    if "distractors" in rost.columns:
        out["distractors_fresh"] = rost["distractors"].value_counts().to_dict()
        out["distractors_original_expected"] = {0: "cfg", 1: "cfg"}
    return out


def run_dataset_campaign(
    paths: AnalysisPaths | None = None,
    *,
    build_a: bool = True,
    build_b: bool = True,
    pilot_pairs: int = 40,
    main_per_tier: int = 250,
) -> dict[str, Any]:
    paths = paths or default_paths()
    out_dir = paths.output_dir / "datasets"
    out_dir.mkdir(parents=True, exist_ok=True)
    blocked = load_blocked_families(paths)
    cap = capacity_report(blocked)
    (out_dir / "capacity_report.json").write_text(json.dumps(cap, indent=2))

    report: dict[str, Any] = {"capacity": cap, "panels": {}}

    # Panel A: same-distribution via train replication namespace (dev residual is only 42 families)
    if build_a:
        a_summary = build_panel(
            panel="panel_a",
            split="train",
            distractors=[0, 1],
            pilot_pairs=pilot_pairs,
            main_pairs_per_tier=main_per_tier,
            blocked=blocked,
            out_dir=out_dir,
            pilot_seed=141240,
            main_seed=141241,
        )
        a_audit = audit_panel(out_dir / "panel_a", blocked)
        report["panels"]["panel_a"] = {"build": a_summary, "audit": a_audit}

    if build_b:
        b_summary = build_panel(
            panel="panel_b",
            split="dev",
            distractors=[2, 3, 4, 5],
            pilot_pairs=pilot_pairs,
            main_pairs_per_tier=main_per_tier,
            blocked=blocked,
            out_dir=out_dir,
            pilot_seed=141250,
            main_seed=141251,
        )
        b_audit = audit_panel(out_dir / "panel_b", blocked)
        report["panels"]["panel_b"] = {"build": b_summary, "audit": b_audit}

    # Cross-panel family overlap
    fams = {}
    for name in report["panels"]:
        rost = out_dir / name / "main" / "roster.csv"
        if rost.exists():
            fams[name] = {r["family_id"] for r in csv.DictReader(rost.open())}
    if "panel_a" in fams and "panel_b" in fams:
        report["cross_panel_family_overlap"] = len(fams["panel_a"] & fams["panel_b"])

    if paths.history_csv.exists() and (out_dir / "panel_a" / "main" / "roster.csv").exists():
        report["panel_a_vs_original"] = distribution_comparison(
            paths.history_csv, out_dir / "panel_a" / "main" / "roster.csv"
        )
    if paths.history_csv.exists() and (out_dir / "panel_b" / "main" / "roster.csv").exists():
        report["panel_b_vs_original"] = distribution_comparison(
            paths.history_csv, out_dir / "panel_b" / "main" / "roster.csv"
        )

    (out_dir / "dataset_campaign_report.json").write_text(json.dumps(report, indent=2, default=str))
    return report
