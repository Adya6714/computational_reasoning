#!/usr/bin/env python3
"""Build Panel A/B datasets (CPU only)."""

from __future__ import annotations

import argparse
import json

from rc.analysis.p1.dataset import capacity_report, load_blocked_families, run_dataset_campaign
from rc.analysis.p1.paths import default_paths


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--capacity-only", action="store_true")
    p.add_argument("--panel-a-only", action="store_true")
    p.add_argument("--panel-b-only", action="store_true")
    p.add_argument("--pilot-pairs", type=int, default=40)
    p.add_argument("--main-per-tier", type=int, default=250)
    args = p.parse_args()
    paths = default_paths()
    blocked = load_blocked_families(paths)
    if args.capacity_only:
        cap = capacity_report(blocked)
        out = paths.output_dir / "datasets"
        out.mkdir(parents=True, exist_ok=True)
        (out / "capacity_report.json").write_text(json.dumps(cap, indent=2))
        print(json.dumps(cap, indent=2))
        return
    build_a = not args.panel_b_only
    build_b = not args.panel_a_only
    report = run_dataset_campaign(
        paths,
        build_a=build_a,
        build_b=build_b,
        pilot_pairs=args.pilot_pairs,
        main_per_tier=args.main_per_tier,
    )
    print(
        json.dumps(
            {k: report[k] for k in ("capacity", "cross_panel_family_overlap") if k in report},
            indent=2,
        )
    )
    for name, block in report.get("panels", {}).items():
        print(name, "audit_ok=", block["audit"]["ok"], "parts=", list(block["build"]["parts"]))
        for part, stats in block["build"]["parts"].items():
            print(
                f"  {part}: pairs={stats['pairs']} families={stats['families']} "
                f"distractors={stats['distractor_counts']}"
            )


if __name__ == "__main__":
    main()
