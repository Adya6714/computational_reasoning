#!/usr/bin/env python3
"""Run all CPU-only P1 analyses (Tasks 1–4) and write research/p1/outputs."""

from __future__ import annotations

import argparse
import json

from rc.analysis.p1.logistic import FrozenPredictor
from rc.analysis.p1.paths import default_paths
from rc.analysis.p1.persistence import run_persistence, write_markdown_summary
from rc.analysis.p1.predictors import run_freeze_predictors
from rc.analysis.p1.relapse_timing import run_relapse_timing
from rc.analysis.p1.stale_transfer import run_stale_transfer


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--skip-stale", action="store_true")
    args = p.parse_args()
    paths = default_paths()
    paths.output_dir.mkdir(parents=True, exist_ok=True)

    print("Task 1: persistence control")
    pers = run_persistence(paths)
    write_markdown_summary(pers, paths.output_dir / "persistence" / "SUMMARY.md")
    print("  wrote", paths.output_dir / "persistence")

    print("Task 4: freeze predictors")
    freeze = run_freeze_predictors(paths)
    print("  verified", freeze["all_verified"], "fingerprint", freeze["fingerprint"][:16])

    predictors = {k: FrozenPredictor.from_dict(k, v) for k, v in freeze["models"].items()}

    if not args.skip_stale:
        print("Task 2: stale-note transfer")
        stale = run_stale_transfer(paths, predictors=predictors)
        print("  strict all RD", stale["A_all_eligible"]["strict"]["risk_difference"])
        print(
            "  strict disjoint RD",
            stale["B_family_disjoint"]["strict_vs_forecast"]["risk_difference"],
        )
        print("  overlap forecast families", stale["overlap"]["strict_n_forecast_families"])

    print("Task 3: relapse timing")
    timing = run_relapse_timing(paths)
    print("  strict first counts verified", timing["verify_match"]["all_match"])

    summary = {
        "persistence_conditions": list(pers["conditions"]),
        "predictors_verified": freeze["all_verified"],
        "predictors_fingerprint": freeze["fingerprint"],
        "relapse_verify": timing["verify_match"],
    }
    (paths.output_dir / "cpu_analysis_summary.json").write_text(json.dumps(summary, indent=2))
    print("Done:", paths.output_dir)


if __name__ == "__main__":
    main()
