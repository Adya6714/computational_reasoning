#!/usr/bin/env python3
"""CPU-only confirmatory statistical analysis for P1 Panel A production.

Does not launch GPU work, touch JarvisLabs, refit predictors, or edit the preregistration.
"""

from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

from rc.analysis.p1.confirmatory import (
    ARCHIVE_SHA256_EXPECTED,
    BOOTSTRAP_N,
    run_confirmatory_analysis,
    verify_archive,
)
from rc.analysis.p1.paths import default_paths


def _extract_if_needed(archive: Path, extract_dir: Path) -> Path:
    extract_dir.mkdir(parents=True, exist_ok=True)
    marker = extract_dir / "production_summary.json"
    if marker.exists() and (extract_dir / "stage_final" / "final.jsonl").exists():
        return extract_dir
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(extract_dir)
    return extract_dir


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--archive",
        type=Path,
        default=Path.home() / "Projects/rc_notes/results/p1_production_3b47527/results.tgz",
    )
    p.add_argument(
        "--extract-dir",
        type=Path,
        default=Path("/tmp/p1_prod_extract"),
        help="Working extract directory (not committed to git)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Defaults to research/p1/outputs/confirmatory_analysis",
    )
    p.add_argument("--n-boot", type=int, default=BOOTSTRAP_N)
    p.add_argument("--skip-extract", action="store_true")
    args = p.parse_args()

    paths = default_paths()
    out_dir = args.out_dir or (paths.output_dir / "confirmatory_analysis")

    arch = verify_archive(args.archive, ARCHIVE_SHA256_EXPECTED)
    print("Archive SHA256:", arch["sha256"], "match=", arch["match"])
    if not arch["match"]:
        raise SystemExit("Archive SHA256 mismatch; refusing analysis")

    extract_dir = args.extract_dir
    if not args.skip_extract:
        extract_dir = _extract_if_needed(args.archive, extract_dir)
    print("Extract dir:", extract_dir)
    print(f"Running confirmatory analysis (n_boot={args.n_boot})…")

    result = run_confirmatory_analysis(
        archive_path=args.archive,
        extract_dir=extract_dir,
        out_dir=out_dir,
        paths=paths,
        n_boot=args.n_boot,
    )
    primary = result["primary"]
    print(json.dumps(
        {
            "audit_pass": result["audit_pass"],
            "n_eligible": result["n_eligible"],
            "m3_brier": primary["m3_brier"],
            "m4_brier": primary["m4_brier"],
            "absolute_improvement": primary["absolute_improvement"],
            "ci95": [primary["ci95_lo"], primary["ci95_hi"]],
            "verdict": primary["preregistered_hypothesis_verdict"],
            "out_dir": result["out_dir"],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
