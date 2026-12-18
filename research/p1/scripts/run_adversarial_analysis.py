#!/usr/bin/env python3
"""Post-confirmatory adversarial CPU analysis for Panel A production."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rc.analysis.p1.adversarial import run_adversarial_analysis
from rc.analysis.p1.confirmatory import BOOTSTRAP_N
from rc.analysis.p1.paths import default_paths


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extract-dir", type=Path, default=Path("/tmp/p1_prod_extract"))
    p.add_argument("--n-boot", type=int, default=BOOTSTRAP_N)
    args = p.parse_args()
    paths = default_paths()
    result = run_adversarial_analysis(
        extract_dir=args.extract_dir,
        paths=paths,
        n_boot=args.n_boot,
    )
    print(json.dumps({"out_dir": result["out_dir"], "pairwise": result["pairwise"]}, indent=2))


if __name__ == "__main__":
    main()
