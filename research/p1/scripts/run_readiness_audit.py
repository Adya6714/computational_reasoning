#!/usr/bin/env python3
"""Final CPU readiness audit before P1 pilot (Tasks A–C orchestration)."""

from __future__ import annotations

import json

from rc.analysis.p1.distribution import run_distribution_audit
from rc.analysis.p1.independence import audit_panel_a
from rc.analysis.p1.paths import default_paths
from rc.analysis.p1.predictor_audit import audit_predictors, audit_relapse_with_raw_margin


def main() -> None:
    paths = default_paths()
    out = paths.output_dir / "readiness"
    out.mkdir(parents=True, exist_ok=True)

    print("Task A: Panel A independence")
    indep = audit_panel_a(paths)
    print("  substantive_independence=", indep["substantive_independence"])
    print("  family_overlap=", indep["family_id_overlap_with_history"])
    print("  unused_dev=", indep["unused_dev_d01_vs_trajectory_blocklist"])

    print("Task B: distribution audit")
    dist = run_distribution_audit(paths)
    print("  TV panel_a_main", dist["tv_distances_vs_historical"].get("panel_a_main"))

    print("Task C: predictor + relapse raw-margin audit")
    pred = audit_predictors(paths)
    print("  all_brier_verified=", pred["all_brier_verified"], "fp=", pred["schema"]["fingerprint"][:16])
    rel = audit_relapse_with_raw_margin(paths)
    print("  relapse associations=", rel.get("associations"))

    summary = {
        "independence_pass": bool(indep["substantive_independence"]),
        "predictors_verified": bool(pred["all_brier_verified"]),
        "predictor_fingerprint": pred["schema"]["fingerprint"],
        "unused_dev_sensitivity_n": indep["unused_dev_d01_vs_trajectory_blocklist"],
        "panel_a_tv_vs_hist": dist["tv_distances_vs_historical"].get("panel_a_main"),
        "freeze_ready": bool(indep["substantive_independence"] and pred["all_brier_verified"]),
    }
    (out / "readiness_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
