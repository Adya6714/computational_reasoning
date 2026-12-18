"""CPU smoke tests for Panel B analysis module (no archive required for unit bits)."""

from __future__ import annotations

from pathlib import Path

from rc.analysis.p1 import panel_b_analysis as pba
from rc.analysis.p1.confirmatory import verify_archive


def test_archive_constant_matches_user_expected():
    assert pba.ARCHIVE_SHA256_EXPECTED.startswith("3f7cfe82")
    assert pba.EXPECTED_ELIGIBLE_N == 262
    assert pba.BOOTSTRAP_N == 10_000


def test_verify_archive_helper_accepts_expected_path_if_present():
    arch = Path.home() / "Projects/rc_notes/results/p1_panel_b_531a0bb/results.tgz"
    if not arch.is_file():
        return
    got = verify_archive(arch, pba.ARCHIVE_SHA256_EXPECTED)
    assert got["match"] is True


def test_claim_assessment_structure():
    primary = dict(
        absolute_improvement=0.02,
        ci95_lo=0.01,
        ci95_hi=0.03,
        ci_excludes_zero=1,
        n_eligible=262,
        m3_brier=0.2,
        m4_brier=0.18,
        preregistered_hypothesis_verdict="SUPPORT",
    )
    behav = {
        "production": {
            "risk_difference": 0.4,
            "rd_lo": 0.2,
            "rd_hi": 0.6,
            "followers": {"k": 1, "n": 2, "rate": 0.5},
            "nonfollowers": {"k": 1, "n": 2, "rate": 0.5},
        }
    }
    import pandas as pd

    pairwise = pd.DataFrame(
        [
            dict(
                contrast="Brier(M1)-Brier(M4)",
                diff=-0.01,
                lo=-0.02,
                hi=-0.001,
                interpretation="M1 better",
            )
        ]
    )
    three = {
        "attenuation": {
            "m3_m4_panel_a": 0.05,
            "m3_m4_panel_b": 0.02,
            "m3_m4_attenuation_b_vs_a": 0.03,
            "caveat": "caveat",
        }
    }
    distractors = pd.DataFrame([dict(ci_excludes_zero=True), dict(ci_excludes_zero=False)])
    live = {"live_final": {"assigned": 0.99, "n": 1000}}
    claims = pba.claim_assessment(primary, behav, pairwise, three, distractors, live)
    assert "claims" in claims
    assert any(c["register"] == "prospective" for c in claims["claims"])
