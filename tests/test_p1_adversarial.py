"""Adversarial analysis unit tests (CPU)."""

from __future__ import annotations

import pandas as pd

from rc.analysis.p1.adversarial import exact_error_recurrence, pairwise_brier_comparisons


def test_pairwise_brier_shape():
    df = pd.DataFrame(
        {
            "family_id": ["a", "a", "b", "b", "c", "c"],
            "y": [0, 1, 0, 1, 1, 0],
            "p_prior": [0.2, 0.8, 0.3, 0.7, 0.9, 0.1],
            "p_plus": [0.3, 0.6, 0.4, 0.5, 0.7, 0.2],
            "p_margin": [0.4, 0.5, 0.4, 0.5, 0.5, 0.4],
            "p_features": [0.45, 0.55, 0.4, 0.5, 0.6, 0.3],
        }
    )
    out = pairwise_brier_comparisons(df, n_boot=200)
    assert len(out) == 4
    assert "Brier(M1)-Brier(M4)" in set(out["contrast"])


def test_exact_error_structure():
    df = pd.DataFrame(
        {
            "SFT": [1, 1, 0],
            "y": [1, 0, 0],
            "y_correct": [0, 1, 1],
            "y_other": [0, 0, 0],
            "y_invalid": [0, 0, 0],
            "final_label": ["assigned", "correct", "correct"],
            "assigned": [1, 2, 3],
            "gen_SFT": [1, 9, 3],
            "gen_final": [1, 9, 3],
        }
    )
    out = exact_error_recurrence(df)
    assert out["followers"]["final_assigned"] == 1
    assert "answer_space" in out
