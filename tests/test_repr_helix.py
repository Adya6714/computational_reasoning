"""Helix fit, baselines, subspace patch geometry, and triad labelling (I1)."""
from __future__ import annotations

import numpy as np
import pytest

from rc.analysis import triad_rule
from rc.repr import helix


def _helix_data(n: int = 80, d: int = 32, seed: int = 0):
    rng = np.random.default_rng(seed)
    values = np.arange(n, dtype=np.float64)
    B = helix.helix_basis(values)
    C = rng.normal(size=(d, B.shape[1]))
    X = B @ C.T + 0.01 * rng.normal(size=(n, d))
    return X, values, C


def test_helix_basis_shape_and_periods():
    B = helix.helix_basis([0, 1, 2], periods=(2, 5))
    assert B.shape == (3, 1 + 2 * 2)
    assert np.allclose(B[:, 0], [0, 1, 2])


def test_fit_recovers_signal_and_beats_shuffled():
    X, values, _ = _helix_data()
    fit = helix.fit_helix(X, values, layer=3, position="pos_read", pca_dim=16, seed=0)
    assert fit.r2_helix > 0.9
    assert fit.r2_helix > fit.r2_shuffled
    assert fit.R.shape == (X.shape[1], helix.helix_rank())
    recon = helix.predict_helix(fit, values)
    assert recon.shape == X.shape
    assert helix._r2(X, recon) > 0.9


def test_subspace_patch_modes_and_geometric_instruction():
    X, values, _ = _helix_data(n=40, d=24)
    fit = helix.fit_helix(X, values, pca_dim=12, seed=1)
    rec, don = X[0], X[10]
    h_only = helix.subspace_patch_vectors(fit, rec, don, helix.HELIX_ONLY)
    o_only = helix.subspace_patch_vectors(fit, rec, don, helix.ORTHO_ONLY)
    # Helix-only changes live in span(R); ortho-only keeps recipient helix coordinates.
    R = fit.R
    delta_h = h_only - rec
    assert np.allclose(delta_h @ (np.eye(R.shape[0]) - R @ R.T), 0, atol=1e-6)
    assert np.allclose(helix.project_helix(fit, o_only), helix.project_helix(fit, rec), atol=1e-6)
    assert helix.geometric_instruction_value(100, 25) == 125
    vec = helix.geometric_instruction_vector(fit, 10.0, 5.0)
    assert vec.shape == (X.shape[1],)


def test_label_helix_patches_uses_triad_rule():
    pred = {
        "value": (225, 225, 207),
        "instruction": (195, 186, 195),
        "binding": (165, 165, 165),
        "none": (120, 120, 120),
    }
    rows = helix.label_helix_patches(
        answers=[(225, 225, 207), (195, 186, 195), (225, 186, 120)],
        predictions=[pred, pred, pred],
        families=["R1", "R1", "R2"],
    )
    assert [r["label"] for r in rows] == ["value", "instruction", "unmatched"]
    assert triad_rule.label_triad((165, 165, 165), pred) == "binding"


def test_fit_grid_and_summary():
    n, L, P, d = 30, 2, 2, 16
    rng = np.random.default_rng(0)
    values = np.arange(n, dtype=float)
    B = helix.helix_basis(values)
    acts = np.stack([
        np.stack([B @ rng.normal(size=(B.shape[1], d)) for _ in range(P)], axis=1)
        for _ in range(L)
    ], axis=1)
    fits = helix.fit_helix_grid(acts, values, layers=[0, 1], positions=["pos_read", "pos_pre_answer"],
                                pca_dim=8, seed=0)
    assert len(fits) == 4
    summary = helix.summarise_fits(fits)
    assert summary["n_fits"] == 4
    assert summary["helix_beats_shuffled_share"] >= 0.5
    cost = helix.dry_run_cost(n_items=100, n_layers=2, n_positions=2, d_model=16, n_triads=0)
    assert cost["gpu_hours_fit"] == 0.0
    assert cost["patch_forwards"] == 0


def test_bad_shapes_raise():
    with pytest.raises(ValueError):
        helix.fit_helix(np.zeros((3, 4)), [1, 2])
