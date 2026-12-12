"""I1: helical number representations (Kantamneni & Tegmark, arXiv 2502.00873).

Fit a generalized helix (periods T = 2, 5, 10, 100 plus a linear term) to residual
activations of the queried variable's value at each (layer, position), via PCA-100
then linear regression. Compare against a matching-rank PCA baseline and a
shuffled-value control. For E2 triads, patch only the helix subspace or only its
orthogonal complement and label outcomes with ``rc.analysis.triad_rule``. A geometric
instruction-transfer prediction rotates the recipient helix by the donor's update
amount.

Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from rc.analysis import triad_rule

DEFAULT_PERIODS: tuple[int, ...] = (2, 5, 10, 100)
PCA_DIM = 100
HELIX = "helix"
PCA = "pca"
SHUFFLED = "shuffled"
HELIX_ONLY = "helix_only"
ORTHO_ONLY = "ortho_only"


def helix_basis(values: Sequence[float] | np.ndarray, periods: Sequence[int] = DEFAULT_PERIODS) -> np.ndarray:
    """Design matrix B(a) of shape [n, 1 + 2k]: linear term plus cos/sin for each period."""
    a = np.asarray(values, dtype=np.float64).reshape(-1)
    cols = [a]
    for t in periods:
        w = 2.0 * np.pi * a / float(t)
        cols.append(np.cos(w))
        cols.append(np.sin(w))
    return np.column_stack(cols)


def helix_rank(periods: Sequence[int] = DEFAULT_PERIODS) -> int:
    """Number of helix basis columns (= PCA baseline rank)."""
    return 1 + 2 * len(tuple(periods))


@dataclass(frozen=True)
class HelixFit:
    """Fitted helix at one (layer, position).

    ``C`` maps centered B(a) -> residual [d, rank]. ``C_pca`` is the fit in PCA space [pca_dim, rank].
    ``R`` is an orthonormal basis for the helix subspace in residual space [d, rank] (QR of C).
    ``basis_mean`` is the training mean of B(a), used when reconstructing.
    """

    layer: int
    position: str
    periods: tuple[int, ...]
    C: np.ndarray
    C_pca: np.ndarray
    mean: np.ndarray
    components: np.ndarray
    R: np.ndarray
    r2_helix: float
    r2_pca: float
    r2_shuffled: float
    n: int
    basis_mean: np.ndarray

    @property
    def rank(self) -> int:
        return int(self.C.shape[1])


def _pca_fit(X: np.ndarray, n_components: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Center X [n, d], return mean [d], components [k, d] (rows), scores [n, k]."""
    mean = X.mean(axis=0)
    Xc = X - mean
    k = min(n_components, Xc.shape[0], Xc.shape[1])
    # SVD on centered data; components are right singular vectors.
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    components = vt[:k]
    scores = Xc @ components.T
    return mean.astype(np.float64), components.astype(np.float64), scores.astype(np.float64)


def _r2(y: np.ndarray, yhat: np.ndarray) -> float:
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean(axis=0)) ** 2))
    if ss_tot <= 0:
        return 1.0 if ss_res <= 0 else 0.0
    return float(1.0 - ss_res / ss_tot)


def _ols(B: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Solve Y ≈ B @ W.T  -> W [d, rank] via least squares. B [n, rank], Y [n, d]."""
    W, _, _, _ = np.linalg.lstsq(B, Y, rcond=None)
    return W.T.astype(np.float64)


def fit_helix(
    activations: np.ndarray,
    values: Sequence[float] | np.ndarray,
    *,
    layer: int = 0,
    position: str = "pos_read",
    periods: Sequence[int] = DEFAULT_PERIODS,
    pca_dim: int = PCA_DIM,
    seed: int = 0,
) -> HelixFit:
    """Fit helix / PCA / shuffled baselines on activations [n, d] for values [n].

    Procedure (Kantamneni & Tegmark): PCA to ``pca_dim``, OLS of helix basis onto PCA
    scores, lift coefficients back with the PCA components. PCA baseline uses the same
    number of components as the helix rank. Shuffled control permutes values before fitting.
    """
    X = np.asarray(activations, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    if X.ndim != 2 or X.shape[0] != v.shape[0]:
        raise ValueError(f"activations {X.shape} must be [n, d] matching values length {v.shape[0]}")
    if X.shape[0] < 2:
        raise ValueError("need at least two examples to fit a helix")

    periods_t = tuple(int(t) for t in periods)
    rank = helix_rank(periods_t)
    mean, components, scores = _pca_fit(X, pca_dim)
    B = helix_basis(v, periods_t)
    B_mean = B.mean(axis=0)
    # Center B to match PCA centering of activations (Kantamneni & Tegmark: PCA then OLS).
    C_pca = _ols(B - B_mean, scores)  # [pca_k, rank]
    C = components.T @ C_pca  # lift to residual space [d, rank]
    yhat = ((B - B_mean) @ C_pca.T) @ components + mean
    r2_h = _r2(X, yhat)

    # PCA baseline: project onto first ``rank`` components and reconstruct.
    k_base = min(rank, components.shape[0])
    yhat_pca = scores[:, :k_base] @ components[:k_base] + mean
    r2_p = _r2(X, yhat_pca)

    rng = np.random.default_rng(seed)
    v_shuf = rng.permutation(v)
    B_s = helix_basis(v_shuf, periods_t)
    B_s_mean = B_s.mean(axis=0)
    C_pca_s = _ols(B_s - B_s_mean, scores)
    yhat_s = ((B_s - B_s_mean) @ C_pca_s.T) @ components + mean
    r2_s = _r2(X, yhat_s)

    q, _ = np.linalg.qr(C)
    R = q[:, : C.shape[1]]
    return HelixFit(
        layer=int(layer),
        position=str(position),
        periods=periods_t,
        C=C,
        C_pca=C_pca,
        mean=mean,
        components=components,
        R=R.astype(np.float64),
        r2_helix=r2_h,
        r2_pca=r2_p,
        r2_shuffled=r2_s,
        n=int(X.shape[0]),
        basis_mean=B_mean,
    )


def fit_helix_grid(
    acts: np.ndarray,
    values: Sequence[float] | np.ndarray,
    layers: Sequence[int],
    positions: Sequence[str],
    **kwargs: Any,
) -> list[HelixFit]:
    """Fit one helix per (layer, position). ``acts`` is [n, L, P, d]."""
    X = np.asarray(acts, dtype=np.float64)
    if X.ndim != 4:
        raise ValueError(f"acts must be [n, L, P, d], got {X.shape}")
    if X.shape[1] != len(layers) or X.shape[2] != len(positions):
        raise ValueError("layers/positions length must match acts axes 1 and 2")
    out: list[HelixFit] = []
    for i, layer in enumerate(layers):
        for j, pos in enumerate(positions):
            out.append(fit_helix(X[:, i, j, :], values, layer=int(layer), position=str(pos), **kwargs))
    return out


def predict_helix(fit: HelixFit, values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Reconstruct residual vectors from the fitted helix: [n, d]."""
    B = helix_basis(values, fit.periods)
    return ((B - fit.basis_mean) @ fit.C.T) + fit.mean


def project_helix(fit: HelixFit, h: np.ndarray) -> np.ndarray:
    """Project residual vectors onto the helix subspace: h_mean + (h - mean) R R^T."""
    H = np.asarray(h, dtype=np.float64)
    R = fit.R
    centered = H - fit.mean
    return fit.mean + (centered @ R) @ R.T


def project_ortho(fit: HelixFit, h: np.ndarray) -> np.ndarray:
    """Keep only the complement of the helix subspace."""
    H = np.asarray(h, dtype=np.float64)
    return H - (project_helix(fit, H) - fit.mean)


def subspace_patch_vectors(
    fit: HelixFit,
    recipient: np.ndarray,
    donor: np.ndarray,
    mode: str,
) -> np.ndarray:
    """Interchange helix subspace (or its complement) from donor into recipient.

    ``helix_only``: recipient + (donor - recipient) R R^T
    ``ortho_only``: donor's orthogonal part onto recipient's helix part
                  = project_helix(recipient) + (donor - project_helix(donor))
    """
    rec = np.asarray(recipient, dtype=np.float64)
    don = np.asarray(donor, dtype=np.float64)
    R = fit.R
    if mode == HELIX_ONLY:
        return rec + ((don - rec) @ R) @ R.T
    if mode == ORTHO_ONLY:
        return project_helix(fit, rec) + (don - project_helix(fit, don))
    raise ValueError(f"mode must be {HELIX_ONLY!r} or {ORTHO_ONLY!r}, got {mode!r}")


def geometric_instruction_value(recipient_value: float, donor_update: float) -> float:
    """Instruction-transfer geometric prediction: rotate recipient by the donor's update amount."""
    return float(recipient_value) + float(donor_update)


def geometric_instruction_vector(fit: HelixFit, recipient_value: float, donor_update: float) -> np.ndarray:
    """Helix reconstruction at the geometrically predicted instruction-transfer value."""
    return predict_helix(fit, [geometric_instruction_value(recipient_value, donor_update)])[0]


def label_helix_patches(
    answers: Sequence[Sequence[Any]],
    predictions: Sequence[Mapping[str, Sequence[Any]]],
    families: Sequence[Any] | None = None,
) -> list[dict[str, Any]]:
    """Label each triad's three patch answers with ``triad_rule.label_triad``.

    ``answers[i]`` is (o_D1, o_D2, o_D3); ``predictions[i]`` maps rival -> triple.
    """
    out: list[dict[str, Any]] = []
    for i, (ans, pred) in enumerate(zip(answers, predictions, strict=True)):
        row: dict[str, Any] = {
            "triad_id": i,
            "label": triad_rule.label_triad(ans, pred),
        }
        if families is not None:
            row["family"] = families[i]
        out.append(row)
    return out


def summarise_fits(fits: Sequence[HelixFit]) -> dict[str, Any]:
    """Aggregate R^2 for helix vs PCA vs shuffled across a grid of fits."""
    if not fits:
        return dict(n_fits=0)
    rh = np.array([f.r2_helix for f in fits], float)
    rp = np.array([f.r2_pca for f in fits], float)
    rs = np.array([f.r2_shuffled for f in fits], float)
    return dict(
        n_fits=len(fits),
        r2_helix_mean=float(rh.mean()),
        r2_pca_mean=float(rp.mean()),
        r2_shuffled_mean=float(rs.mean()),
        helix_beats_pca_share=float(np.mean(rh > rp)),
        helix_beats_shuffled_share=float(np.mean(rh > rs)),
        by_site=[{"layer": f.layer, "position": f.position, "r2_helix": f.r2_helix,
                  "r2_pca": f.r2_pca, "r2_shuffled": f.r2_shuffled} for f in fits],
    )


def compare_helix_vs_ortho_instruction(
    labels_helix: Sequence[str],
    labels_ortho: Sequence[str],
    families: Sequence[Any],
    *,
    n_boot: int = 4000,
    seed: int = 0,
    min_margin: float = 0.0,
) -> dict[str, Any]:
    """Family-bootstrap CI for (instruction win share helix_only) - (ortho_only)."""
    from rc.analysis.stats import family_bootstrap

    h = np.asarray([1.0 if lab == "instruction" else 0.0 for lab in labels_helix], dtype=np.float64)
    o = np.asarray([1.0 if lab == "instruction" else 0.0 for lab in labels_ortho], dtype=np.float64)
    if h.shape != o.shape or h.shape[0] != len(families):
        raise ValueError("labels and families must align")
    contrast = family_bootstrap(h - o, families, n_boot=n_boot, seed=seed)
    return dict(
        helix_instruction_rate=float(h.mean()) if len(h) else float("nan"),
        ortho_instruction_rate=float(o.mean()) if len(o) else float("nan"),
        helix_minus_ortho=contrast,
        passes=bool(contrast.get("interval_ok") and contrast.get("lo") is not None
                    and float(contrast["lo"]) > float(min_margin)),
        min_margin=min_margin,
    )


def geometric_vs_value_agreement(
    geo_labels: Sequence[str],
    triad_labels: Sequence[str],
    value_copy_labels: Sequence[str],
    families: Sequence[Any],
    *,
    n_boot: int = 4000,
    seed: int = 0,
) -> dict[str, Any]:
    """H-I1c: geometric instruction prediction vs value-copy baseline agreement with triad labels."""
    from rc.analysis.stats import family_bootstrap

    geo = np.asarray([1.0 if a == b else 0.0 for a, b in zip(geo_labels, triad_labels, strict=True)])
    val = np.asarray([1.0 if a == b else 0.0 for a, b in zip(value_copy_labels, triad_labels, strict=True)])
    contrast = family_bootstrap(geo - val, families, n_boot=n_boot, seed=seed)
    return dict(
        geometric_agreement=float(geo.mean()) if len(geo) else float("nan"),
        value_copy_agreement=float(val.mean()) if len(val) else float("nan"),
        geometric_minus_value_copy=contrast,
    )


def helix_patch_and_label(
    fit: HelixFit,
    recipient: np.ndarray,
    donors: Sequence[np.ndarray],
    predictions: Mapping[str, Sequence[Any]],
    mode: str,
) -> dict[str, Any]:
    """Build helix/ortho patch vectors for three donors and label with triad_rule.

    Returns the patched vectors and the triad label. Actual model re-runs that consume
    these vectors live in the CLI (``rc repr helix-patch``) via ``hooks.patch_subspace``.
    """
    if len(donors) != 3:
        raise ValueError("need exactly three donor residuals")
    patched = [subspace_patch_vectors(fit, recipient, d, mode) for d in donors]
    # Labels need decoded answers from a model forward; here we only package the vectors.
    return dict(mode=mode, patched=patched, predictions=dict(predictions), fit_layer=fit.layer,
                fit_position=fit.position, rank=fit.rank)


def dry_run_cost(
    n_items: int = 1200,
    n_layers: int = 36,
    n_positions: int = 4,
    d_model: int = 2560,
    pca_dim: int = PCA_DIM,
    n_triads: int = 200,
) -> dict[str, Any]:
    """Cost sketch for helix fit (CPU) plus helix-patch re-runs on E2 triads (GPU)."""
    bytes_acts = n_items * n_layers * n_positions * d_model * 2  # fp16 cache read
    flops_svd = n_layers * n_positions * min(n_items, d_model) * n_items * d_model * 2
    # Helix-patch: 2 modes x 3 donors x n_triads forwards
    patch_forwards = 2 * 3 * n_triads
    patch_hours = patch_forwards * 0.35 / 3600 + 0.1
    patch_rupees = patch_hours * 84.0
    return dict(
        n_items=n_items,
        n_sites=n_layers * n_positions,
        activation_bytes=bytes_acts,
        approx_svd_flops=float(flops_svd),
        pca_dim=pca_dim,
        note="fit offline on cached resid; helix-patch needs GPU forwards",
        gpu_hours_fit=0.0,
        rupees_fit=0.0,
        n_triads=n_triads,
        patch_forwards=patch_forwards,
        gpu_hours=patch_hours,
        rupees_before_gst=patch_rupees,
        rupees_with_gst=patch_rupees * 1.18,
        gpu_hours_patch=patch_hours,
        rupees_patch=patch_rupees,
        rupees=0.0,
    )
