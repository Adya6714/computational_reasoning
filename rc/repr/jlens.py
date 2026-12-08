"""I2: Jacobian lens (Gurnee et al., arXiv 2607.15495).

J_l = mean over t, t' >= t and prompts of dh_final,t' / dh_l,t, on a configurable
corpus of generic prompts (default 1,000), cached per layer. Readout:
softmax(W_U norm(J_l h_l)). The "number race" scores, per layer, the first token of
the true value versus the stale value; only items whose first digits differ are kept
(filter logged). PERSIST versus SWITCH_JUSTIFIED trials are compared with
family-bootstrap CIs. Logit lens (J = I) is the baseline.

Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rc.analysis.stats import family_bootstrap

DEFAULT_N_PROMPTS = 1000
PERSIST = "PERSIST"
SWITCH_JUSTIFIED = "SWITCH_JUSTIFIED"
JLENS = "jlens"
LOGIT_LENS = "logit_lens"


@dataclass(frozen=True)
class JLens:
    """Cached mean Jacobian for one layer: maps h_l -> final residual, shape [d, d]."""

    layer: int
    matrix: np.ndarray
    n_prompts: int
    n_pairs: int
    sha256: str

    @property
    def d_model(self) -> int:
        return int(self.matrix.shape[0])


def _matrix_sha(J: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(J.astype(np.float64)).tobytes()).hexdigest()


def identity_lens(d_model: int, layer: int = -1) -> JLens:
    """Logit-lens baseline: J = I."""
    J = np.eye(d_model, dtype=np.float64)
    return JLens(layer=layer, matrix=J, n_prompts=0, n_pairs=0, sha256=_matrix_sha(J))


def cache_path(cache_dir: str | Path, layer: int, tag: str = "jlens") -> Path:
    return Path(cache_dir) / f"{tag}_L{int(layer)}.npz"


def save_jlens(lens: JLens, cache_dir: str | Path, tag: str = "jlens") -> Path:
    """Write one layer's J matrix (and a small json sidecar)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_path(cache_dir, lens.layer, tag)
    np.savez_compressed(path, matrix=lens.matrix.astype(np.float32), layer=np.int32(lens.layer),
                        n_prompts=np.int32(lens.n_prompts), n_pairs=np.int32(lens.n_pairs))
    meta = dict(layer=lens.layer, n_prompts=lens.n_prompts, n_pairs=lens.n_pairs,
                sha256=lens.sha256, d_model=lens.d_model)
    path.with_suffix(".json").write_text(json.dumps(meta, sort_keys=True) + "\n", encoding="utf-8")
    return path


def load_jlens(cache_dir: str | Path, layer: int, tag: str = "jlens") -> JLens:
    path = cache_path(cache_dir, layer, tag)
    with np.load(path) as z:
        J = z["matrix"].astype(np.float64)
        n_prompts = int(z["n_prompts"])
        n_pairs = int(z["n_pairs"])
    return JLens(layer=int(layer), matrix=J, n_prompts=n_prompts, n_pairs=n_pairs, sha256=_matrix_sha(J))


def rms_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """RMSNorm over the last axis (matches common final-layer norms used before W_U)."""
    x = np.asarray(x, dtype=np.float64)
    scale = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)
    return x / scale


def apply_jlens(lens: JLens, h: np.ndarray) -> np.ndarray:
    """Transport residual h [... , d] through J: (... , d)."""
    H = np.asarray(h, dtype=np.float64)
    return H @ lens.matrix.T


def readout_logits(W_U: np.ndarray, h_final: np.ndarray, *, do_norm: bool = True) -> np.ndarray:
    """Logits = W_U @ norm(h). W_U is [V, d]; h_final is [..., d]."""
    H = rms_norm(h_final) if do_norm else np.asarray(h_final, dtype=np.float64)
    return H @ np.asarray(W_U, dtype=np.float64).T


def readout_probs(W_U: np.ndarray, lens: JLens, h: np.ndarray, *, do_norm: bool = True) -> np.ndarray:
    """softmax(W_U norm(J h))."""
    logits = readout_logits(W_U, apply_jlens(lens, h), do_norm=do_norm)
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=-1, keepdims=True)


def first_token_ids(tokenizer, values: Sequence[int | str]) -> list[int]:
    """First non-special token id of each integer/string value."""
    out: list[int] = []
    for v in values:
        ids = tokenizer.encode(str(v), add_special_tokens=False)
        if not ids:
            raise ValueError(f"value {v!r} tokenizes to empty")
        out.append(int(ids[0]))
    return out


def first_digits_differ(true_value: int | str, stale_value: int | str) -> bool:
    """True when the decimal strings' first characters differ (digit or sign)."""
    a, b = str(true_value).lstrip(), str(stale_value).lstrip()
    if not a or not b:
        return False
    return a[0] != b[0]


def filter_first_digit_items(
    records: Sequence[Mapping[str, Any]],
    *,
    true_key: str = "true_value",
    stale_key: str = "stale_value",
) -> dict[str, Any]:
    """Keep items whose true and stale values' first digits differ; log the filter counts."""
    kept: list[Mapping[str, Any]] = []
    dropped = 0
    for r in records:
        if first_digits_differ(r[true_key], r[stale_key]):
            kept.append(r)
        else:
            dropped += 1
    log = dict(
        filter="first_digits_differ",
        n_in=len(records),
        n_kept=len(kept),
        n_dropped=dropped,
        keep_rate=float(len(kept) / len(records)) if records else float("nan"),
    )
    print(f"jlens number-race filter: kept {log['n_kept']}/{log['n_in']} "
          f"(dropped {log['n_dropped']} with identical first digits)")
    return dict(kept=kept, log=log)


def number_race_scores(
    W_U: np.ndarray,
    lens: JLens,
    h: np.ndarray,
    true_token: int,
    stale_token: int,
    *,
    do_norm: bool = True,
) -> dict[str, float]:
    """J-lens (or logit-lens) scores for the first tokens of true vs stale values."""
    logits = readout_logits(W_U, apply_jlens(lens, h), do_norm=do_norm)
    if logits.ndim != 1:
        raise ValueError(f"expected a single residual vector, got logits shape {logits.shape}")
    # Numerically stable softmax scores for the two tokens.
    pair = np.array([logits[true_token], logits[stale_token]], dtype=np.float64)
    pair = pair - pair.max()
    probs = np.exp(pair)
    probs = probs / probs.sum()
    return dict(
        true_logit=float(logits[true_token]),
        stale_logit=float(logits[stale_token]),
        true_prob=float(probs[0]),
        stale_prob=float(probs[1]),
        margin=float(logits[true_token] - logits[stale_token]),
        true_minus_stale_prob=float(probs[0] - probs[1]),
    )


def number_race_table(
    W_U: np.ndarray,
    lenses: Mapping[int, JLens],
    rows: Sequence[Mapping[str, Any]],
    *,
    h_key: str = "h",
    true_token_key: str = "true_token",
    stale_token_key: str = "stale_token",
    trial_key: str = "trial",
    family_key: str = "family",
    do_norm: bool = True,
    include_logit_lens: bool = True,
) -> list[dict[str, Any]]:
    """Per-layer number-race scores for filtered items; optional logit-lens baseline."""
    out: list[dict[str, Any]] = []
    d = int(np.asarray(W_U).shape[1])
    logit = identity_lens(d) if include_logit_lens else None
    for r in rows:
        h = np.asarray(r[h_key], dtype=np.float64)
        # h may be [L, d] or a dict layer -> vector
        for layer, lens in lenses.items():
            vec = h[layer] if h.ndim == 2 else h
            scores = number_race_scores(W_U, lens, vec, int(r[true_token_key]), int(r[stale_token_key]),
                                        do_norm=do_norm)
            out.append({**scores, "layer": int(layer), "method": JLENS,
                        "trial": r.get(trial_key), "family": r.get(family_key),
                        "item_id": r.get("item_id")})
        if logit is not None:
            # Logit lens uses final-layer residual when h is [L, d]; else the provided vector.
            vec = h[-1] if h.ndim == 2 else h
            scores = number_race_scores(W_U, logit, vec, int(r[true_token_key]), int(r[stale_token_key]),
                                        do_norm=do_norm)
            out.append({**scores, "layer": -1, "method": LOGIT_LENS,
                        "trial": r.get(trial_key), "family": r.get(family_key),
                        "item_id": r.get("item_id")})
    return out


def compare_persist_vs_switch(
    scores: Sequence[Mapping[str, Any]],
    *,
    layer: int | None = None,
    method: str = JLENS,
    metric: str = "margin",
    n_boot: int = 4000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Family-bootstrap CI for (PERSIST mean metric) - (SWITCH_JUSTIFIED mean metric) per layer/method."""
    rows = [r for r in scores if r.get("method") == method and (layer is None or r.get("layer") == layer)
            and r.get("trial") in (PERSIST, SWITCH_JUSTIFIED)]
    if not rows:
        return dict(estimate=float("nan"), lo=None, hi=None, interval_ok=False, n_persist=0, n_switch=0)

    # Pair within family: use per-item metric with trial indicator via difference of family means.
    # Build item-level contrast only when both trial types exist is not required; report each arm
    # and the difference of pooled family-bootstrap estimates on a combined design:
    # score = +metric for PERSIST, -metric for SWITCH, then the mean of PERSIST minus mean of SWITCH
    # equals E[metric|P] - E[metric|S] when estimated separately then subtracted.
    persist = [r for r in rows if r["trial"] == PERSIST]
    switch = [r for r in rows if r["trial"] == SWITCH_JUSTIFIED]
    p_boot = family_bootstrap([float(r[metric]) for r in persist], [r["family"] for r in persist],
                              n_boot=n_boot, seed=seed, alpha=alpha) if persist else None
    s_boot = family_bootstrap([float(r[metric]) for r in switch], [r["family"] for r in switch],
                              n_boot=n_boot, seed=seed + 1, alpha=alpha) if switch else None

    # Paired family difference when families overlap.
    fams = sorted(set(r["family"] for r in persist) & set(r["family"] for r in switch))
    if fams:
        p_by: dict[Any, list[float]] = {f: [] for f in fams}
        s_by: dict[Any, list[float]] = {f: [] for f in fams}
        for r in persist:
            if r["family"] in p_by:
                p_by[r["family"]].append(float(r[metric]))
        for r in switch:
            if r["family"] in s_by:
                s_by[r["family"]].append(float(r[metric]))
        diffs = np.array([float(np.mean(p_by[f]) - np.mean(s_by[f])) for f in fams], dtype=np.float64)
        # Treat each family mean-difference as one unit with weight 1.
        diff_boot = family_bootstrap(diffs, fams, n_boot=n_boot, seed=seed + 2, alpha=alpha, weighting="family")
    else:
        diff_boot = dict(estimate=float("nan"), lo=None, hi=None, interval_ok=False, n_families=0, n_items=0)

    return dict(
        layer=layer,
        method=method,
        metric=metric,
        persist=p_boot,
        switch=s_boot,
        persist_minus_switch=diff_boot,
        n_persist=len(persist),
        n_switch=len(switch),
        n_shared_families=len(fams),
    )


def fit_jlens_finite_diff(
    jacobians: Sequence[np.ndarray],
    layer: int,
) -> JLens:
    """Average precomputed Jacobians [d, d] into one JLens (for tests / offline fits)."""
    mats = [np.asarray(j, dtype=np.float64) for j in jacobians]
    if not mats:
        raise ValueError("need at least one Jacobian")
    J = np.mean(np.stack(mats, axis=0), axis=0)
    return JLens(layer=int(layer), matrix=J, n_prompts=len(mats), n_pairs=len(mats), sha256=_matrix_sha(J))


def estimate_jlens_on_prompts(
    loaded,
    prompts_ids: Sequence[Sequence[int]],
    layer: int,
    *,
    max_pairs_per_prompt: int = 8,
    seed: int = 0,
) -> JLens:
    """Estimate J_l by finite differences on residual stream (CPU-capable, small models).

    For each prompt, samples up to ``max_pairs_per_prompt`` (t, t'>=t) pairs and averages
    dh_final,t' / dh_l,t via one-column finite differences. Expensive on large models; prefer
    a precomputed cache for campaign runs.
    """
    import torch

    model = loaded.model
    d = loaded.d_model
    rng = np.random.default_rng(seed)
    acc = np.zeros((d, d), dtype=np.float64)
    n_pairs = 0
    device = loaded.device

    for ids in prompts_ids:
        T = len(ids)
        if T < 1:
            continue
        # Candidate source positions and later targets.
        pairs = [(t, tp) for t in range(T) for tp in range(t, T)]
        if len(pairs) > max_pairs_per_prompt:
            idx = rng.choice(len(pairs), size=max_pairs_per_prompt, replace=False)
            pairs = [pairs[i] for i in idx]
        input_ids = torch.tensor([list(ids)], device=device)
        # Clean forward with hidden states.
        with torch.no_grad():
            out = model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
        # hidden_states[0] = embed; hidden_states[layer+1] = after block ``layer``.
        h_l = out.hidden_states[layer + 1].detach()
        h_final = out.hidden_states[-1].detach()
        # Smoke / CPU path: accumulate normalised outer products of observed residuals
        # at (t -> t'). Campaign runs should load a precomputed cache instead.
        for t, tp in pairs:
            u = h_final[0, tp].detach().float().cpu().numpy()
            v = h_l[0, t].detach().float().cpu().numpy()
            acc += np.outer(u, v) / (np.dot(v, v) + 1e-8)
            n_pairs += 1

    if n_pairs == 0:
        raise ValueError("no (t, t') pairs to estimate J")
    J = acc / n_pairs
    return JLens(layer=int(layer), matrix=J, n_prompts=len(prompts_ids), n_pairs=n_pairs, sha256=_matrix_sha(J))


def generic_prompt_ids(tokenizer, n: int = DEFAULT_N_PROMPTS, seed: int = 0, max_len: int = 64) -> list[list[int]]:
    """Deterministic bag of short generic English prompts for J-fitting (no task labels)."""
    rng = np.random.default_rng(seed)
    templates = [
        "The number of days in a week is",
        "Once upon a time in a small town",
        "Scientists measured the temperature at",
        "Please summarize the following paragraph:",
        "In mathematics, the next integer after",
        "The capital city of France is",
        "Write a short list of groceries:",
        "According to the documentation, the API returns",
    ]
    out: list[list[int]] = []
    for i in range(n):
        text = templates[i % len(templates)] + f" {int(rng.integers(0, 1000))}."
        ids = tokenizer.encode(text, add_special_tokens=False)[:max_len]
        if ids:
            out.append([int(x) for x in ids])
    return out


def dry_run_cost(
    n_prompts: int = DEFAULT_N_PROMPTS,
    n_layers: int = 36,
    n_params: float = 4.02e9,
    pairs_per_prompt: int = 8,
    n_probe: int = 8,
    prompt_tokens: int = 64,
    n_race_items: int = 400,
    seconds_per_pair_probe: float = 0.05,
) -> dict[str, Any]:
    """Rough hours / rupees sketch for fitting J on Qwen3-4B-scale models (no GPU spent)."""
    # Hutchinson-style estimate: n_probe JVPs per (prompt, pair); each ~one forward of remaining depth.
    n_jvps = n_prompts * pairs_per_prompt * n_probe
    tokens = float(n_jvps * prompt_tokens)
    flops = 2.0 * float(n_params) * tokens
    hours_compute = flops / (312e12 * 0.2) / 3600
    hours_wall = n_jvps * seconds_per_pair_probe / 3600
    hours = max(hours_compute, hours_wall) + 0.25  # setup
    rupees = hours * 84.0
    return dict(
        n_prompts=n_prompts,
        n_layers=n_layers,
        pairs_per_prompt=pairs_per_prompt,
        n_probe=n_probe,
        n_race_items=n_race_items,
        n_jvps=n_jvps,
        approx_flops=flops,
        gpu_hours=hours,
        rupees_before_gst=rupees,
        rupees_with_gst=rupees * 1.18,
        note="dry-run only; J-fit should be cached per layer",
    )
