"""I2: Jacobian lens (Gurnee et al., arXiv 2607.15495).

Per layer we store a [K, d_model] matrix of J-lens *rows*: for each target token k in a
configurable set, the row is the mean over prompts and source positions t of

    (1 / |{t' : t' >= t}|) * ∂s_k / ∂h_{l,t}

where ``s_k = sum_{t'} W_U[k] · h_final,t'`` with **no final RMSNorm**. That is a
first-order approximation of the Gurnee et al. readout (arXiv 2607.15495): skipping the
norm keeps the map linear in h_final so one backward pass yields exact VJPs for every
layer (causality gives t' >= t automatically).

Fit by autograd vector-Jacobian products (not outer products of residuals). Default
token set: digit strings ``0``–``9`` and the first tokens of the integers ``0``–``200``.

The number race scores the first token of the true value versus the stale value; only
items whose first digits differ are kept (filter logged). PERSIST versus
SWITCH_JUSTIFIED trials are compared with family-bootstrap CIs. Logit lens (read W_U
directly on h, J = I in spirit) is the baseline.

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
DEFAULT_DIGIT_MAX = 9
DEFAULT_INT_MAX = 200
PERSIST = "PERSIST"
SWITCH_JUSTIFIED = "SWITCH_JUSTIFIED"
JLENS = "jlens"
LOGIT_LENS = "logit_lens"


@dataclass(frozen=True)
class JLens:
    """Cached J-lens rows for one layer: [K, d_model], one row per target token."""

    layer: int
    matrix: np.ndarray  # [K, d_model]
    token_ids: tuple[int, ...]
    n_prompts: int
    n_positions: int
    sha256: str

    @property
    def d_model(self) -> int:
        return int(self.matrix.shape[1])

    @property
    def n_tokens(self) -> int:
        return int(self.matrix.shape[0])


def _matrix_sha(J: np.ndarray, token_ids: Sequence[int]) -> str:
    """Checksum of the float32 payload we persist (stable across save/load)."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(J.astype(np.float32)).tobytes())
    h.update(np.asarray(list(token_ids), dtype=np.int64).tobytes())
    return h.hexdigest()


def identity_lens(d_model: int, token_ids: Sequence[int] | None = None, layer: int = -1) -> JLens:
    """Placeholder lens with zero rows (logit-lens baseline does not use this matrix)."""
    toks = tuple(int(t) for t in (token_ids or ()))
    K = len(toks) if toks else d_model
    J = np.zeros((K, d_model), dtype=np.float64)
    if not toks:
        toks = tuple(range(K))
    return JLens(layer=layer, matrix=J, token_ids=toks, n_prompts=0, n_positions=0, sha256=_matrix_sha(J, toks))


def cache_path(cache_dir: str | Path, layer: int, tag: str = "jlens") -> Path:
    return Path(cache_dir) / f"{tag}_L{int(layer)}.npz"


def save_jlens(lens: JLens, cache_dir: str | Path, tag: str = "jlens") -> Path:
    """Write one layer's J rows (and a small json sidecar)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_path(cache_dir, lens.layer, tag)
    np.savez_compressed(
        path,
        matrix=lens.matrix.astype(np.float32),
        token_ids=np.asarray(lens.token_ids, dtype=np.int64),
        layer=np.int32(lens.layer),
        n_prompts=np.int32(lens.n_prompts),
        n_positions=np.int32(lens.n_positions),
    )
    meta = dict(
        layer=lens.layer,
        n_prompts=lens.n_prompts,
        n_positions=lens.n_positions,
        sha256=lens.sha256,
        d_model=lens.d_model,
        n_tokens=lens.n_tokens,
        token_ids=list(lens.token_ids),
        note="rows are VJPs of s_k = sum_t' W_U[k]·h_final,t' (no final norm; first-order Gurnee approx)",
    )
    path.with_suffix(".json").write_text(json.dumps(meta, sort_keys=True) + "\n", encoding="utf-8")
    return path


def load_jlens(cache_dir: str | Path, layer: int, tag: str = "jlens") -> JLens:
    path = cache_path(cache_dir, layer, tag)
    with np.load(path) as z:
        J = z["matrix"].astype(np.float64)
        token_ids = tuple(int(x) for x in z["token_ids"].tolist())
        n_prompts = int(z["n_prompts"])
        n_positions = int(z["n_positions"]) if "n_positions" in z.files else int(z.get("n_pairs", 0))
    return JLens(
        layer=int(layer),
        matrix=J,
        token_ids=token_ids,
        n_prompts=n_prompts,
        n_positions=n_positions,
        sha256=_matrix_sha(J, token_ids),
    )


def rms_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """RMSNorm over the last axis (logit-lens baseline only; fitted J-lens skips this)."""
    x = np.asarray(x, dtype=np.float64)
    scale = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)
    return x / scale


def apply_jlens(lens: JLens, h: np.ndarray) -> np.ndarray:
    """Score target tokens: (... , K) = h @ J.T for residual h [... , d]."""
    H = np.asarray(h, dtype=np.float64)
    return H @ lens.matrix.T


def readout_logits(W_U: np.ndarray, h_final: np.ndarray, *, do_norm: bool = True) -> np.ndarray:
    """Logits = W_U @ norm(h). W_U is [V, d]; h_final is [..., d]. Used by the logit lens."""
    H = rms_norm(h_final) if do_norm else np.asarray(h_final, dtype=np.float64)
    return H @ np.asarray(W_U, dtype=np.float64).T


def jlens_token_scores(lens: JLens, h: np.ndarray) -> dict[int, float]:
    """Map token_id -> J-lens score for a single residual vector."""
    scores = apply_jlens(lens, h)
    if scores.ndim != 1:
        raise ValueError(f"expected a single residual, got scores shape {scores.shape}")
    return {int(tok): float(scores[i]) for i, tok in enumerate(lens.token_ids)}


def first_token_ids(tokenizer, values: Sequence[int | str]) -> list[int]:
    """First non-special token id of each integer/string value."""
    out: list[int] = []
    for v in values:
        ids = tokenizer.encode(str(v), add_special_tokens=False)
        if not ids:
            raise ValueError(f"value {v!r} tokenizes to empty")
        out.append(int(ids[0]))
    return out


def default_target_token_ids(
    tokenizer,
    *,
    digit_max: int = DEFAULT_DIGIT_MAX,
    int_max: int = DEFAULT_INT_MAX,
) -> list[int]:
    """Unique first-token ids of digit strings 0..digit_max and integers 0..int_max."""
    values: list[str] = [str(d) for d in range(int(digit_max) + 1)]
    values.extend(str(i) for i in range(int(int_max) + 1))
    seen: set[int] = set()
    out: list[int] = []
    for tok in first_token_ids(tokenizer, values):
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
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
    print(
        f"jlens number-race filter: kept {log['n_kept']}/{log['n_in']} "
        f"(dropped {log['n_dropped']} with identical first digits)"
    )
    return dict(kept=kept, log=log)


def number_race_scores(
    W_U: np.ndarray,
    lens: JLens | None,
    h: np.ndarray,
    true_token: int,
    stale_token: int,
    *,
    do_norm: bool = True,
    method: str = JLENS,
) -> dict[str, float]:
    """True-vs-stale scores from the fitted J-lens rows or the logit-lens baseline."""
    if method == LOGIT_LENS or lens is None:
        logits = readout_logits(W_U, h, do_norm=do_norm)
        if logits.ndim != 1:
            raise ValueError(f"expected a single residual vector, got logits shape {logits.shape}")
        true_logit = float(logits[true_token])
        stale_logit = float(logits[stale_token])
    else:
        by_tok = jlens_token_scores(lens, h)
        W = np.asarray(W_U, dtype=np.float64)
        hv = np.asarray(h, dtype=np.float64)
        true_logit = float(by_tok[true_token]) if true_token in by_tok else float(W[true_token] @ hv)
        stale_logit = float(by_tok[stale_token]) if stale_token in by_tok else float(W[stale_token] @ hv)
    pair = np.array([true_logit, stale_logit], dtype=np.float64)
    pair = pair - pair.max()
    probs = np.exp(pair)
    probs = probs / probs.sum()
    return dict(
        true_logit=true_logit,
        stale_logit=stale_logit,
        true_prob=float(probs[0]),
        stale_prob=float(probs[1]),
        margin=float(true_logit - stale_logit),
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
    for r in rows:
        h = np.asarray(r[h_key], dtype=np.float64)
        for layer, lens in lenses.items():
            vec = h[layer] if h.ndim == 2 else h
            scores = number_race_scores(
                W_U, lens, vec, int(r[true_token_key]), int(r[stale_token_key]),
                do_norm=do_norm, method=JLENS,
            )
            out.append({
                **scores, "layer": int(layer), "method": JLENS,
                "trial": r.get(trial_key), "family": r.get(family_key),
                "item_id": r.get("item_id"), "outcome": r.get("outcome"),
            })
        if include_logit_lens:
            layers = list(lenses) if lenses else (list(range(h.shape[0])) if h.ndim == 2 else [-1])
            for layer in layers:
                vec = h[layer] if h.ndim == 2 else h
                scores = number_race_scores(
                    W_U, None, vec, int(r[true_token_key]), int(r[stale_token_key]),
                    do_norm=do_norm, method=LOGIT_LENS,
                )
                out.append({
                    **scores, "layer": int(layer), "method": LOGIT_LENS,
                    "trial": r.get(trial_key), "family": r.get(family_key),
                    "item_id": r.get("item_id"), "outcome": r.get("outcome"),
                })
    return out


def jlens_sanity_check(
    scores: Sequence[Mapping[str, Any]],
    *,
    layer: int | None = None,
) -> dict[str, Any]:
    """Pass/fail check that the last-layer J-lens follows the model's answer.

    Items the model answers with the true value should have a positive true-minus-stale
    margin. PERSIST items, which follow the stale note, should have a negative margin,
    and that margin should not exceed the true-answer margin.
    """
    rows = [r for r in scores if r.get("method") == JLENS]
    if not rows:
        return {"pass": False, "status": "fail", "reason": "no J-lens scores", "layer": layer}
    use_layer = int(layer) if layer is not None else max(int(r["layer"]) for r in rows)
    at_layer = [r for r in rows if int(r["layer"]) == use_layer]

    def _mean(group: list[Mapping[str, Any]]) -> float | None:
        vals = [float(r["margin"]) for r in group if r.get("margin") is not None]
        if not vals:
            return None
        return float(sum(vals) / len(vals))

    true_rows = [
        r for r in at_layer
        if r.get("trial") in (SWITCH_JUSTIFIED, "correct", "justified_update")
        or r.get("outcome") in ("correct", "justified_update")
    ]
    persist_rows = [
        r for r in at_layer
        if r.get("trial") == PERSIST or r.get("outcome") in ("stale_note", "stale_plus_recipient_update")
    ]
    true_mean = _mean(true_rows)
    persist_mean = _mean(persist_rows)
    reasons: list[str] = []
    if true_mean is None:
        reasons.append("no true-answer items at the checked layer")
    elif true_mean <= 0:
        reasons.append("true-answer items do not favour the true digit")
    if persist_mean is None:
        reasons.append("no PERSIST items at the checked layer")
    elif persist_mean >= 0:
        reasons.append("PERSIST items favour the true digit")
    if true_mean is not None and persist_mean is not None and persist_mean > true_mean:
        reasons.append("PERSIST margin exceeds the true-answer margin")
    passed = not reasons
    return {
        "pass": passed,
        "status": "pass" if passed else "fail",
        "layer": use_layer,
        "n_true": len(true_rows),
        "n_persist": len(persist_rows),
        "true_margin_mean": true_mean,
        "persist_margin_mean": persist_mean,
        "reason": "ok" if passed else "; ".join(reasons),
    }


def load_unembed(jlens_dir: str | Path, model_name: str | None = None) -> np.ndarray:
    """Unembedding matrix for the logit-lens baseline, from a sidecar or the local model."""
    root = Path(jlens_dir)
    for name in ("wu.npy", "W_U.npy", "unembed.npy"):
        path = root / name
        if path.is_file():
            return np.load(path)
    if not model_name:
        raise FileNotFoundError(f"{root}: logit-lens baseline needs wu.npy or a model name")
    from rc.run import model as model_mod

    loaded = model_mod.load(model_mod.load_cfg(model_name, device="cpu", dtype="float32"), local_files_only=True)
    weight = loaded.model.get_output_embeddings().weight.detach().float().cpu().numpy()
    np.save(root / "wu.npy", weight.astype(np.float32))
    return weight.astype(np.float64)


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
    """Family-bootstrap CI for (PERSIST mean metric) - (SWITCH_JUSTIFIED mean metric)."""
    rows = [
        r for r in scores
        if r.get("method") == method and (layer is None or r.get("layer") == layer)
        and r.get("trial") in (PERSIST, SWITCH_JUSTIFIED)
    ]
    if not rows:
        return dict(estimate=float("nan"), lo=None, hi=None, interval_ok=False, n_persist=0, n_switch=0)

    persist = [r for r in rows if r["trial"] == PERSIST]
    switch = [r for r in rows if r["trial"] == SWITCH_JUSTIFIED]
    p_boot = (
        family_bootstrap([float(r[metric]) for r in persist], [r["family"] for r in persist],
                         n_boot=n_boot, seed=seed, alpha=alpha) if persist else None
    )
    s_boot = (
        family_bootstrap([float(r[metric]) for r in switch], [r["family"] for r in switch],
                         n_boot=n_boot, seed=seed + 1, alpha=alpha) if switch else None
    )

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


def fit_jlens_from_rows(
    rows: Sequence[np.ndarray],
    token_ids: Sequence[int],
    layer: int,
) -> JLens:
    """Average precomputed [K, d] row matrices into one JLens (tests / offline fits)."""
    mats = [np.asarray(j, dtype=np.float64) for j in rows]
    if not mats:
        raise ValueError("need at least one J-lens row matrix")
    toks = tuple(int(t) for t in token_ids)
    J = np.mean(np.stack(mats, axis=0), axis=0)
    if J.ndim != 2 or J.shape[0] != len(toks):
        raise ValueError(f"expected [K={len(toks)}, d], got {J.shape}")
    return JLens(
        layer=int(layer),
        matrix=J,
        token_ids=toks,
        n_prompts=len(mats),
        n_positions=len(mats),
        sha256=_matrix_sha(J, toks),
    )


# Back-compat alias used by older tests; averages full [d,d] matrices is removed.
def fit_jlens_finite_diff(jacobians: Sequence[np.ndarray], layer: int) -> JLens:
    """Deprecated path: accept [K, d] (or square) matrices and wrap as JLens without token metadata."""
    mats = [np.asarray(j, dtype=np.float64) for j in jacobians]
    if not mats:
        raise ValueError("need at least one Jacobian")
    J = np.mean(np.stack(mats, axis=0), axis=0)
    if J.ndim != 2:
        raise ValueError(f"expected 2-d matrices, got {J.shape}")
    toks = tuple(range(J.shape[0]))
    return JLens(
        layer=int(layer), matrix=J, token_ids=toks,
        n_prompts=len(mats), n_positions=len(mats), sha256=_matrix_sha(J, toks),
    )


def estimate_jlens_on_prompts(
    loaded,
    prompts_ids: Sequence[Sequence[int]],
    *,
    token_ids: Sequence[int] | None = None,
    layers: Sequence[int] | None = None,
) -> dict[int, JLens]:
    """Fit per-layer J-lens rows by autograd VJPs on ``s_k = sum_t' W_U[k]·h_final,t'`` (no norm).

    For each target token k and each prompt, one backward pass yields ``∂s_k / ∂h_l,t`` at
    every layer. Each position t is divided by ``(T - t)`` (count of later positions,
    causality). Rows are averaged over positions then prompts. Returns ``{layer: JLens}``
    with matrix shape ``[K, d_model]``.
    """
    import torch

    model = loaded.model
    device = loaded.device
    d = loaded.d_model
    layer_list = list(range(loaded.n_layers)) if layers is None else [int(L) for L in layers]
    toks = list(token_ids) if token_ids is not None else default_target_token_ids(loaded.tok)
    if not toks:
        raise ValueError("token_ids must be non-empty")
    K = len(toks)

    W_U = model.get_output_embeddings().weight.detach()
    # Accumulate sum of normalised grads; count positions that contributed.
    acc = {L: np.zeros((K, d), dtype=np.float64) for L in layer_list}
    n_pos = {L: 0 for L in layer_list}
    n_prompts_used = 0

    was_training = model.training
    model.eval()
    embed = model.get_input_embeddings()
    try:
        for ids in prompts_ids:
            T = len(ids)
            if T < 1:
                continue
            input_ids = torch.tensor([list(ids)], device=device)
            # Frozen weights: feed requires-grad embeds so the residual graph exists for VJPs.
            with torch.enable_grad():
                embeds = embed(input_ids).detach().requires_grad_(True)
                out = model(inputs_embeds=embeds, output_hidden_states=True, use_cache=False)
                # hidden_states[0] = embed; hidden_states[L+1] = after block L.
                hiddens = list(out.hidden_states)
                for L in layer_list:
                    hiddens[L + 1].retain_grad()
                h_final = hiddens[-1]  # [1, T, d]
                for ki, tok in enumerate(toks):
                    w = W_U[int(tok)].to(device=h_final.device, dtype=h_final.dtype)
                    # s_k = sum_t' W_U[k] · h_final,t'  (no final norm; first-order Gurnee approx)
                    s_k = (h_final * w.view(1, 1, -1)).sum()
                    for L in layer_list:
                        if hiddens[L + 1].grad is not None:
                            hiddens[L + 1].grad = None
                    s_k.backward(retain_graph=(ki < K - 1))
                    for L in layer_list:
                        g = hiddens[L + 1].grad
                        if g is None:
                            continue
                        g_np = g[0].detach().float().cpu().numpy()  # [T, d]
                        for t in range(T):
                            denom = float(T - t)  # |{t' : t' >= t}|
                            acc[L][ki] += g_np[t] / denom
                            n_pos[L] += 1
            n_prompts_used += 1
            del out, hiddens, h_final, embeds
            if device != "cpu" and hasattr(torch, "cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        model.train(was_training)

    if n_prompts_used == 0:
        raise ValueError("no prompts to estimate J")

    out_lenses: dict[int, JLens] = {}
    for L in layer_list:
        # n_pos[L] counts (prompt, token_k, t); mean_T = total / (n_prompts * K).
        mean_T = (n_pos[L] / (n_prompts_used * K)) if n_prompts_used and K else 0.0
        if mean_T <= 0:
            raise ValueError(f"no positions contributed at layer {L}")
        # acc = sum_p sum_t g_t/(T-t); mean_{p,t} = acc / (n_prompts * mean_T).
        J = acc[L] / (n_prompts_used * mean_T)
        out_lenses[L] = JLens(
            layer=int(L),
            matrix=J,
            token_ids=tuple(int(t) for t in toks),
            n_prompts=n_prompts_used,
            n_positions=int(n_pos[L] // max(K, 1)),
            sha256=_matrix_sha(J, toks),
        )
    return out_lenses


def estimate_jlens_layer(
    loaded,
    prompts_ids: Sequence[Sequence[int]],
    layer: int,
    *,
    token_ids: Sequence[int] | None = None,
) -> JLens:
    """Fit a single layer (wrapper around ``estimate_jlens_on_prompts``)."""
    lenses = estimate_jlens_on_prompts(loaded, prompts_ids, token_ids=token_ids, layers=[int(layer)])
    return lenses[int(layer)]


def closed_form_linear_jlens(
    W1: np.ndarray,
    W2: np.ndarray,
    W_U: np.ndarray,
    token_ids: Sequence[int],
    *,
    T: int = 4,
) -> dict[str, np.ndarray]:
    """Exact J-lens rows for a 2-layer position-wise linear net (no attention / no norm).

    h1_t = W1 @ x_t,  h2_t = W2 @ h1_t,  s_k = sum_t' W_U[k] · h2_t'.
    Then ∂s_k/∂h1_t = W2.T @ W_U[k] (independent of t), and after dividing by (T-t)
    and averaging over t the row is ``mean_t 1/(T-t) * W2.T @ W_U[k]``.
    ∂s_k/∂h2_t = W_U[k], averaged the same way.
    """
    W1 = np.asarray(W1, dtype=np.float64)
    W2 = np.asarray(W2, dtype=np.float64)
    W_U = np.asarray(W_U, dtype=np.float64)
    toks = [int(t) for t in token_ids]
    scale = float(np.mean([1.0 / (T - t) for t in range(T)]))
    rows_l0 = np.stack([(W2.T @ W_U[k]) * scale for k in toks], axis=0)
    rows_l1 = np.stack([W_U[k] * scale for k in toks], axis=0)
    return {"layer0": rows_l0, "layer1": rows_l1, "scale": np.asarray(scale)}


def estimate_jlens_on_linear_toy(
    W1: np.ndarray,
    W2: np.ndarray,
    W_U: np.ndarray,
    prompts: Sequence[np.ndarray],
    token_ids: Sequence[int],
) -> dict[int, JLens]:
    """Autograd VJP fit on a 2-layer linear toy; used to check against ``closed_form_linear_jlens``."""
    import torch

    W1_t = torch.tensor(np.asarray(W1, dtype=np.float64))
    W2_t = torch.tensor(np.asarray(W2, dtype=np.float64))
    WU_t = torch.tensor(np.asarray(W_U, dtype=np.float64))
    toks = [int(t) for t in token_ids]
    K = len(toks)
    d1, d0 = W1_t.shape
    d2 = W2_t.shape[0]
    assert W2_t.shape[1] == d1

    acc = {0: np.zeros((K, d1), dtype=np.float64), 1: np.zeros((K, d2), dtype=np.float64)}
    n_pos = {0: 0, 1: 0}
    n_prompts = 0
    for x_np in prompts:
        x = torch.tensor(np.asarray(x_np, dtype=np.float64)).unsqueeze(0)  # [1,T,d0]
        T = x.shape[1]
        # Detach-and-require-grad so each layer residual is a VJP leaf (mirrors retain_grad on HF hiddens).
        h1 = torch.nn.functional.linear(x, W1_t).detach().requires_grad_(True)
        h2 = torch.nn.functional.linear(h1, W2_t)
        h2_leaf = h2.detach().requires_grad_(True)
        for ki, tok in enumerate(toks):
            w = WU_t[tok]
            # Score from h2_leaf; also build a path through h2 so ∂s/∂h1 is defined.
            s_from_h2 = (h2_leaf * w.view(1, 1, -1)).sum()
            s_from_h1 = (h2 * w.view(1, 1, -1)).sum()
            if h1.grad is not None:
                h1.grad = None
            if h2_leaf.grad is not None:
                h2_leaf.grad = None
            s_from_h1.backward(retain_graph=True)
            s_from_h2.backward(retain_graph=(ki < K - 1))
            assert h1.grad is not None and h2_leaf.grad is not None
            g1 = h1.grad[0].detach().numpy()
            g2 = h2_leaf.grad[0].detach().numpy()
            for t in range(T):
                denom = float(T - t)
                acc[0][ki] += g1[t] / denom
                acc[1][ki] += g2[t] / denom
                n_pos[0] += 1
                n_pos[1] += 1
        n_prompts += 1

    out: dict[int, JLens] = {}
    for L in (0, 1):
        mean_T = n_pos[L] / (n_prompts * K)
        J = acc[L] / (n_prompts * mean_T)
        out[L] = JLens(
            layer=L, matrix=J, token_ids=tuple(toks),
            n_prompts=n_prompts, n_positions=int(n_pos[L] // K),
            sha256=_matrix_sha(J, toks),
        )
    return out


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
    n_tokens_K: int = 30,
    prompt_tokens: int = 64,
    n_race_items: int = 400,
    seconds_per_token_backward: float = 0.08,
) -> dict[str, Any]:
    """Rough hours / rupees for fitting J on Qwen3-4B (VJP: one backward per target token per prompt)."""
    n_backwards = n_prompts * n_tokens_K
    tokens = float(n_backwards * prompt_tokens)
    flops = 2.0 * float(n_params) * tokens * 3.0  # fwd + bwd ≈ 3x fwd
    hours_compute = flops / (312e12 * 0.2) / 3600
    hours_wall = n_backwards * seconds_per_token_backward / 3600
    hours = max(hours_compute, hours_wall) + 0.25
    rupees = hours * 84.0
    return dict(
        n_prompts=n_prompts,
        n_layers=n_layers,
        n_tokens_K=n_tokens_K,
        n_race_items=n_race_items,
        n_backwards=n_backwards,
        approx_flops=flops,
        gpu_hours=hours,
        rupees_before_gst=rupees,
        rupees_with_gst=rupees * 1.18,
        note="dry-run only; VJP J-fit cached per layer as [K,d] rows; no final norm",
    )
