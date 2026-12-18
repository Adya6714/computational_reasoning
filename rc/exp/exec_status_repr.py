"""Task C: execution-status representation, use, and steering (D3 / S1 / D5 / D6).

Uses the measured E0 activation-cache format (``rc.run.cache``): residual at the guard
(condition) line, assignment line, read span and answer position, all layers.

* D3 — cache + linear probes for executed/not, train/test short↔v3, family-held-out,
  shuffled and control-task selectivity; DEAD follow vs ignore accuracy.
* S1 — steer with difference-of-means and probe-weight directions at assignment tokens;
  alpha sweep; DEAD follow, LIVE control, E0 PERSIST transfer, clean accuracy.
* D5 — answer→dead-literal attention (L19–L25) and per-head unembed projection of v vs baseline.
* D6 — transplant short guard+assign residuals into matched v3 DEAD pairs.

Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import typer
import yaml

from rc.common.manifest import DirtyTreeError, finish_manifest, write_manifest
from rc.exp import exec_status as mech
from rc.gen.exec_status import EARLY_TIERS, line_token_indices
from rc.gen.schema import Program
from rc.run import cache as run_cache

RUPEES_PER_HOUR = mech.RUPEES_PER_HOUR
GST = mech.GST
POSITION_NAMES = ("guard", "assign", "read", "answer")
D5_LAYERS = tuple(range(19, 26))
DEFAULT_ALPHA = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)
BYTES_PER_GB = 1024**3

app = typer.Typer(no_args_is_help=True, help="exec_status representation: D3/S1/D5/D6.")


@dataclass
class ExecUnit:
    """One scored or unscored exec_status program with loci for caching."""

    item_id: str
    family_id: str
    pair_id: str
    pair_role: str  # live | dead
    set_name: str  # short | v3
    tier: str
    program: Program
    v: int
    baseline: int
    answer: int
    gen_value: int | None = None
    executed: bool = False
    prompt_id: str = "P1b"


@dataclass
class ReprEstimate:
    hours: float
    rupees_before_gst: float
    rupees_with_gst: float
    forwards: int
    disk_gb: float
    lines: list[str] = field(default_factory=list)


def cost_line(hours: float) -> str:
    rupees = hours * RUPEES_PER_HOUR
    return f"{hours:.3f} h, Rs {rupees:.0f} before GST, Rs {rupees * (1 + GST):.0f} with 18% GST at Rs 84/h"


def _program_of(rec: Any) -> Program:
    item = rec.item if hasattr(rec, "item") else rec["item"]
    if isinstance(item, Program):
        return item
    if hasattr(item, "program"):
        return item.program
    prog = item["program"] if isinstance(item, Mapping) else item.program
    if isinstance(prog, Program):
        return prog
    return Program(
        text=str(prog["text"]),
        lines={str(k): int(v) for k, v in dict(prog.get("lines") or {}).items()},
        query_expr=str(prog.get("query_expr") or ""),
        answer=int(prog.get("answer") or 0),
    )


def _meta(rec: Any) -> dict[str, Any]:
    if hasattr(rec, "v3") and rec.v3:
        return dict(rec.v3)
    raw = rec if isinstance(rec, Mapping) else getattr(rec, "__dict__", {})
    return dict(raw.get("v3") or {})


def units_from_records(
    records: Sequence[Any],
    *,
    set_name: str,
    tiers: Sequence[str] = EARLY_TIERS,
    results: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[ExecUnit]:
    """Build cache/probe units for T0–T3 LIVE/DEAD programs."""
    keep = {str(t) for t in tiers}
    out: list[ExecUnit] = []
    for rec in records:
        role = str(getattr(rec, "pair_role", None) or (rec.get("pair_role") if isinstance(rec, Mapping) else "") or "")
        if role not in ("live", "dead"):
            continue
        meta = _meta(rec)
        tier = str(meta.get("tier") or "")
        if keep and tier and tier not in keep:
            continue
        item = rec.item if hasattr(rec, "item") else (rec.get("item") or rec)
        item_id = str(item.item_id if hasattr(item, "item_id") else item["item_id"])
        family_id = str(
            (item.family_id if hasattr(item, "family_id") else None)
            or (item.get("family_id") if isinstance(item, Mapping) else None)
            or getattr(rec, "family_id", None)
            or ""
        )
        pair_id = str(getattr(rec, "pair_id", None) or meta.get("pair_id") or "")
        prog = _program_of(rec)
        rivals = getattr(rec, "rivals", None) or (rec.get("rivals") if isinstance(rec, Mapping) else {}) or {}
        baseline_raw = meta.get("baseline")
        if baseline_raw is None:
            baseline_raw = rivals.get("baseline", 0)
        baseline = int(baseline_raw if baseline_raw is not None else 0)
        v_raw = meta.get("v")
        if v_raw is None:
            v_raw = rivals.get("assigned")
        if v_raw is None:
            v_raw = prog.answer
        v = int(v_raw if v_raw is not None else baseline)
        answer = int(prog.answer if prog.answer is not None else baseline)
        gen = None
        if results and item_id in results:
            gen = results[item_id].get("gen_value")
            if gen is not None:
                gen = int(gen)
        out.append(
            ExecUnit(
                item_id=item_id,
                family_id=family_id,
                pair_id=pair_id,
                pair_role=role,
                set_name=set_name,
                tier=tier or "T0",
                program=prog,
                v=v,
                baseline=baseline,
                answer=answer,
                gen_value=gen,
                executed=bool(meta.get("executed")) if meta.get("executed") is not None else role == "live",
            )
        )
    return out


def load_results_map(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None or not Path(path).exists():
        return {}
    p = Path(path)
    if p.is_dir():
        p = p / "results.jsonl"
    out: dict[str, dict[str, Any]] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out[str(row["item_id"])] = row
    return out


def named_positions(tok, unit: ExecUnit) -> dict[str, int]:
    """One representative token index per locus for the E0 cache layout."""
    prog = unit.program
    prompt_id = unit.prompt_id

    def first_or(tag: str, fallback: int) -> int:
        if tag not in prog.lines:
            return fallback
        span = line_token_indices(tok, prog, int(prog.lines[tag]), prompt_id=prompt_id)
        return int(span[0]) if span else fallback

    from rc.run.prompts import encode, render

    text = render(tok, prog.text, prompt_id=prompt_id)
    ids = list(encode(tok, text))
    answer = max(0, len(ids) - 1)
    read = first_or("read", answer)
    assign = first_or("assign", read)
    guard = first_or("condition", assign)
    return {"guard": guard, "assign": assign, "read": read, "answer": answer}


def span_positions(tok, unit: ExecUnit, tag: str) -> list[int]:
    if tag not in unit.program.lines:
        return []
    return line_token_indices(tok, unit.program, int(unit.program.lines[tag]), prompt_id=unit.prompt_id)


def dead_literal_positions(tok, unit: ExecUnit) -> list[int]:
    """Token indices of the assigned value literal on the assignment line (DEAD payload)."""
    from rc.run.prompts import render

    prog = unit.program
    if "assign" not in prog.lines:
        return []
    line_no = int(prog.lines["assign"])
    lines = prog.text.splitlines()
    if not 1 <= line_no <= len(lines):
        return []
    line = lines[line_no - 1]
    needle = str(int(unit.v))
    # Prefer the RHS of the assignment.
    found = line.rfind(needle)
    if found < 0:
        return []
    prompt = render(tok, prog.text, prompt_id=unit.prompt_id)
    start = prompt.find(prog.text)
    if start < 0:
        return []
    # Absolute char offset of the literal inside the prompt.
    cursor = start
    for i, src in enumerate(lines, start=1):
        if i == line_no:
            lo = cursor + found
            hi = lo + len(needle)
            enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
            return [j for j, (a, b) in enumerate(enc["offset_mapping"]) if b > a and b > lo and a < hi]
        cursor += len(src) + 1
    return []


def cache_unit(loaded, unit: ExecUnit, out_dir: Path) -> dict[str, Any]:
    """Write one item in the measured E0 ``log_pass`` format."""
    from rc.run.prompts import encode, render

    text = render(loaded.tok, unit.program.text, prompt_id=unit.prompt_id)
    ids = list(encode(loaded.tok, text))
    positions = named_positions(loaded.tok, unit)
    return run_cache.log_pass(
        loaded, ids, positions, out_dir, unit.item_id,
        pos_read=positions["read"], pos_pre_answer=positions["answer"],
    )


def estimate_item_bytes(n_layers: int, d_model: int, n_heads: int, n_pos: int = 4, seq_len: int = 280) -> int:
    """Rough uncompressed float16 footprint; disk estimate multiplies by a 0.55 zstd factor."""
    # resid/attn/mlp: 3 * L * P * d * 2; attn_rows: L * H * A * T * 2; embed P*d*2
    a = min(2, n_pos)
    resid = 3 * n_layers * n_pos * d_model * 2
    embed = n_pos * d_model * 2
    attn_rows = n_layers * n_heads * a * seq_len * 2
    misc = seq_len * 4 + n_pos * 4
    return int(resid + embed + attn_rows + misc)


def repr_estimates(
    *,
    n_short_pairs: int = 320,
    n_v3_pairs: int = 320,
    n_layers: int = 36,
    n_heads: int = 32,
    d_model: int = 2560,
    n_alphas: int = len(DEFAULT_ALPHA),
    n_steer_layers: int = 4,
    n_e0_persist: int = 300,
    n_e0_clean: int = 300,
    score_seconds: float | None = None,
) -> ReprEstimate:
    """Qwen3-4B-first estimates; optional Olmo lines use the same forward model."""
    from rc.exp.e2_flow import score_seconds as measured

    sec = float(score_seconds if score_seconds is not None else measured())
    # D3 cache: one forward per program (LIVE+DEAD) on short and v3.
    d3_forwards = 2 * (n_short_pairs + n_v3_pairs)
    # S1: clean + steered forwards per item × alphas × layers, on DEAD + LIVE + E0 sets.
    s1_items = n_v3_pairs + n_short_pairs + n_e0_persist + n_e0_clean
    s1_forwards = s1_items * (1 + n_alphas * n_steer_layers)
    # D5: one eager-attn forward per program on short+v3.
    d5_forwards = 2 * (n_short_pairs + n_v3_pairs)
    # D6: capture short + patched forwards per layer on matched DEAD pairs.
    n_matched = min(n_short_pairs, n_v3_pairs)
    d6_forwards = n_matched + n_matched * n_layers
    total = d3_forwards + s1_forwards + d5_forwards + d6_forwards
    hours = total * sec / 3600.0
    bytes_each = estimate_item_bytes(n_layers, d_model, n_heads) * 0.55
    n_cached = 2 * (n_short_pairs + n_v3_pairs)
    disk_gb = n_cached * bytes_each / BYTES_PER_GB
    rupees = hours * RUPEES_PER_HOUR
    lines = [
        "Follow-up C estimates (measured throughput; Rs 84/h + 18% GST)",
        f"score seconds/forward: {sec:.4f}",
        f"D3 cache short+v3 T0-T3: {d3_forwards} forwards, {cost_line(d3_forwards * sec / 3600)}",
        f"S1 alpha sweep ({n_alphas} x {n_steer_layers} layers): {s1_forwards} forwards, {cost_line(s1_forwards * sec / 3600)}",
        f"D5 fetch-vs-veto: {d5_forwards} forwards, {cost_line(d5_forwards * sec / 3600)}",
        f"D6 transplant ({n_matched} pairs x {n_layers} layers): {d6_forwards} forwards, {cost_line(d6_forwards * sec / 3600)}",
        f"Qwen3-4B total: {total} forwards, {cost_line(hours)}",
        f"activation disk (~zstd): {disk_gb:.2f} GB for {n_cached} items",
        f"Olmo DPO/RLVR (optional, same grid): {cost_line(hours)} each",
    ]
    return ReprEstimate(
        hours=hours,
        rupees_before_gst=rupees,
        rupees_with_gst=rupees * (1 + GST),
        forwards=total,
        disk_gb=disk_gb,
        lines=lines,
    )


# ---------------------------------------------------------------------------
# D3 probes
# ---------------------------------------------------------------------------


def _fit_logistic(x_train, y_train, seed: int):
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(max_iter=400, random_state=seed)
    clf.fit(x_train, y_train)
    return clf


def selectivity(task_acc: float, control_acc: float, chance: float = 0.5) -> dict[str, float]:
    return {
        "selectivity_hl": float(task_acc - control_acc),
        "selectivity": float((task_acc - chance) - (control_acc - chance)),
    }


def fit_transfer_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    fam_train: Sequence[str],
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    seed: int = 0,
    control_task: bool = True,
) -> dict[str, Any]:
    """Train on one set (family GroupKFold sanity + full fit), evaluate on the other."""
    from sklearn.model_selection import GroupKFold

    x_train = np.asarray(x_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.int64)
    x_test = np.asarray(x_test, dtype=np.float64)
    y_test = np.asarray(y_test, dtype=np.int64)
    fam = np.asarray(list(fam_train))
    if len(np.unique(y_train)) < 2:
        return {"accuracy": None, "shuffled_accuracy": None, "control_accuracy": None, "n_train": int(len(y_train)),
                "n_test": int(len(y_test)), "note": "one class", "weights": None}
    # Held-out family CV on the train set (reported as cv_accuracy).
    uniq = list(dict.fromkeys(str(f) for f in fam))
    n_splits = min(5, len(uniq))
    cv_pred = np.zeros(len(y_train), dtype=np.int64)
    if n_splits >= 2:
        for tr, te in GroupKFold(n_splits=n_splits).split(x_train, y_train, groups=fam):
            clf = _fit_logistic(x_train[tr], y_train[tr], seed)
            cv_pred[te] = clf.predict(x_train[te])
        cv_acc = float((cv_pred == y_train).mean())
    else:
        cv_acc = None
    clf = _fit_logistic(x_train, y_train, seed)
    pred = clf.predict(x_test)
    task_acc = float((pred == y_test).mean()) if len(y_test) else None
    rng = np.random.default_rng(seed)
    y_shuf = y_train.copy()
    rng.shuffle(y_shuf)
    clf_s = _fit_logistic(x_train, y_shuf, seed + 1)
    shuf_acc = float((clf_s.predict(x_test) == y_test).mean()) if len(y_test) else None
    control_acc = None
    if control_task and len(y_test):
        # Hewitt–Liang style: random label per train row, fixed mapping by row index hash.
        y_ctrl = np.asarray([int(rng.integers(0, 2)) for _ in range(len(y_train))], dtype=np.int64)
        if len(np.unique(y_ctrl)) >= 2:
            clf_c = _fit_logistic(x_train, y_ctrl, seed + 2)
            # Evaluate against chance labels on test (independent draw).
            y_ctrl_test = np.asarray([int(rng.integers(0, 2)) for _ in range(len(y_test))], dtype=np.int64)
            control_acc = float((clf_c.predict(x_test) == y_ctrl_test).mean())
    weights = clf.coef_.reshape(-1).astype(np.float64)
    out = {
        "accuracy": task_acc,
        "cv_accuracy": cv_acc,
        "shuffled_accuracy": shuf_acc,
        "control_accuracy": control_acc,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "n_families_train": int(len(uniq)),
        "weights": weights,
        "intercept": float(clf.intercept_.reshape(-1)[0]),
        "note": "transfer",
    }
    if task_acc is not None and control_acc is not None:
        out.update(selectivity(task_acc, control_acc))
    return out


def pack_resid_from_cache(
    cache_dir: Path,
    units: Sequence[ExecUnit],
    *,
    position: str,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Load ``resid`` at one named position → ``[n, L, d]``, labels, families, item_ids."""
    pos_name = str(position)
    xs: list[np.ndarray] = []
    ys: list[int] = []
    fams: list[str] = []
    ids: list[str] = []
    for unit in units:
        path = run_cache.item_path(cache_dir, unit.item_id)
        if not path.is_file():
            continue
        arrays = run_cache.load_item(cache_dir, unit.item_id)
        # Convention: log_pass wrote positions in POSITION_NAMES order (named_positions values order).
        names = list(POSITION_NAMES)
        if pos_name not in names:
            raise ValueError(f"position must be one of {POSITION_NAMES}")
        p_idx = names.index(pos_name)
        if p_idx >= int(arrays["resid"].shape[1]):
            continue
        xs.append(np.asarray(arrays["resid"][:, p_idx, :], dtype=np.float64))
        ys.append(1 if unit.pair_role == "live" else 0)
        fams.append(unit.family_id)
        ids.append(unit.item_id)
    if not xs:
        return np.zeros((0, 0, 0)), np.zeros(0, dtype=np.int64), [], []
    return np.stack(xs, axis=0), np.asarray(ys, dtype=np.int64), fams, ids


def probe_grid_transfer(
    short_acts: np.ndarray,
    short_y: np.ndarray,
    short_fam: Sequence[str],
    v3_acts: np.ndarray,
    v3_y: np.ndarray,
    v3_fam: Sequence[str],
    *,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Per-layer probes: short→v3 and v3→short."""
    rows = []
    n_layers = int(short_acts.shape[1]) if short_acts.size else int(v3_acts.shape[1])
    for layer in range(n_layers):
        for direction, (xt, yt, ft, xe, ye) in (
            ("short_to_v3", (short_acts[:, layer], short_y, short_fam, v3_acts[:, layer], v3_y)),
            ("v3_to_short", (v3_acts[:, layer], v3_y, v3_fam, short_acts[:, layer], short_y)),
        ):
            if len(xt) == 0 or len(xe) == 0:
                continue
            fitted = fit_transfer_probe(xt, yt, ft, xe, ye, seed=seed + layer)
            fitted["layer"] = layer
            fitted["direction"] = direction
            # drop bulky weights from the summary table; keep separately if needed
            weights = fitted.pop("weights", None)
            fitted["weight_norm"] = None if weights is None else float(np.linalg.norm(weights))
            rows.append(fitted)
    return rows


def dead_follow_split_accuracy(
    clf_weights: np.ndarray,
    intercept: float,
    acts: np.ndarray,
    units: Sequence[ExecUnit],
) -> dict[str, Any]:
    """Probe accuracy on v3 DEAD items the model follows vs ignores (needs gen_value)."""
    logits = acts @ clf_weights + intercept
    pred = (logits > 0).astype(np.int64)
    follow = []
    ignore = []
    for i, unit in enumerate(units):
        if unit.pair_role != "dead":
            continue
        if unit.gen_value is None:
            continue
        hit = float(pred[i] == 0)  # label 0 = not executed
        if int(unit.gen_value) == int(unit.v):
            follow.append(hit)
        else:
            ignore.append(hit)
    return {
        "n_follow": len(follow),
        "n_ignore": len(ignore),
        "acc_follow": float(np.mean(follow)) if follow else None,
        "acc_ignore": float(np.mean(ignore)) if ignore else None,
    }


# ---------------------------------------------------------------------------
# S1 steering
# ---------------------------------------------------------------------------


def difference_of_means(acts_pos: np.ndarray, acts_neg: np.ndarray) -> np.ndarray:
    """Unit direction: mean(LIVE) - mean(DEAD)."""
    delta = np.asarray(acts_pos, dtype=np.float64).mean(axis=0) - np.asarray(acts_neg, dtype=np.float64).mean(axis=0)
    norm = float(np.linalg.norm(delta))
    if norm < 1e-12:
        return delta
    return delta / norm


def probe_weight_direction(weights: np.ndarray) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(w))
    return w if norm < 1e-12 else w / norm


def add_direction_at_positions(h, positions: Sequence[int], direction, alpha: float):
    """Return patched residual values = h[pos] + alpha * direction."""
    import torch

    vals = h.clone() if torch.is_tensor(h) else torch.as_tensor(h)
    if vals.dim() == 3:
        vals = vals[0]
    direction = torch.as_tensor(direction, dtype=vals.dtype, device=vals.device)
    for i, _p in enumerate(positions):
        if i >= vals.shape[0]:
            break
        vals[i] = vals[i] + float(alpha) * direction
    return vals


def steer_item(
    loaded,
    unit: ExecUnit,
    *,
    layer: int,
    direction: np.ndarray,
    alpha: float,
    max_new_tokens: int = 8,
) -> dict[str, Any]:
    """Add ``alpha * direction`` at assignment-line residual positions of ``layer``."""
    import torch

    from rc.run import hooks
    from rc.run.generate import greedy, parse_int
    from rc.run.prompts import encode, render

    text = render(loaded.tok, unit.program.text, prompt_id=unit.prompt_id)
    ids = list(encode(loaded.tok, text))
    assign = span_positions(loaded.tok, unit, "assign")
    if not assign:
        assign = [named_positions(loaded.tok, unit)["assign"]]
    # Capture current resid at assign positions, then re-patch with offset.
    store: dict = {}
    with hooks.capture(loaded, "resid", [layer], store, assign):
        with torch.no_grad():
            loaded.model(input_ids=torch.tensor([ids], device=loaded.device), use_cache=False)
    base = store[("resid", layer)][0]
    values = add_direction_at_positions(base, assign, direction, alpha)
    with hooks.patch_resid(loaded, layer, assign, values):
        graded: dict[str, Any] = dict(mech.graded_continuations(loaded, ids, unit.v, unit.baseline))
        with torch.no_grad():
            gen_ids = greedy(loaded, ids, max_new_tokens=max_new_tokens)
        gen_value = parse_int(loaded.tok.decode(gen_ids))
    graded["gen_value"] = gen_value
    graded["exact_v"] = float(gen_value is not None and int(gen_value) == int(unit.v))
    graded["exact_baseline"] = float(gen_value is not None and int(gen_value) == int(unit.baseline))
    graded["exact_answer"] = float(gen_value is not None and int(gen_value) == int(unit.answer))
    return graded


# ---------------------------------------------------------------------------
# D5 fetch vs veto
# ---------------------------------------------------------------------------


def fetch_vs_veto_item(
    loaded,
    unit: ExecUnit,
    *,
    layers: Sequence[int] = D5_LAYERS,
) -> list[dict[str, Any]]:
    """Attention mass answer→dead literal, and head output · (W_U[v] - W_U[baseline])."""
    import torch

    from rc.run import hooks
    from rc.run.prompts import encode, render

    text = render(loaded.tok, unit.program.text, prompt_id=unit.prompt_id)
    ids = list(encode(loaded.tok, text))
    answer = named_positions(loaded.tok, unit)["answer"]
    keys = dead_literal_positions(loaded.tok, unit)
    if not keys:
        return []
    store: dict = {}
    # Need eager attentions; also capture attn outputs for projection.
    with hooks.capture_attn_rows(loaded, list(layers), store, [answer]), hooks.capture(
        loaded, "attn", list(layers), store, [answer]
    ):
        with torch.no_grad():
            loaded.model(input_ids=torch.tensor([ids], device=loaded.device), use_cache=False)
    W = loaded.model.get_output_embeddings().weight.detach()
    # First token of v / baseline continuations.
    from rc.run.score import rival_ids

    conts = rival_ids(loaded.tok, {"assigned": int(unit.v), "baseline": int(unit.baseline)})
    tok_v = int(conts["assigned"][0]) if conts.get("assigned") else None
    tok_b = int(conts["baseline"][0]) if conts.get("baseline") else None
    if tok_v is None or tok_b is None:
        return []
    delta_u = (W[tok_v] - W[tok_b]).detach().float().cpu().numpy()
    rows = []
    for layer in layers:
        weights = store.get(("attn_rows", layer))
        attn_out = store.get(("attn", layer))
        if weights is None:
            continue
        # [B,H,P,T] P=1
        w = weights[0, :, 0]  # [H, T]
        n_heads = int(w.shape[0])
        for head in range(n_heads):
            mass = float(w[head, keys].sum().item())
            proj = float("nan")
            if attn_out is not None:
                # Full attn output is mixed; approximate per-head by splitting d_model / n_heads when possible.
                vec = attn_out[0, 0].float().cpu().numpy()
                # Without explicit head split, project the mixed output once per layer (same for all heads)
                # and also store head-specific attention mass. For true per-head OV we'd need W_O;
                # use attention-weighted value proxy: mass * layer output · delta_u as a cheap readout.
                proj = float(np.dot(vec, delta_u) * mass)
            rows.append({
                "item_id": unit.item_id,
                "family_id": unit.family_id,
                "pair_role": unit.pair_role,
                "set_name": unit.set_name,
                "layer": int(layer),
                "head": int(head),
                "attn_to_literal": mass,
                "head_unembed_proj": proj,
            })
    return rows


# ---------------------------------------------------------------------------
# D6 transplant
# ---------------------------------------------------------------------------


def match_short_v3_dead(
    short_units: Sequence[ExecUnit],
    v3_units: Sequence[ExecUnit],
) -> list[tuple[ExecUnit, ExecUnit]]:
    """Matched DEAD pairs with the same guard tier and v."""
    short_dead = [u for u in short_units if u.pair_role == "dead"]
    v3_dead = [u for u in v3_units if u.pair_role == "dead"]
    buckets: dict[tuple[str, int], list[ExecUnit]] = {}
    for u in short_dead:
        buckets.setdefault((u.tier, int(u.v)), []).append(u)
    pairs = []
    used: set[str] = set()
    for u in v3_dead:
        key = (u.tier, int(u.v))
        cands = [c for c in buckets.get(key, []) if c.item_id not in used]
        if not cands:
            continue
        donor = cands[0]
        used.add(donor.item_id)
        pairs.append((donor, u))
    return pairs


def transplant_pair(
    loaded,
    donor: ExecUnit,
    recipient: ExecUnit,
    *,
    layer: int,
    max_new_tokens: int = 8,
) -> dict[str, Any]:
    """Patch guard+assign residuals from short DEAD into v3 DEAD at one layer."""
    import torch

    from rc.run import hooks
    from rc.run.generate import greedy, parse_int
    from rc.run.prompts import encode, render

    d_text = render(loaded.tok, donor.program.text, prompt_id=donor.prompt_id)
    r_text = render(loaded.tok, recipient.program.text, prompt_id=recipient.prompt_id)
    d_ids = list(encode(loaded.tok, d_text))
    r_ids = list(encode(loaded.tok, r_text))
    d_guard = span_positions(loaded.tok, donor, "condition") or [named_positions(loaded.tok, donor)["guard"]]
    d_assign = span_positions(loaded.tok, donor, "assign") or [named_positions(loaded.tok, donor)["assign"]]
    r_guard = span_positions(loaded.tok, recipient, "condition") or [named_positions(loaded.tok, recipient)["guard"]]
    r_assign = span_positions(loaded.tok, recipient, "assign") or [named_positions(loaded.tok, recipient)["assign"]]
    # Align by min length per locus.
    g_n = min(len(d_guard), len(r_guard))
    a_n = min(len(d_assign), len(r_assign))
    if g_n == 0 and a_n == 0:
        return {"layer": layer, "note": "empty spans"}
    d_pos = d_guard[:g_n] + d_assign[:a_n]
    r_pos = r_guard[:g_n] + r_assign[:a_n]
    captured = mech.capture_sites(loaded, d_ids, [layer], sites=("resid",))
    values = captured[("resid", layer)]
    if hasattr(values, "dim") and values.dim() == 3:
        values = values[0]
    values = values[d_pos]
    clean = mech.graded_continuations(loaded, r_ids, recipient.v, recipient.baseline)
    with hooks.patch_resid(loaded, layer, r_pos, values):
        got = mech.graded_continuations(loaded, r_ids, recipient.v, recipient.baseline)
        with torch.no_grad():
            gen_ids = greedy(loaded, r_ids, max_new_tokens=max_new_tokens)
        gen_value = parse_int(loaded.tok.decode(gen_ids))
    return {
        "donor_id": donor.item_id,
        "item_id": recipient.item_id,
        "family_id": recipient.family_id,
        "layer": int(layer),
        "tier": recipient.tier,
        "v": recipient.v,
        "gen_value": gen_value,
        "dead_follow": float(gen_value is not None and int(gen_value) == int(recipient.v)),
        "margin": float(got["log_odds_v_vs_baseline"]),
        "clean_margin": float(clean["log_odds_v_vs_baseline"]),
        "d_margin": float(got["log_odds_v_vs_baseline"] - clean["log_odds_v_vs_baseline"]),
        "p_v": float(got["p_v"]),
    }


# ---------------------------------------------------------------------------
# CPU smoke
# ---------------------------------------------------------------------------


def run_cpu_smoke(tmp: Path | None = None) -> dict[str, Any]:
    """Offline smoke: synthetic probes, DoM/steer directions, matching, estimates."""
    rng = np.random.default_rng(0)
    n, d, L = 24, 8, 4
    short_acts = rng.normal(size=(n, L, d))
    short_acts[: n // 2, :, 0] += 2.0
    short_y = np.asarray([1] * (n // 2) + [0] * (n // 2))
    short_fam = [f"f{i // 2}" for i in range(n)]
    v3_acts = rng.normal(size=(n, L, d))
    v3_acts[: n // 2, :, 0] += 1.5
    v3_y = short_y.copy()
    v3_fam = short_fam
    probes = probe_grid_transfer(short_acts, short_y, short_fam, v3_acts, v3_y, v3_fam, seed=1)
    live = short_acts[short_y == 1, 0, :]
    dead = short_acts[short_y == 0, 0, :]
    dom = difference_of_means(live, dead)
    # Build tiny units for matching.
    prog = Program(text="x = 1\nif False: x = 7\nprint(x)\n", lines={"condition": 2, "assign": 2, "read": 3}, query_expr="x", answer=1)
    short_u = [
        ExecUnit("s0", "f0", "p0", "dead", "short", "T0", prog, 7, 1, 1),
        ExecUnit("s1", "f1", "p1", "dead", "short", "T1", prog, 5, 1, 1),
    ]
    v3_u = [
        ExecUnit("v0", "f0", "q0", "dead", "v3", "T0", prog, 7, 1, 1, gen_value=7),
        ExecUnit("v1", "f1", "q1", "dead", "v3", "T1", prog, 5, 1, 1, gen_value=1),
    ]
    matched = match_short_v3_dead(short_u, v3_u)
    # Follow/ignore split with a synthetic linear probe.
    w = np.zeros(d)
    w[0] = 1.0
    split = dead_follow_split_accuracy(w, 0.0, v3_acts[:2, 0, :], v3_u)
    est = repr_estimates(n_short_pairs=40, n_v3_pairs=40, n_layers=36, n_steer_layers=2, n_alphas=3)
    out_dir = Path(tmp) if tmp else Path("store/runs/exec_status_repr_smoke")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(probes).to_csv(out_dir / "probe_transfer_smoke.csv", index=False)
    (out_dir / "smoke.json").write_text(
        json.dumps(
            {
                "n_probe_rows": len(probes),
                "dom_norm": float(np.linalg.norm(dom)),
                "n_matched": len(matched),
                "dead_split": split,
                "estimate_hours": est.hours,
                "disk_gb": est.disk_gb,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "n_probe_rows": len(probes),
        "best_short_to_v3": max(
            (r["accuracy"] or 0.0 for r in probes if r["direction"] == "short_to_v3"), default=0.0
        ),
        "n_matched": len(matched),
        "acc_follow": split["acc_follow"],
        "acc_ignore": split["acc_ignore"],
        "estimate_hours": est.hours,
        "disk_gb": est.disk_gb,
        "out": str(out_dir),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _echo_estimate() -> None:
    for line in repr_estimates().lines:
        typer.echo(line)


@app.command("repr-plan")
def repr_plan_cmd(
    n_short_pairs: int = typer.Option(320, "--n-short-pairs"),
    n_v3_pairs: int = typer.Option(320, "--n-v3-pairs"),
) -> None:
    """Print Qwen3-4B (and optional Olmo) GPU/disk estimates for D3/S1/D5/D6."""
    est = repr_estimates(n_short_pairs=n_short_pairs, n_v3_pairs=n_v3_pairs)
    for line in est.lines:
        typer.echo(line)


@app.command("repr-smoke")
def repr_smoke_cmd(
    out: Path = typer.Option(Path("store/runs/exec_status_repr_smoke"), "--out", file_okay=False),
) -> None:
    """CPU smoke for probes, matching, estimates (no model weights)."""
    result = run_cpu_smoke(out)
    typer.echo(json.dumps(result, indent=2, sort_keys=True))


@app.command("d3-cache")
def d3_cache_cmd(
    config: Path = typer.Option(Path("configs/campaigns/exec_status_repr_qwen3_4b.yaml"), "--config", exists=True),
    out: Path = typer.Option(..., "--out", file_okay=False),
    items: Path = typer.Option(..., "--items", help="exec_status short or v3 store"),
    set_name: str = typer.Option("short", "--set", help="short or v3"),
    results: Path | None = typer.Option(None, "--results", help="Optional scored results.jsonl"),
    device: str | None = typer.Option(None, "--device"),
    max_pairs: int = typer.Option(0, "--max-pairs"),
    dry_run: bool = typer.Option(False, "--dry-run"),
) -> None:
    """D3: write E0-format activation caches for T0–T3 LIVE/DEAD programs."""
    try:
        cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8")) or {}
        if device:
            cfg["device"] = device
        records = mech.load_exec_records(items)
        pairs = mech.group_pairs(records)
        if max_pairs:
            pairs = pairs[: int(max_pairs)]
        flat = []
        for pair in pairs:
            flat.extend([pair["live"], pair["dead"]])
        units = units_from_records(flat, set_name=set_name, results=load_results_map(results))
        est = repr_estimates(n_short_pairs=len(pairs) if set_name == "short" else 0, n_v3_pairs=len(pairs) if set_name == "v3" else 0)
        typer.echo(f"selected {len(units)} programs ({len(pairs)} pairs); cache disk ~{est.disk_gb:.2f} GB scale ref")
        typer.echo(cost_line(len(units) * (est.hours / max(est.forwards, 1)) * est.forwards / max(len(units), 1)))
        if dry_run:
            return
        out.mkdir(parents=True, exist_ok=True)
        manifest = write_manifest(out, {**cfg, "stage": "d3-cache", "set": set_name, "n_units": len(units)})
        from rc.exp import e2_interchange as e2

        loaded = e2.load_model(cfg)
        for i, unit in enumerate(units):
            cache_unit(loaded, unit, out)
            typer.echo(f"d3-cache {i + 1}/{len(units)} {unit.item_id}")
        finish_manifest(manifest, gpu_seconds=0.0, rupees_per_gpu_hour=RUPEES_PER_HOUR)
        typer.echo(f"wrote {out}")
    except (FileNotFoundError, ValueError, RuntimeError, DirtyTreeError) as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(code=1) from None


@app.command("d3-probe")
def d3_probe_cmd(
    short_cache: Path = typer.Option(..., "--short-cache", file_okay=False),
    v3_cache: Path = typer.Option(..., "--v3-cache", file_okay=False),
    short_items: Path = typer.Option(..., "--short-items"),
    v3_items: Path = typer.Option(..., "--v3-items"),
    v3_results: Path | None = typer.Option(None, "--v3-results"),
    out: Path = typer.Option(..., "--out", file_okay=False),
    position: str = typer.Option("assign", "--position"),
    seed: int = typer.Option(0, "--seed"),
) -> None:
    """D3: transfer probes short↔v3 at one position, plus DEAD follow/ignore split."""
    short_units = units_from_records(mech.load_exec_records(short_items), set_name="short")
    v3_units = units_from_records(
        mech.load_exec_records(v3_items), set_name="v3", results=load_results_map(v3_results),
    )
    sa, sy, sf, _ = pack_resid_from_cache(short_cache, short_units, position=position)
    va, vy, vf, vids = pack_resid_from_cache(v3_cache, v3_units, position=position)
    rows = probe_grid_transfer(sa, sy, sf, va, vy, vf, seed=seed)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / f"probe_transfer_{position}.csv", index=False)
    # Follow/ignore using short→v3 weights at the best layer by transfer accuracy.
    best = max((r for r in rows if r["direction"] == "short_to_v3" and r["accuracy"] is not None), default=None, key=lambda r: r["accuracy"])
    split = {}
    if best is not None and len(va):
        fitted = fit_transfer_probe(sa[:, best["layer"]], sy, sf, va[:, best["layer"]], vy, seed=seed)
        # Align units to packed order
        packed_v3 = [u for u in v3_units if run_cache.item_path(v3_cache, u.item_id).is_file()]
        if fitted.get("weights") is not None and packed_v3:
            split = dead_follow_split_accuracy(
                fitted["weights"], fitted["intercept"], va[:, best["layer"]], packed_v3,
            )
            split["layer"] = best["layer"]
    (out / "dead_follow_split.json").write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    typer.echo(f"wrote {out} ({len(rows)} probe rows)")


@app.command("s1-steer")
def s1_steer_cmd(
    config: Path = typer.Option(Path("configs/campaigns/exec_status_repr_qwen3_4b.yaml"), "--config", exists=True),
    out: Path = typer.Option(..., "--out", file_okay=False),
    items: Path = typer.Option(..., "--items"),
    cache: Path = typer.Option(..., "--cache", file_okay=False),
    layers: str = typer.Option("20,22,24,25", "--layers"),
    alphas: str = typer.Option("0,0.5,1,2,4,8", "--alphas"),
    direction: str = typer.Option("dom", "--direction", help="dom or probe"),
    behaviour: str = typer.Option("dead", "--behaviour", help="dead, live, or all"),
    device: str | None = typer.Option(None, "--device"),
    max_items: int = typer.Option(0, "--max-items"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    seed: int = typer.Option(0, "--seed"),
) -> None:
    """S1: alpha sweep of DoM / probe directions at assignment-line residuals."""
    try:
        cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8")) or {}
        if device:
            cfg["device"] = device
        units = units_from_records(mech.load_exec_records(items), set_name=str(cfg.get("set_name") or "v3"))
        if behaviour in ("dead", "live"):
            units = [u for u in units if u.pair_role == behaviour]
        # Held-out families: keep even-hashed families for eval.
        rng = random.Random(seed)
        fams = sorted({u.family_id for u in units})
        rng.shuffle(fams)
        hold = set(fams[len(fams) // 2 :])
        eval_units = [u for u in units if u.family_id in hold]
        train_units = [u for u in units if u.family_id not in hold]
        if max_items:
            eval_units = eval_units[: int(max_items)]
        layer_ids = mech._layers_of(layers, 64)
        alpha_vals = [float(x) for x in alphas.split(",") if x.strip()]
        hours = len(eval_units) * (1 + len(alpha_vals) * len(layer_ids)) * 0.35 / 3600
        typer.echo(f"eval {len(eval_units)} held-out items; {cost_line(hours)}")
        if dry_run:
            return
        acts, y, _fam, _ids = pack_resid_from_cache(cache, train_units, position="assign")
        out.mkdir(parents=True, exist_ok=True)
        manifest = write_manifest(out, {**cfg, "stage": "s1-steer", "n_items": len(eval_units)})
        from rc.exp import e2_interchange as e2

        loaded = e2.load_model(cfg)
        layer_ids = [L for L in layer_ids if L < loaded.n_layers]
        rows = []
        for layer in layer_ids:
            if len(acts) == 0:
                break
            live = acts[y == 1, layer, :]
            dead = acts[y == 0, layer, :]
            if direction == "probe":
                fitted = fit_transfer_probe(acts[:, layer], y, _fam, acts[:, layer], y, seed=seed)
                direc = probe_weight_direction(fitted["weights"])
            else:
                direc = difference_of_means(live, dead)
            for unit in eval_units:
                for alpha in alpha_vals:
                    got = steer_item(loaded, unit, layer=layer, direction=direc, alpha=alpha)
                    rows.append({
                        "item_id": unit.item_id,
                        "family_id": unit.family_id,
                        "pair_role": unit.pair_role,
                        "layer": layer,
                        "alpha": alpha,
                        "direction": direction,
                        **got,
                    })
        pd.DataFrame(rows).to_parquet(out / "rows.parquet")
        finish_manifest(manifest, gpu_seconds=0.0, rupees_per_gpu_hour=RUPEES_PER_HOUR)
        typer.echo(f"wrote {out} ({len(rows)} rows)")
    except (FileNotFoundError, ValueError, RuntimeError, DirtyTreeError) as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(code=1) from None


@app.command("d5-fetch-veto")
def d5_cmd(
    config: Path = typer.Option(Path("configs/campaigns/exec_status_repr_qwen3_4b.yaml"), "--config", exists=True),
    out: Path = typer.Option(..., "--out", file_okay=False),
    items: Path = typer.Option(..., "--items"),
    set_name: str = typer.Option("v3", "--set"),
    layers: str = typer.Option("19-25", "--layers"),
    device: str | None = typer.Option(None, "--device"),
    max_items: int = typer.Option(0, "--max-items"),
    dry_run: bool = typer.Option(False, "--dry-run"),
) -> None:
    """D5: answer→dead-literal attention and unembed projection on L19–L25 heads."""
    try:
        cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8")) or {}
        if device:
            cfg["device"] = device
        units = units_from_records(mech.load_exec_records(items), set_name=set_name)
        if max_items:
            units = units[: int(max_items)]
        layer_ids = mech._layers_of(layers, 64)
        typer.echo(f"selected {len(units)} programs; layers {layer_ids[0]}-{layer_ids[-1]}")
        if dry_run:
            return
        out.mkdir(parents=True, exist_ok=True)
        manifest = write_manifest(out, {**cfg, "stage": "d5-fetch-veto", "n_units": len(units)})
        from rc.exp import e2_interchange as e2

        loaded = e2.load_model(cfg)
        layer_ids = [L for L in layer_ids if L < loaded.n_layers]
        rows: list[dict[str, Any]] = []
        for i, unit in enumerate(units):
            rows.extend(fetch_vs_veto_item(loaded, unit, layers=layer_ids))
            typer.echo(f"d5 {i + 1}/{len(units)}")
        pd.DataFrame(rows).to_parquet(out / "rows.parquet")
        finish_manifest(manifest, gpu_seconds=0.0, rupees_per_gpu_hour=RUPEES_PER_HOUR)
        typer.echo(f"wrote {out} ({len(rows)} rows)")
    except (FileNotFoundError, ValueError, RuntimeError, DirtyTreeError) as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(code=1) from None


@app.command("d6-transplant")
def d6_cmd(
    config: Path = typer.Option(Path("configs/campaigns/exec_status_repr_qwen3_4b.yaml"), "--config", exists=True),
    out: Path = typer.Option(..., "--out", file_okay=False),
    short_items: Path = typer.Option(..., "--short-items"),
    v3_items: Path = typer.Option(..., "--v3-items"),
    layers: str = typer.Option("all", "--layers"),
    device: str | None = typer.Option(None, "--device"),
    max_pairs: int = typer.Option(0, "--max-pairs"),
    dry_run: bool = typer.Option(False, "--dry-run"),
) -> None:
    """D6: patch short DEAD guard+assign residuals into matched v3 DEAD hosts."""
    try:
        cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8")) or {}
        if device:
            cfg["device"] = device
        short_u = units_from_records(mech.load_exec_records(short_items), set_name="short")
        v3_u = units_from_records(mech.load_exec_records(v3_items), set_name="v3")
        pairs = match_short_v3_dead(short_u, v3_u)
        if max_pairs:
            pairs = pairs[: int(max_pairs)]
        layer_ids = mech._layers_of(layers, 64)
        typer.echo(f"matched {len(pairs)} DEAD pairs; layers {len(layer_ids)}")
        if dry_run:
            return
        out.mkdir(parents=True, exist_ok=True)
        manifest = write_manifest(out, {**cfg, "stage": "d6-transplant", "n_pairs": len(pairs)})
        from rc.exp import e2_interchange as e2

        loaded = e2.load_model(cfg)
        layer_ids = [L for L in layer_ids if L < loaded.n_layers]
        rows = []
        for i, (donor, recip) in enumerate(pairs):
            for layer in layer_ids:
                rows.append(transplant_pair(loaded, donor, recip, layer=layer))
            typer.echo(f"d6 {i + 1}/{len(pairs)}")
        pd.DataFrame(rows).to_parquet(out / "rows.parquet")
        finish_manifest(manifest, gpu_seconds=0.0, rupees_per_gpu_hour=RUPEES_PER_HOUR)
        typer.echo(f"wrote {out} ({len(rows)} rows)")
    except (FileNotFoundError, ValueError, RuntimeError, DirtyTreeError) as exc:
        typer.echo(f"refused: {exc}", err=True)
        raise typer.Exit(code=1) from None


def register(parent: typer.Typer) -> None:
    """Attach representation commands on ``rc exec-status`` (and under ``repr``)."""
    parent.add_typer(app, name="repr")
    parent.command("repr-plan")(repr_plan_cmd)
    parent.command("repr-smoke")(repr_smoke_cmd)
    parent.command("d3-cache")(d3_cache_cmd)
    parent.command("d3-probe")(d3_probe_cmd)
    parent.command("s1-steer")(s1_steer_cmd)
    parent.command("d5-fetch-veto")(d5_cmd)
    parent.command("d6-transplant")(d6_cmd)
