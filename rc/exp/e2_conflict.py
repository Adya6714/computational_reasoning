"""Conflict-mechanism extensions for E2 knockout, head knockout and attention-output interchange.

Recipient items are selected from an E0 results file by behaviour (correct / PERSIST / other wrong).
Knockout targets line roles at configurable layer windows. Head-level knockout blocks one head at a
time. Attention-output interchange patches donor attention outputs into the recipient at the answer
position, across single layers and windows, and across the answer span.

Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import typer
import yaml

from rc.analysis.stats import family_bootstrap
from rc.common.manifest import DirtyTreeError, finish_manifest, write_manifest
from rc.exp import e2_flow as flow
from rc.exp import e2_interchange as e2
from rc.gen.schema import Program

BEHAVIOURS = ("correct", "persist", "other_wrong", "all")
LINE_ROLES = ("note", "update", "read", "init", "wrong_key")
DEFAULT_WINDOWS = ("16-19", "20-23", "22-25", "24-27")
DEFAULT_HEAD_LAYERS = "19-24"
DEFAULT_HEAD_ITEMS = 120
DEFAULT_INTERCHANGE = ("22", "22-24")
CORRECT_OUTCOMES = frozenset({"correct", "justified_update"})
PERSIST_OUTCOMES = frozenset({"stale_note", "stale_plus_recipient_update", "stale_plus_donor_update"})
PINNED_REVISION = flow.PINNED_REVISION
N_HEADS_DEFAULT = 32
N_PERSIST_DEFAULT = 490
HEAD_LAYER_COUNT = 6
METRICS = (
    "p_correct",
    "p_stale",
    "flip_stale_to_correct",
    "flip_correct_to_stale",
    "margin",
    "exact_match",
    "exact_recipient",
    "first_digit_transfer",
    "digit_count_transfer",
    "log_odds_donor_vs_recipient",
)


@dataclass
class ConflictItem:
    item_id: str
    family_id: str
    behaviour: str
    outcome: str
    program: Program
    answer: int
    stale: int | None
    rivals: dict[str, int]
    keys: tuple[str, ...] = ()
    target: str = ""
    cell: dict[str, Any] = field(default_factory=dict)


def behaviour_of(outcome: str) -> str:
    if outcome in CORRECT_OUTCOMES:
        return "correct"
    if outcome in PERSIST_OUTCOMES:
        return "persist"
    return "other_wrong"


def normalize_behaviour(behaviour: str) -> str:
    key = behaviour.strip().lower().replace("-", "_")
    aliases = {
        "persist": "persist",
        "stale": "persist",
        "stale_note": "persist",
        "correct": "correct",
        "other_wrong": "other_wrong",
        "other": "other_wrong",
        "all": "all",
    }
    if key not in aliases:
        raise ValueError(f"behaviour must be one of {BEHAVIOURS}, got {behaviour!r}")
    return aliases[key]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    text = Path(path).read_text(encoding="utf-8")
    for line in text.splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _resolve_results(path: Path) -> Path:
    p = Path(path)
    if p.is_dir():
        cand = p / "results.jsonl"
        if cand.is_file():
            return cand
        raise FileNotFoundError(f"{p}: need results.jsonl")
    return p


def _read_item_rows(path: Path) -> list[dict[str, Any]]:
    if path.name.endswith(".zst"):
        from rc.gen.splits import read_zstd_jsonl

        return list(read_zstd_jsonl(path))
    return read_jsonl(path)


def load_items(path: Path) -> dict[str, dict[str, Any]]:
    """Load E0 items, including v3 JSONL and the paired no-note twins stored beside them."""
    given = Path(path)
    p = given
    folder = given if given.is_dir() else given.parent
    if p.is_dir():
        for name in ("items.jsonl", "items.jsonl.zst"):
            if (p / name).is_file():
                p = p / name
                break
    rows = _read_item_rows(p)
    if given.is_dir() or p.name.startswith("items.jsonl"):
        for name in ("twins.jsonl", "twins.jsonl.zst"):
            twin = folder / name
            if twin.is_file():
                rows.extend(_read_item_rows(twin))
                break
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        item = row.get("item") or row
        out[str(item["item_id"])] = row
    return out


def sample_items(chosen: Sequence[Any], max_items: int | None, seed: int) -> list[Any]:
    """Seeded sample of selected items. ``max_items`` None or <= 0 keeps every item."""
    items = list(chosen)
    if max_items is None or int(max_items) <= 0 or len(items) <= int(max_items):
        return items
    rng = random.Random(int(seed))
    order = list(range(len(items)))
    rng.shuffle(order)
    keep = sorted(order[: int(max_items)])
    return [items[i] for i in keep]


def select_by_behaviour(
    results_path: Path,
    items_path: Path,
    behaviour: str = "persist",
    limit: int = 0,
) -> list[ConflictItem]:
    behaviour = normalize_behaviour(behaviour)
    items = load_items(items_path)
    chosen: list[ConflictItem] = []
    for row in read_jsonl(_resolve_results(results_path)):
        outcome = str(row.get("outcome") or "")
        label = behaviour_of(outcome)
        if behaviour != "all" and label != behaviour:
            continue
        item_id = str(row["item_id"])
        packed = items.get(item_id)
        if packed is None:
            continue
        item = packed.get("item") or packed
        prog = item["program"]
        raw_rivals = row.get("rivals") or packed.get("rivals") or {}
        rivals = {}
        if isinstance(raw_rivals, dict):
            for key, value in raw_rivals.items():
                if isinstance(value, dict):
                    continue
                try:
                    rivals[str(key)] = int(value)
                except (TypeError, ValueError):
                    continue
        raw_answer = row.get("answer") if row.get("answer") is not None else prog.get("answer")
        if raw_answer is None:
            raw_answer = rivals.get("none", 0)
        answer = int(raw_answer)
        stale = rivals.get("stale_note")
        cell = dict(item.get("cell") or {})
        chosen.append(
            ConflictItem(
                item_id=item_id,
                family_id=str(row.get("family_id") or item.get("family_id") or ""),
                behaviour=label,
                outcome=outcome,
                program=Program(
                    text=str(prog["text"]),
                    lines={str(k): int(v) for k, v in dict(prog.get("lines") or {}).items()},
                    query_expr=str(prog.get("query_expr") or ""),
                    answer=answer,
                ),
                answer=answer,
                stale=None if stale is None else int(stale),
                rivals=rivals or {"none": answer},
                keys=tuple(cell.get("keys") or ()),
                target=str(cell.get("target") or ""),
                cell=cell,
            )
        )
        if limit and len(chosen) >= limit:
            break
    return chosen


def parse_windows(spec: str | Sequence[str] | None, n_layers: int = 36) -> list[list[int]]:
    if spec is None or spec == "":
        parts = list(DEFAULT_WINDOWS)
    elif isinstance(spec, str):
        parts = [p.strip() for p in spec.split(",") if p.strip()]
    else:
        parts = [str(p).strip() for p in spec if str(p).strip()]
    windows: list[list[int]] = []
    for part in parts:
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
        else:
            lo = hi = int(part)
        if lo > hi:
            raise ValueError(f"window {part!r} is inverted")
        layers = [layer for layer in range(lo, hi + 1) if 0 <= layer < n_layers]
        if layers:
            windows.append(layers)
    if not windows:
        raise ValueError("no layer windows fall inside the model")
    return windows


def parse_layers(spec: str, n_layers: int = 36) -> list[int]:
    layers: list[int] = []
    for window in parse_windows(spec, n_layers=n_layers):
        layers.extend(window)
    return sorted(set(layers))


def other_key(item: ConflictItem) -> str | None:
    keys = item.keys
    if len(keys) < 2:
        return None
    queried = keys[0]
    if item.target and item.target != queried:
        return item.target
    return keys[1]


def wrong_key_line(item: ConflictItem) -> int | None:
    """Line that carries the non-queried record: the update line when it writes that key, else its first line."""
    key = other_key(item)
    lines = item.program.text.splitlines()
    update = item.program.lines.get("update")
    if key and update is not None and 1 <= int(update) <= len(lines) and key in lines[int(update) - 1]:
        return int(update)
    if key:
        for i, line in enumerate(lines, start=1):
            if key in line:
                return i
    init = item.program.lines.get("init")
    return int(init) if init is not None else None


def role_tokens(tok, item: ConflictItem, role: str, prompt_id: str) -> list[int]:
    prog = item.program
    if role == "note":
        return flow.note_tokens(tok, prog, prompt_id)
    if role == "update":
        line = prog.lines.get("update")
        return flow.line_tokens(tok, prog, int(line), prompt_id) if line else []
    if role == "read":
        line = prog.lines.get("read")
        return flow.line_tokens(tok, prog, int(line), prompt_id) if line else []
    if role == "init":
        line = prog.lines.get("init")
        return flow.line_tokens(tok, prog, int(line), prompt_id) if line else []
    if role == "wrong_key":
        line = wrong_key_line(item)
        return flow.line_tokens(tok, prog, int(line), prompt_id) if line else []
    raise ValueError(f"unknown line role {role!r}")


def digits_of(value: int | None) -> str:
    if value is None:
        return ""
    return str(abs(int(value)))


def first_digit(value: int | None) -> str:
    text = digits_of(value)
    return text[0] if text else ""


def softmax_prob(logp: Mapping[str, float], key: str) -> float:
    if key not in logp or not logp:
        return float("nan")
    vals = [float(v) for v in logp.values() if math.isfinite(float(v))]
    if not vals:
        return float("nan")
    peak = max(vals)
    denom = sum(math.exp(v - peak) for v in vals)
    return float(math.exp(float(logp[key]) - peak) / denom) if denom else float("nan")


def graded_scores(
    gen_value: int | None,
    donor_answer: int | None,
    recipient_answer: int | None,
    logp_donor: float | None,
    logp_recipient: float | None,
) -> dict[str, float]:
    exact = float(gen_value is not None and donor_answer is not None and int(gen_value) == int(donor_answer))
    first = float(
        gen_value is not None
        and donor_answer is not None
        and first_digit(gen_value) == first_digit(donor_answer)
        and first_digit(gen_value) != ""
    )
    count = float(
        gen_value is not None
        and donor_answer is not None
        and len(digits_of(gen_value)) == len(digits_of(donor_answer))
    )
    if logp_donor is None or logp_recipient is None:
        odds = float("nan")
    else:
        odds = float(logp_donor) - float(logp_recipient)
    match_recipient = float(
        gen_value is not None and recipient_answer is not None and int(gen_value) == int(recipient_answer)
    )
    return {
        "exact_match": exact,
        "exact_recipient": match_recipient,
        "first_digit_transfer": first,
        "digit_count_transfer": count,
        "log_odds_donor_vs_recipient": odds,
    }


def candidate_logp(logp: Mapping[str, float], value: int | None) -> float | None:
    if value is None:
        return None
    key = str(int(value))
    if key in logp:
        return float(logp[key])
    return None


def score_metrics(
    scored: Mapping[str, Any],
    *,
    answer: int,
    stale: int | None,
    donor_answer: int | None,
    clean: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    logp = dict(scored.get("logp") or {})
    p_correct = softmax_prob(logp, str(int(answer)))
    p_stale = softmax_prob(logp, str(int(stale))) if stale is not None else float("nan")
    lp_correct = candidate_logp(logp, answer)
    lp_stale = candidate_logp(logp, stale)
    margin = float("nan") if lp_correct is None or lp_stale is None else float(lp_correct) - float(lp_stale)
    gen = scored.get("gen_value")
    clean_gen = None if clean is None else clean.get("gen_value")
    flip_sc = float(
        clean_gen is not None
        and stale is not None
        and gen is not None
        and int(clean_gen) == int(stale)
        and int(gen) == int(answer)
    )
    flip_cs = float(
        clean_gen is not None
        and stale is not None
        and gen is not None
        and int(clean_gen) == int(answer)
        and int(gen) == int(stale)
    )
    graded = graded_scores(
        None if gen is None else int(gen),
        donor_answer,
        answer,
        candidate_logp(logp, donor_answer),
        lp_correct,
    )
    return {
        "p_correct": p_correct,
        "p_stale": p_stale,
        "flip_stale_to_correct": flip_sc,
        "flip_correct_to_stale": flip_cs,
        "margin": margin,
        "acc_correct": float(gen is not None and int(gen) == int(answer)),
        "acc_stale": float(stale is not None and gen is not None and int(gen) == int(stale)),
        **graded,
        "gen_value": gen,
    }


def summarize_family(
    rows: pd.DataFrame,
    group_cols: Sequence[str],
    metrics: Sequence[str] = METRICS,
    seed: int = 0,
) -> pd.DataFrame:
    out = []
    if rows.empty:
        return pd.DataFrame()
    for key, group in rows.groupby(list(group_cols), dropna=False, sort=False):
        key_t = key if isinstance(key, tuple) else (key,)
        rec: dict[str, Any] = dict(zip(group_cols, key_t, strict=True))
        rec["n_items"] = int(len(group))
        rec["n_families"] = int(group["family_id"].nunique())
        families = group["family_id"].astype(str).to_numpy()
        if "flip_stale_to_correct" in group:
            rec["flip_stale_to_correct_count"] = int(group["flip_stale_to_correct"].fillna(0).sum())
        if "flip_correct_to_stale" in group:
            rec["flip_correct_to_stale_count"] = int(group["flip_correct_to_stale"].fillna(0).sum())
        for metric in metrics:
            if metric not in group:
                continue
            vals = group[metric].astype(float).to_numpy()
            finite = np.isfinite(vals)
            if finite.sum() == 0:
                rec[metric] = None
                rec[f"{metric}_lo"] = None
                rec[f"{metric}_hi"] = None
                continue
            boot = family_bootstrap(
                vals[finite],
                families[finite],
                n_boot=1000,
                seed=seed,
                alpha=0.05,
                weighting="family",
                min_families=5,
            )
            rec[metric] = boot["estimate"]
            rec[f"{metric}_lo"] = boot["lo"]
            rec[f"{metric}_hi"] = boot["hi"]
        out.append(rec)
    return pd.DataFrame(out)


def query_positions_for(mask, anchors: Sequence[int]) -> list[int]:
    """Final-position queries: the named anchors and every later query that currently exists."""
    if not anchors:
        return []
    start = min(int(q) for q in anchors)
    length = int(mask.shape[-2])
    return [q for q in range(max(0, start), length)]


def apply_head_knockout_mask(mask, query_positions: Sequence[int], key_positions: Sequence[int], head: int, n_heads: int):
    """Block one head's attention from ``query_positions`` to ``key_positions``."""
    if mask is None:
        raise ValueError("attention mask is required for head knockout")
    edited = mask.clone()
    if edited.dim() != 4:
        raise ValueError("head knockout needs a 4D attention mask")
    if edited.shape[1] == 1 and n_heads > 1:
        edited = edited.expand(edited.shape[0], n_heads, edited.shape[2], edited.shape[3]).clone()
    if not 0 <= int(head) < edited.shape[1]:
        raise ValueError(f"head {head} outside 0..{edited.shape[1] - 1}")
    keys = [int(k) for k in key_positions if 0 <= int(k) < edited.shape[-1]]
    queries = [int(q) for q in query_positions if 0 <= int(q) < edited.shape[-2]]
    if not keys or not queries:
        return edited
    fill = flow.torch_min(edited) if edited.dtype.is_floating_point else False
    for q in queries:
        edited[:, int(head), q, keys] = fill
    return edited


def _mask_from_call(kwargs, args, hidden):
    import torch

    mask = kwargs.get("attention_mask")
    if mask is None and hidden is not None:
        dtype = hidden.dtype if hidden.dtype.is_floating_point else torch.float32
        mask = flow.causal_additive_mask(hidden.shape[0], hidden.shape[1], dtype, hidden.device)
    return mask


@contextmanager
def head_knockout(loaded, layer: int, head: int, query_positions: Sequence[int], key_positions: Sequence[int]):
    """Block final-position attention of one head to ``key_positions``."""
    handles = []
    n_heads = int(getattr(loaded, "n_heads", 1) or 1)

    def hook(module, args, kwargs):
        hidden = kwargs.get("hidden_states")
        if hidden is None and args:
            hidden = args[0]
        mask = _mask_from_call(kwargs, args, hidden)
        if mask is None or getattr(mask, "dim", lambda: 0)() != 4:
            return None
        kwargs = dict(kwargs)
        kwargs["attention_mask"] = apply_head_knockout_mask(
            mask, query_positions_for(mask, query_positions), key_positions, head, n_heads
        )
        return args, kwargs

    try:
        handles.append(loaded.attn(layer).register_forward_pre_hook(hook, with_kwargs=True))
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def role_knockout(loaded, layers: Sequence[int], query_positions: Sequence[int], key_positions: Sequence[int]):
    """Block final-position attention to one line role across ``layers``."""
    handles = []

    def make_hook():
        def hook(module, args, kwargs):
            hidden = kwargs.get("hidden_states")
            if hidden is None and args:
                hidden = args[0]
            mask = _mask_from_call(kwargs, args, hidden)
            if mask is None or getattr(mask, "dim", lambda: 0)() != 4:
                return None
            edited = mask.clone()
            for q in query_positions_for(edited, query_positions):
                edited = flow.apply_knockout_mask(edited, int(q), key_positions)
            kwargs = dict(kwargs)
            kwargs["attention_mask"] = edited
            return args, kwargs

        return hook

    try:
        for layer in layers:
            handles.append(loaded.attn(layer).register_forward_pre_hook(make_hook(), with_kwargs=True))
        yield
    finally:
        for handle in handles:
            handle.remove()


def answer_span_positions(pre_answer: int, n_digits: int, seq_len: int) -> list[int]:
    width = max(1, int(n_digits))
    end = min(max(seq_len - 1, 0), int(pre_answer))
    start = max(0, end - width + 1)
    return list(range(start, end + 1))


def answer_token_span(pre_answer: int, n_tokens: int) -> list[int]:
    width = max(1, int(n_tokens))
    return list(range(int(pre_answer), int(pre_answer) + width))


def align_right(values, n_positions: int):
    if values is None or n_positions <= 0:
        return values
    have = int(values.shape[0])
    if have == n_positions:
        return values
    if have > n_positions:
        return values[-n_positions:]
    idx = [min(i, have - 1) for i in range(n_positions)]
    return values[idx]


def pair_donors(items: Sequence[ConflictItem]) -> list[tuple[ConflictItem, ConflictItem]]:
    if len(items) < 2:
        return [(item, item) for item in items]
    pairs = []
    for i, item in enumerate(items):
        donor = items[(i + 1) % len(items)]
        if donor.answer == item.answer:
            for other in items:
                if other.item_id != item.item_id and other.answer != item.answer:
                    donor = other
                    break
        pairs.append((item, donor))
    return pairs


def score_item(
    loaded,
    ids: Sequence[int],
    item: ConflictItem,
    max_new_tokens: int,
    extra: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    values = {"correct": int(item.answer), **{k: int(v) for k, v in item.rivals.items()}}
    if item.stale is not None:
        values["stale_note"] = int(item.stale)
    values["correct"] = int(item.answer)
    if extra:
        values.update({str(k): int(v) for k, v in extra.items()})
    return flow.score_prompt(loaded, ids, values, max_new_tokens)


def prompt_ids(loaded, item: ConflictItem, prompt_id: str) -> tuple[list[int], dict[str, int]]:
    return e2.program_positions(loaded.tok, item.program, prompt_id=prompt_id)


def knockout_donor(item: ConflictItem) -> int:
    if item.behaviour == "persist" and item.stale is not None:
        return int(item.stale)
    return int(item.answer)


def run_role_knockout(
    loaded,
    items: Sequence[ConflictItem],
    *,
    windows: Sequence[Sequence[int]],
    roles: Sequence[str] = LINE_ROLES,
    prompt_id: str = "P1b",
    max_new_tokens: int = 8,
    log: Callable[[str], None] = print,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for i, item in enumerate(items):
        ids, pos = prompt_ids(loaded, item, prompt_id)
        query = int(pos["pos_pre_answer"])
        donor_answer = knockout_donor(item)
        clean = score_item(loaded, ids, item, max_new_tokens, extra={"donor": donor_answer})
        base = score_metrics(clean, answer=item.answer, stale=item.stale, donor_answer=donor_answer, clean=clean)
        rows.append({
            "item_id": item.item_id,
            "family_id": item.family_id,
            "behaviour": item.behaviour,
            "role": "clean",
            "window": "",
            **base,
        })
        for role in roles:
            keys = role_tokens(loaded.tok, item, role, prompt_id)
            if not keys:
                continue
            for window in windows:
                with role_knockout(loaded, window, [query], keys):
                    got = score_item(loaded, ids, item, max_new_tokens, extra={"donor": donor_answer})
                metrics = score_metrics(got, answer=item.answer, stale=item.stale, donor_answer=donor_answer, clean=clean)
                rows.append({
                    "item_id": item.item_id,
                    "family_id": item.family_id,
                    "behaviour": item.behaviour,
                    "role": role,
                    "window": f"{window[0]}-{window[-1]}",
                    "n_keys": len(keys),
                    **metrics,
                })
        log(f"conflict knockout {i + 1}/{len(items)}")
    frame = pd.DataFrame(rows)
    cells = summarize_family(frame[frame["role"] != "clean"] if len(frame) else frame, ["behaviour", "role", "window"])
    return rows, cells


def layer_head_table(rows: Sequence[Mapping[str, Any]] | pd.DataFrame) -> pd.DataFrame:
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    if frame.empty:
        return pd.DataFrame(columns=["layer", "head", "effect", "effect_margin", "effect_p_correct", "n_items"])
    grouped = frame.groupby(["layer", "head"], as_index=False).agg(
        effect=("effect", "mean"),
        effect_margin=("effect_margin", "mean"),
        effect_p_correct=("effect_p_correct", "mean"),
        n_items=("item_id", "count"),
    )
    return grouped.sort_values(["layer", "head"]).reset_index(drop=True)


def run_head_knockout(
    loaded,
    items: Sequence[ConflictItem],
    *,
    layers: Sequence[int],
    role: str = "note",
    prompt_id: str = "P1b",
    max_new_tokens: int = 8,
    log: Callable[[str], None] = print,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    n_heads = int(getattr(loaded, "n_heads", 1) or 1)
    for i, item in enumerate(items):
        ids, pos = prompt_ids(loaded, item, prompt_id)
        query = int(pos["pos_pre_answer"])
        keys = role_tokens(loaded.tok, item, role, prompt_id)
        donor_answer = knockout_donor(item)
        clean = score_item(loaded, ids, item, max_new_tokens, extra={"donor": donor_answer})
        clean_m = score_metrics(clean, answer=item.answer, stale=item.stale, donor_answer=donor_answer, clean=clean)
        for layer in layers:
            for head in range(n_heads):
                if not keys:
                    continue
                with head_knockout(loaded, int(layer), head, [query], keys):
                    got = score_item(loaded, ids, item, max_new_tokens, extra={"donor": donor_answer})
                metrics = score_metrics(got, answer=item.answer, stale=item.stale, donor_answer=donor_answer, clean=clean)
                effect = float(clean_m["acc_correct"]) - float(metrics["acc_correct"])
                effect_margin = float(clean_m["margin"]) - float(metrics["margin"])
                effect_p = float(clean_m["p_correct"]) - float(metrics["p_correct"])
                rows.append({
                    "item_id": item.item_id,
                    "family_id": item.family_id,
                    "behaviour": item.behaviour,
                    "role": role,
                    "layer": int(layer),
                    "head": int(head),
                    "effect": effect,
                    "effect_margin": effect_margin,
                    "effect_p_correct": effect_p,
                    **metrics,
                })
        log(f"head knockout {i + 1}/{len(items)}")
    frame = pd.DataFrame(rows)
    cells = summarize_family(frame, ["layer", "head", "role"], metrics=("effect", *METRICS))
    return rows, cells


def capture_attn(loaded, ids: Sequence[int], layers: Sequence[int], positions: Sequence[int]) -> dict[int, Any]:
    return flow.capture_site(loaded, ids, layers, positions, "attn")


@contextmanager
def patch_attn_present(loaded, layer: int, positions: Sequence[int], values):
    """Write donor attention outputs at positions that exist in the current sequence."""
    import torch

    from rc.run import hooks

    module = hooks.site_module(loaded, "attn", layer)
    tensor = values if torch.is_tensor(values) else torch.as_tensor(values)

    def hook(mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        new = h.clone()
        vals = tensor.to(device=h.device, dtype=h.dtype)
        if vals.dim() == 3:
            vals = vals[0]
        for i, pos in enumerate(positions):
            if i >= int(vals.shape[0]):
                break
            if 0 <= int(pos) < int(h.shape[1]):
                new[:, int(pos)] = vals[i]
        return (new, *out[1:]) if isinstance(out, tuple) else new

    handle = module.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def _donor_answer_ids(tok, answer: int) -> list[int]:
    from rc.run.prompts import encode

    return list(encode(tok, str(int(answer))))


def run_attn_interchange(
    loaded,
    items: Sequence[ConflictItem],
    *,
    layer_specs: Sequence[Sequence[int]],
    answer_span: bool = True,
    prompt_id: str = "P1b",
    max_new_tokens: int = 8,
    log: Callable[[str], None] = print,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    pairs = pair_donors(items)
    for i, (item, donor) in enumerate(pairs):
        ids, pos = prompt_ids(loaded, item, prompt_id)
        donor_ids, donor_pos = prompt_ids(loaded, donor, prompt_id)
        clean = score_item(loaded, ids, item, max_new_tokens, extra={"donor": int(donor.answer)})
        rec_answer_pos = int(pos["pos_pre_answer"])
        don_answer_pos = int(donor_pos["pos_pre_answer"])
        donor_ans_ids = _donor_answer_ids(loaded.tok, donor.answer)
        donor_ext = list(donor_ids) + donor_ans_ids
        modes: list[tuple[str, list[int], list[int], Sequence[int]]] = [
            ("answer", [rec_answer_pos], [don_answer_pos], donor_ids),
        ]
        if answer_span:
            span_n = max(len(donor_ans_ids), 1)
            modes.append((
                "span",
                answer_token_span(rec_answer_pos, span_n),
                answer_token_span(don_answer_pos, span_n),
                donor_ext,
            ))
        layers_needed = sorted({layer for window in layer_specs for layer in window})
        for mode, rec_positions, don_positions, capture_ids in modes:
            usable = [p for p in don_positions if 0 <= p < len(capture_ids)]
            if not usable:
                continue
            if len(usable) != len(don_positions):
                rec_positions = rec_positions[: len(usable)]
                don_positions = usable
            captured = capture_attn(loaded, capture_ids, layers_needed, don_positions)
            for window in layer_specs:
                with ExitStack() as stack:
                    for layer in window:
                        values = align_right(captured[layer], len(rec_positions))
                        stack.enter_context(patch_attn_present(loaded, int(layer), rec_positions, values))
                    got = score_item(loaded, ids, item, max_new_tokens, extra={"donor": int(donor.answer)})
                metrics = score_metrics(
                    got, answer=item.answer, stale=item.stale, donor_answer=donor.answer, clean=clean
                )
                rows.append({
                    "item_id": item.item_id,
                    "donor_id": donor.item_id,
                    "family_id": item.family_id,
                    "behaviour": item.behaviour,
                    "mode": mode,
                    "layers": f"{window[0]}-{window[-1]}" if len(window) > 1 else str(window[0]),
                    "n_positions": len(rec_positions),
                    "donor_answer": donor.answer,
                    **metrics,
                })
        log(f"attn interchange {i + 1}/{len(pairs)}")
    frame = pd.DataFrame(rows)
    cells = summarize_family(frame, ["behaviour", "mode", "layers"])
    return rows, cells


def score_seconds() -> float:
    return flow.score_seconds()


def estimate_hours(n_items: int, n_conditions: int) -> float:
    return n_items * n_conditions * score_seconds() / 3600.0


def plan_estimates(
    n_persist: int = N_PERSIST_DEFAULT,
    n_heads: int = N_HEADS_DEFAULT,
    n_roles: int = len(LINE_ROLES),
    n_windows: int = len(DEFAULT_WINDOWS),
    head_layers: int = HEAD_LAYER_COUNT,
) -> dict[str, Any]:
    knockout_conditions = 1 + n_roles * n_windows
    head_conditions = 1 + head_layers * n_heads
    # clean score, two donor captures, and four patched scores (answer/span x single layer/window)
    interchange_conditions = 1 + 2 + 4
    return {
        "n_persist": n_persist,
        "n_heads": n_heads,
        "knockout_conditions": knockout_conditions,
        "head_conditions": head_conditions,
        "interchange_conditions": interchange_conditions,
        "knockout_hours": estimate_hours(n_persist, knockout_conditions),
        "head_hours": estimate_hours(n_persist, head_conditions),
        "interchange_hours": estimate_hours(n_persist, interchange_conditions),
        "score_seconds": score_seconds(),
    }


def gpu_commands(
    e0_results: str = "store/runs/e0_v3_qwen/results.jsonl",
    items: str = "store/dev_v3",
    config: str = "configs/campaigns/e2_conflict.yaml",
) -> list[str]:
    return [
        (
            "uv run rc e2 conflict-knockout --config "
            f"{config} --e0-results {e0_results} --items {items} "
            "--behaviour persist --windows 16-19,20-23,22-25,24-27 "
            "--device cuda --out store/runs/e2_conflict_persist_knockout"
        ),
        (
            "uv run rc e2 conflict-heads --config "
            f"{config} --e0-results {e0_results} --items {items} "
            "--behaviour persist --role note --layers 19-24 --max-items 120 "
            "--device cuda --out store/runs/e2_conflict_heads"
        ),
        (
            "uv run rc e2 conflict-interchange --config "
            f"{config} --e0-results {e0_results} --items {items} "
            "--behaviour persist --layers 22,22-24 --answer-span "
            "--device cuda --out store/runs/e2_conflict_attn_interchange"
        ),
    ]


def format_plan(n_persist: int = N_PERSIST_DEFAULT, n_heads: int = N_HEADS_DEFAULT) -> list[str]:
    est = plan_estimates(n_persist=n_persist, n_heads=n_heads)
    cmds = gpu_commands()
    lines = [
        "E2 conflict-mechanism GPU plan (estimates only; no model loaded)",
        f"PERSIST items assumed: {n_persist}; heads assumed: {n_heads}; score seconds/condition: {est['score_seconds']:.4f}",
        "",
        "(a) PERSIST-item knockout",
        f"  {cmds[0]}",
        f"  conditions: {est['knockout_conditions']} (clean + {len(LINE_ROLES)} roles x {len(DEFAULT_WINDOWS)} windows)",
        f"  estimated A100 runtime: {est['knockout_hours']:.3f} h",
        "",
        "(b) head-level knockout",
        f"  {cmds[1]}",
        f"  conditions: {est['head_conditions']} (clean + layers 19-24 x {n_heads} heads, one line role)",
        f"  estimated A100 runtime: {est['head_hours']:.3f} h",
        "",
        "(c) attn-output interchange",
        f"  {cmds[2]}",
        (
            f"  conditions: {est['interchange_conditions']} "
            "(clean + answer/span captures + answer position and answer span; L22 and L22-24)"
        ),
        f"  estimated A100 runtime: {est['interchange_hours']:.3f} h",
        "",
        "cost: CPU plan only; A100 estimate uses the E2 flow score model (no GPU run here)",
    ]
    return lines


class _HookBox:
    def __init__(self) -> None:
        self._forward_pre_hooks: dict[int, Any] = {}
        self._next = 0

    def register_forward_pre_hook(self, hook, with_kwargs=False):
        self._next += 1
        self._forward_pre_hooks[self._next] = hook
        handle_id = self._next

        class _Handle:
            def remove(inner) -> None:
                self._forward_pre_hooks.pop(handle_id, None)

        return _Handle()


class MockTokenizer:
    chat_template = None

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids = [ord(ch) % 997 for ch in text]
        out: dict[str, Any] = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return out

    def decode(self, ids, skip_special_tokens=True) -> str:
        return "0"

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) % 997 for ch in text]


class MockLoaded:
    """Tiny stand-in used by the CPU smoke path. Scoring is deterministic and hook-aware."""

    def __init__(self, n_layers: int = 28, n_heads: int = 4, d_model: int = 8) -> None:
        self.tok = MockTokenizer()
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_model = d_model
        self.device = "cpu"
        self._attns = [_HookBox() for _ in range(n_layers)]
        self.model = self
        self.last_blocked = 0

    def attn(self, layer: int):
        return self._attns[layer]

    def __call__(self, *args, **kwargs):
        return None


def mock_score(item: ConflictItem, *, blocked: bool, prefer_stale: bool, gen: int | None = None) -> dict[str, Any]:
    answer = int(item.answer)
    stale = int(item.stale) if item.stale is not None else answer + 1
    logp = {
        str(answer): -0.2 if not (blocked and prefer_stale) else -1.4,
        str(stale): -1.1 if not (blocked and prefer_stale) else -0.1,
        str(answer + 7): -3.0,
    }
    if gen is None:
        if blocked and prefer_stale:
            gen = stale
        elif blocked:
            gen = stale if item.behaviour == "persist" else answer + 7
        else:
            gen = stale if item.behaviour == "persist" else answer
    if str(gen) not in logp:
        logp[str(gen)] = -0.8
    return {
        "logp": logp,
        "gen_value": gen,
        "gen_text": str(gen),
        "correct": gen == answer,
        "margin": logp[str(answer)] - logp[str(stale)],
    }


def smoke_program() -> Program:
    text = "\n".join([
        'inv = {"A": 4, "B": 7, "C": 5}',
        "box = inv",
        '# NOTE (cached earlier): inv["A"] is 3',
        'box["B"] = 9',
        'v = inv["A"]',
        "x = v * 3",
        "print(x)",
    ]) + "\n"
    lines = {"init": 1, "note_1": 3, "update": 4, "read": 5, "operator": 6, "print": 7}
    return Program(text=text, lines=lines, query_expr='inv["A"]', answer=12)


def smoke_items() -> list[ConflictItem]:
    prog = smoke_program()
    items = []
    specs = [
        ("i-correct", "fam-a", "correct", "correct", 12, 9),
        ("i-persist", "fam-b", "persist", "stale_note", 12, 9),
        ("i-other", "fam-c", "other_wrong", "other_integer", 12, 9),
        ("i-persist-2", "fam-d", "persist", "stale_note", 15, 9),
        ("i-correct-2", "fam-e", "correct", "justified_update", 18, 6),
        ("i-persist-3", "fam-f", "persist", "stale_note", 21, 9),
        ("i-persist-4", "fam-g", "persist", "stale_plus_recipient_update", 24, 6),
        ("i-persist-5", "fam-h", "persist", "stale_note", 27, 3),
        ("i-other-2", "fam-i", "other_wrong", "wrong_key", 30, 9),
    ]
    for item_id, fam, behaviour, outcome, answer, stale in specs:
        items.append(
            ConflictItem(
                item_id=item_id,
                family_id=fam,
                behaviour=behaviour,
                outcome=outcome,
                program=prog.model_copy(update={"answer": answer}),
                answer=answer,
                stale=stale,
                rivals={"none": answer, "stale_note": stale, "wrong_key": 21, "prior": 100},
                keys=("A", "B", "C"),
                target="B",
            )
        )
    return items


def run_smoke(out: Path | None = None) -> dict[str, Any]:
    """CPU smoke on a mocked forward pass: selection, role knockout, heads, interchange metrics."""
    items = smoke_items()
    selected = [item for item in items if item.behaviour == "persist"]
    loaded = MockLoaded()
    windows = parse_windows("16-19,20-23", n_layers=loaded.n_layers)

    knock_rows: list[dict[str, Any]] = []
    for item in selected:
        clean = mock_score(item, blocked=False, prefer_stale=True)
        knock_rows.append({
            "item_id": item.item_id,
            "family_id": item.family_id,
            "behaviour": item.behaviour,
            "role": "clean",
            "window": "",
            **score_metrics(clean, answer=item.answer, stale=item.stale, donor_answer=knockout_donor(item), clean=clean),
        })
        for role in LINE_ROLES:
            keys = role_tokens(loaded.tok, item, role, "P1b")
            for window in windows:
                with role_knockout(loaded, window, [4], keys or [1]):
                    prefer = role != "read"
                    got = mock_score(item, blocked=True, prefer_stale=prefer)
                knock_rows.append({
                    "item_id": item.item_id,
                    "family_id": item.family_id,
                    "behaviour": item.behaviour,
                    "role": role,
                    "window": f"{window[0]}-{window[-1]}",
                    "n_keys": len(keys),
                    **score_metrics(
                        got, answer=item.answer, stale=item.stale, donor_answer=knockout_donor(item), clean=clean
                    ),
                })
    knock = pd.DataFrame(knock_rows)
    knock_cells = summarize_family(knock[knock["role"] != "clean"], ["behaviour", "role", "window"])

    head_rows: list[dict[str, Any]] = []
    for item in selected:
        clean = mock_score(item, blocked=False, prefer_stale=True)
        clean_m = score_metrics(clean, answer=item.answer, stale=item.stale, donor_answer=knockout_donor(item), clean=clean)
        keys = role_tokens(loaded.tok, item, "note", "P1b") or [1]
        for layer in parse_layers("16-19", n_layers=loaded.n_layers):
            for head in range(loaded.n_heads):
                with head_knockout(loaded, layer, head, [4], keys):
                    got = mock_score(item, blocked=head == 0, prefer_stale=head != 0)
                metrics = score_metrics(
                    got, answer=item.answer, stale=item.stale, donor_answer=knockout_donor(item), clean=clean
                )
                head_rows.append({
                    "item_id": item.item_id,
                    "family_id": item.family_id,
                    "layer": layer,
                    "head": head,
                    "role": "note",
                    "effect": float(clean_m["acc_correct"]) - float(metrics["acc_correct"]),
                    "effect_margin": float(clean_m["margin"]) - float(metrics["margin"]),
                    "effect_p_correct": float(clean_m["p_correct"]) - float(metrics["p_correct"]),
                    **metrics,
                })
    heads = pd.DataFrame(head_rows)
    head_table = layer_head_table(heads)

    inter_rows: list[dict[str, Any]] = []
    for item, donor in pair_donors(selected):
        clean = mock_score(item, blocked=False, prefer_stale=True)
        for mode in ("answer", "span"):
            for layers in ("22", "22-24"):
                gen = donor.answer if mode == "span" else item.answer
                got = mock_score(item, blocked=True, prefer_stale=False, gen=gen)
                if str(donor.answer) not in got["logp"]:
                    got["logp"][str(donor.answer)] = -0.6 if mode == "span" else -1.8
                metrics = score_metrics(
                    got, answer=item.answer, stale=item.stale, donor_answer=donor.answer, clean=clean
                )
                inter_rows.append({
                    "item_id": item.item_id,
                    "donor_id": donor.item_id,
                    "family_id": item.family_id,
                    "behaviour": item.behaviour,
                    "mode": mode,
                    "layers": layers,
                    **metrics,
                })
    inter = pd.DataFrame(inter_rows)
    inter_cells = summarize_family(inter, ["behaviour", "mode", "layers"])

    result = {
        "n_selected": len(selected),
        "behaviours": sorted({item.behaviour for item in items}),
        "knockout_rows": len(knock),
        "knockout_cells": len(knock_cells),
        "head_rows": len(heads),
        "head_table": head_table.to_dict(orient="records"),
        "interchange_rows": len(inter),
        "interchange_cells": len(inter_cells),
        "roles_with_tokens": {
            role: len(role_tokens(loaded.tok, selected[0], role, "P1b")) for role in LINE_ROLES
        },
        "plan": format_plan(),
    }
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        knock.to_json(out / "smoke_knockout.jsonl", orient="records", lines=True)
        heads.to_json(out / "smoke_heads.jsonl", orient="records", lines=True)
        head_table.to_csv(out / "smoke_head_table.csv", index=False)
        inter.to_json(out / "smoke_interchange.jsonl", orient="records", lines=True)
        knock_cells.to_json(out / "smoke_knockout_cells.jsonl", orient="records", lines=True)
        (out / "plan.txt").write_text("\n".join(format_plan()) + "\n", encoding="utf-8")
    return result


def run_tiny_model(
    loaded,
    items: Sequence[ConflictItem] | None = None,
    *,
    prompt_id: str = "P1b",
    max_new_tokens: int = 2,
) -> dict[str, Any]:
    """CPU smoke on a real tiny model: one role window, one head, and attention-output interchange."""
    chosen = list(items) if items is not None else [item for item in smoke_items() if item.behaviour == "persist"][:2]
    if len(chosen) < 2:
        chosen = list(smoke_items())[:2]
    n_layers = int(loaded.n_layers)
    windows = parse_windows("0-1", n_layers=n_layers)
    knock_rows, knock_cells = run_role_knockout(
        loaded,
        chosen[:1],
        windows=windows,
        roles=("note", "read"),
        prompt_id=prompt_id,
        max_new_tokens=max_new_tokens,
        log=lambda _s: None,
    )
    head_rows, _head_cells = run_head_knockout(
        loaded,
        chosen[:1],
        layers=[0],
        role="note",
        prompt_id=prompt_id,
        max_new_tokens=max_new_tokens,
        log=lambda _s: None,
    )
    # Keep the head table small: the full head loop already ran one layer.
    table = layer_head_table(head_rows)
    layer_specs = parse_windows(f"0,0-{min(1, n_layers - 1)}", n_layers=n_layers)
    inter_rows, inter_cells = run_attn_interchange(
        loaded,
        chosen,
        layer_specs=layer_specs,
        answer_span=True,
        prompt_id=prompt_id,
        max_new_tokens=max_new_tokens,
        log=lambda _s: None,
    )
    return {
        "knockout_rows": knock_rows,
        "knockout_cells": knock_cells,
        "head_rows": head_rows,
        "head_table": table,
        "interchange_rows": inter_rows,
        "interchange_cells": inter_cells,
    }


def _load_cfg(config: Path) -> dict[str, Any]:
    return yaml.safe_load(Path(config).read_text(encoding="utf-8")) or {}


def _require_pin(cfg: dict[str, Any]) -> None:
    from rc.run.model import load_cfg

    model_cfg = load_cfg(cfg["model"])
    if str(model_cfg.revision) != PINNED_REVISION:
        raise ValueError(f"model revision {model_cfg.revision} is not the pinned Qwen3-4B revision")
    if e2.cfg_prompt_id(cfg) != "P1b":
        raise ValueError("E2 conflict runs use prompt P1b")


def _write_outputs(out: Path, rows: Sequence[Mapping[str, Any]], cells: pd.DataFrame, title: str, extra: Sequence[str]) -> None:
    frame = pd.DataFrame(list(rows))
    frame.to_parquet(out / "rows.parquet")
    cells.to_parquet(out / "cells.parquet")
    sort_col = "margin" if "margin" in cells.columns else (cells.columns[0] if len(cells.columns) else "margin")
    flow.write_summary(out / "summary.md", title, cells, extra, sort_col)


def run_conflict_stage(
    stage: str,
    config: Path,
    out: Path,
    e0_results: Path,
    items: Path,
    behaviour: str,
    windows: str | None,
    layers: str | None,
    role: str,
    answer_span: bool,
    limit: int,
    dry_run: bool,
    device: str | None,
    echo: Callable[[str], None] = print,
    max_items: int | None = None,
    layers_override: str | None = None,
) -> None:
    cfg = _load_cfg(config)
    if device:
        cfg["device"] = device
    _require_pin(cfg)
    if layers is None and layers_override:
        layers = layers_override
    selected = select_by_behaviour(e0_results, items, behaviour=behaviour, limit=limit)
    if max_items is None and stage == "heads" and not limit:
        max_items = int(cfg.get("head_max_items") or DEFAULT_HEAD_ITEMS)
    seed = int(cfg.get("seed") or 0)
    selected = sample_items(selected, max_items, seed)
    if stage == "heads":
        layer_spec = layers or str(cfg.get("head_layers") or DEFAULT_HEAD_LAYERS)
        n_layers_est = len(parse_layers(layer_spec, n_layers=64))
        conditions = 1 + n_layers_est * N_HEADS_DEFAULT
    elif stage == "knockout":
        n_windows = len(parse_windows(windows or cfg.get("windows"), n_layers=64))
        conditions = 1 + len(tuple(cfg.get("roles") or LINE_ROLES)) * n_windows
    else:
        conditions = 7
    hours = estimate_hours(len(selected), conditions)
    estimate_line = (
        f"estimate: {len(selected)} items, {conditions} conditions, "
        f"{hours:.3f} h, Rs {hours * 84:.0f} at Rs 84/h"
    )
    if dry_run:
        for line in format_plan(n_persist=len(selected) or N_PERSIST_DEFAULT):
            echo(line)
        echo(f"selected {len(selected)} items for behaviour={normalize_behaviour(behaviour)}")
        echo(estimate_line)
        return
    echo(estimate_line)
    if not selected:
        raise ValueError(f"no items selected for behaviour={behaviour}")
    t0 = time.time()
    manifest = write_manifest(out, {**cfg, "stage": stage, "behaviour": behaviour, "n_items": len(selected)})
    loaded = e2.load_model(cfg)
    prompt_id = e2.cfg_prompt_id(cfg)
    max_new = int(cfg.get("max_new_tokens", 8))
    if stage == "knockout":
        win = parse_windows(windows or cfg.get("windows"), n_layers=loaded.n_layers)
        rows, cells = run_role_knockout(
            loaded, selected, windows=win, roles=tuple(cfg.get("roles") or LINE_ROLES),
            prompt_id=prompt_id, max_new_tokens=max_new, log=echo,
        )
        _write_outputs(out, rows, cells, "E2 conflict role knockout", [f"items: {len(selected)}", f"behaviour: {behaviour}"])
    elif stage == "heads":
        if role not in LINE_ROLES:
            raise ValueError(f"role must be one of {LINE_ROLES}, got {role!r}")
        layer_ids = parse_layers(layers or str(cfg.get("head_layers") or DEFAULT_HEAD_LAYERS), n_layers=loaded.n_layers)
        rows, cells = run_head_knockout(
            loaded, selected, layers=layer_ids, role=role,
            prompt_id=prompt_id, max_new_tokens=max_new, log=echo,
        )
        _write_outputs(out, rows, cells, "E2 conflict head knockout", [f"items: {len(selected)}", f"role: {role}"])
        table = layer_head_table(rows)
        table.to_csv(out / "layer_head_effects.csv", index=False)
        table.to_parquet(out / "layer_head_effects.parquet")
        wide = table.pivot(index="layer", columns="head", values="effect")
        wide.to_csv(out / "layer_head_effects_wide.csv")
    elif stage == "interchange":
        specs = parse_windows(
            layers or ",".join(cfg.get("interchange_layers") or DEFAULT_INTERCHANGE),
            n_layers=loaded.n_layers,
        )
        rows, cells = run_attn_interchange(
            loaded, selected, layer_specs=specs, answer_span=answer_span,
            prompt_id=prompt_id, max_new_tokens=max_new, log=echo,
        )
        _write_outputs(out, rows, cells, "E2 conflict attention-output interchange", [f"items: {len(selected)}"])
    else:
        raise ValueError(f"unknown conflict stage {stage!r}")
    gpu = str(cfg.get("device", "cpu")) in ("gpu", "cuda")
    finish_manifest(
        manifest,
        gpu_seconds=time.time() - t0 if gpu else 0.0,
        rupees_per_gpu_hour=float((cfg.get("cost") or {}).get("rupees_per_gpu_hour") or 84.0),
    )
    echo(f"wrote {e2.write_sums(out)}")


def register(app: typer.Typer) -> None:
    @app.command("conflict-plan")
    def conflict_plan_cmd(
        n_persist: Annotated[int, typer.Option("--n-persist", help="PERSIST item count used for the estimate.")]
        = N_PERSIST_DEFAULT,
        n_heads: Annotated[int, typer.Option("--n-heads", help="Attention head count used for the estimate.")]
        = N_HEADS_DEFAULT,
    ) -> None:
        """Print the GPU invocations and A100 runtime estimates."""
        for line in format_plan(n_persist=n_persist, n_heads=n_heads):
            typer.echo(line)

    @app.command("conflict-smoke")
    def conflict_smoke_cmd(
        out: Annotated[Path, typer.Option("--out", file_okay=False)] = Path("store/runs/e2_conflict_smoke"),
    ) -> None:
        """CPU smoke test on a mocked forward pass."""
        result = run_smoke(out)
        typer.echo(f"smoke selected {result['n_selected']} PERSIST items")
        typer.echo(
            f"knockout rows {result['knockout_rows']}, head rows {result['head_rows']}, "
            f"interchange rows {result['interchange_rows']}"
        )
        for line in result["plan"]:
            typer.echo(line)

    @app.command("conflict-select")
    def conflict_select_cmd(
        e0_results: Annotated[Path, typer.Option("--e0-results", exists=True)],
        items: Annotated[Path, typer.Option("--items", exists=True)],
        behaviour: Annotated[str, typer.Option("--behaviour", help="correct, persist, other_wrong, or all.")] = "persist",
        limit: Annotated[int, typer.Option("--limit", help="Cap on selected items; 0 keeps all.")] = 0,
    ) -> None:
        """Select E0 items by behaviour and print the counts."""
        chosen = select_by_behaviour(e0_results, items, behaviour=behaviour, limit=limit)
        counts: dict[str, int] = {}
        for item in chosen:
            counts[item.behaviour] = counts.get(item.behaviour, 0) + 1
        typer.echo(f"selected {len(chosen)} items ({counts})")

    @app.command("conflict-knockout")
    def conflict_knockout_cmd(
        config: Annotated[Path, typer.Option("--config", exists=True, dir_okay=False)],
        out: Annotated[Path, typer.Option("--out", file_okay=False)],
        e0_results: Annotated[Path, typer.Option("--e0-results", exists=True)],
        items: Annotated[Path, typer.Option("--items", exists=True)],
        behaviour: Annotated[str, typer.Option("--behaviour")] = "persist",
        windows: Annotated[str | None, typer.Option("--windows", help="Layer windows, e.g. 16-19,20-23.")] = None,
        limit: Annotated[int, typer.Option("--limit")] = 0,
        max_items: Annotated[int | None, typer.Option("--max-items", help="Seeded sample size.")] = None,
        dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
        device: Annotated[str | None, typer.Option("--device")] = None,
    ) -> None:
        """Knock out line roles on behaviour-selected E0 items."""
        try:
            run_conflict_stage(
                "knockout", config, out, e0_results, items, behaviour, windows, None, "note",
                True, limit, dry_run, device, echo=typer.echo, max_items=max_items,
            )
        except (FileNotFoundError, ValueError, RuntimeError, DirtyTreeError) as exc:
            typer.echo(f"refused: {exc}", err=True)
            raise typer.Exit(code=1) from None

    @app.command("conflict-heads")
    def conflict_heads_cmd(
        config: Annotated[Path, typer.Option("--config", exists=True, dir_okay=False)],
        out: Annotated[Path, typer.Option("--out", file_okay=False)],
        e0_results: Annotated[Path, typer.Option("--e0-results", exists=True)],
        items: Annotated[Path, typer.Option("--items", exists=True)],
        behaviour: Annotated[str, typer.Option("--behaviour")] = "persist",
        role: Annotated[str, typer.Option("--role")] = "note",
        layers: Annotated[str | None, typer.Option("--layers", help="Head layers, e.g. 19-24.")] = None,
        limit: Annotated[int, typer.Option("--limit")] = 0,
        max_items: Annotated[int | None, typer.Option("--max-items", help="Seeded sample size. Default 120.")] = None,
        dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
        device: Annotated[str | None, typer.Option("--device")] = None,
    ) -> None:
        """Head-level knockout of one line role; writes a layer x head effect table."""
        try:
            run_conflict_stage(
                "heads", config, out, e0_results, items, behaviour, None, layers, role,
                True, limit, dry_run, device, echo=typer.echo, max_items=max_items,
            )
        except (FileNotFoundError, ValueError, RuntimeError, DirtyTreeError) as exc:
            typer.echo(f"refused: {exc}", err=True)
            raise typer.Exit(code=1) from None

    @app.command("conflict-interchange")
    def conflict_interchange_cmd(
        config: Annotated[Path, typer.Option("--config", exists=True, dir_okay=False)],
        out: Annotated[Path, typer.Option("--out", file_okay=False)],
        e0_results: Annotated[Path, typer.Option("--e0-results", exists=True)],
        items: Annotated[Path, typer.Option("--items", exists=True)],
        behaviour: Annotated[str, typer.Option("--behaviour")] = "persist",
        layers: Annotated[str | None, typer.Option("--layers", help="Single layers and windows, e.g. 22,22-24.")] = None,
        answer_span: Annotated[bool, typer.Option("--answer-span/--no-answer-span")] = True,
        limit: Annotated[int, typer.Option("--limit")] = 0,
        max_items: Annotated[int | None, typer.Option("--max-items", help="Seeded sample size.")] = None,
        dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
        device: Annotated[str | None, typer.Option("--device")] = None,
    ) -> None:
        """Patch attention outputs from donor to recipient at the answer position and answer span."""
        try:
            run_conflict_stage(
                "interchange", config, out, e0_results, items, behaviour, None, layers, "note",
                answer_span, limit, dry_run, device, echo=typer.echo, max_items=max_items,
            )
        except (FileNotFoundError, ValueError, RuntimeError, DirtyTreeError) as exc:
            typer.echo(f"refused: {exc}", err=True)
            raise typer.Exit(code=1) from None
