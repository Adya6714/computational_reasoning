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

BEHAVIOURS = ("correct", "persist", "other_wrong", "all", "twin_correct")
LINE_ROLES = ("note", "filler", "update", "read", "init", "wrong_key")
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
# K2 head sets (layer, head), Wave-4 §8.
K2_PRIMARY = ((23, 5), (23, 4), (23, 30), (21, 11), (24, 29), (24, 1))
K2_SECONDARY = ((24, 31), (21, 27), (21, 18), (24, 5))
K2_OPPOSITE = ((23, 28), (21, 31), (24, 28), (22, 11))
K2_ALL_NAMED = tuple(dict.fromkeys([*K2_PRIMARY, *K2_SECONDARY, *K2_OPPOSITE]))
# Layer multiset for primary: 2×L23, 2×L24, 1×L21, 1×L21-or-L22 → use 2,2,1,1 on 23/24/21/22.
K2_RANDOM_LAYER_PATTERN = (23, 23, 24, 24, 21, 22)
K2_N_RANDOM_SETS = 5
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
    claim_lines: tuple[str, ...] = ()
    note: str = ""
    pair_role: str = ""
    pair_id: str = ""
    v3: dict[str, Any] = field(default_factory=dict)
    twin_correct: bool | None = None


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
        "twin_correct": "twin_correct",
        "twin_correct_non_persist": "twin_correct",
    }
    if key not in aliases:
        raise ValueError(f"behaviour must be one of {BEHAVIOURS}, got {behaviour!r}")
    return aliases[key]


def is_stale_wrong_item(note: str, pair_role: str, stale: int | None, answer: int) -> bool:
    """W4-7: PERSIST selection keeps stale_wrong only (exclude stale==answer / stale_correct)."""
    if pair_role == "stale_wrong" or note == "stale_wrong":
        return True
    if pair_role == "stale_correct" or note == "stale_correct":
        return False
    if stale is not None and int(stale) == int(answer):
        return False
    # Missing note labels: keep when stale differs from the oracle answer.
    return stale is not None and int(stale) != int(answer)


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


def _pack_conflict_item(
    row: Mapping[str, Any],
    packed: Mapping[str, Any],
    *,
    label: str,
    twin_correct: bool | None = None,
) -> ConflictItem:
    item = packed.get("item") or packed
    prog = item["program"]
    raw_rivals = row.get("rivals") or packed.get("rivals") or {}
    rivals: dict[str, int] = {}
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
    if stale is None and row.get("stale_value") is not None:
        stale = int(row["stale_value"])
    cell = dict(item.get("cell") or {})
    v3 = dict(packed.get("v3") or row.get("v3") or {})
    claim = v3.get("claim_lines") or packed.get("claim_lines") or ()
    note = str(row.get("note") or v3.get("note") or cell.get("note") or "")
    pair_role = str(row.get("pair_role") or packed.get("pair_role") or v3.get("pair_role") or "")
    pair_id = str(row.get("pair_id") or packed.get("pair_id") or v3.get("pair_id") or "")
    return ConflictItem(
        item_id=str(row["item_id"]),
        family_id=str(row.get("family_id") or item.get("family_id") or ""),
        behaviour=label,
        outcome=str(row.get("outcome") or ""),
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
        claim_lines=tuple(str(x) for x in claim),
        note=note,
        pair_role=pair_role,
        pair_id=pair_id,
        v3=v3,
        twin_correct=twin_correct,
    )


def select_by_behaviour(
    results_path: Path,
    items_path: Path,
    behaviour: str = "persist",
    limit: int = 0,
) -> list[ConflictItem]:
    behaviour = normalize_behaviour(behaviour)
    items = load_items(items_path)
    results = read_jsonl(_resolve_results(results_path))
    if behaviour == "twin_correct":
        return select_twin_correct_non_persist(results, items, limit=limit)
    chosen: list[ConflictItem] = []
    for row in results:
        outcome = str(row.get("outcome") or "")
        label = behaviour_of(outcome)
        if behaviour != "all" and label != behaviour:
            continue
        item_id = str(row["item_id"])
        packed = items.get(item_id)
        if packed is None:
            continue
        conflict = _pack_conflict_item(row, packed, label=label)
        # W4-7: PERSIST from stale_wrong only.
        if behaviour == "persist" and not is_stale_wrong_item(
            conflict.note, conflict.pair_role, conflict.stale, conflict.answer
        ):
            continue
        chosen.append(conflict)
        if limit and len(chosen) >= limit:
            break
    return chosen


def select_twin_correct_non_persist(
    results: Sequence[Mapping[str, Any]] | Path,
    items: Mapping[str, dict[str, Any]] | Path,
    limit: int = 0,
) -> list[ConflictItem]:
    """K3: non-PERSIST noted items whose no-note twin answered correctly; margins are the readout."""
    rows = read_jsonl(_resolve_results(results)) if isinstance(results, Path) else list(results)
    catalog = load_items(items) if isinstance(items, Path) else items
    by_pair: dict[str, dict[str, Mapping[str, Any]]] = {}
    for row in rows:
        pair_id = str(row.get("pair_id") or "")
        role = str(row.get("pair_role") or "")
        if not pair_id or not role:
            continue
        slot = "twin" if role == "none" else "noted"
        by_pair.setdefault(pair_id, {})[slot] = row
    chosen: list[ConflictItem] = []
    for pair in by_pair.values():
        if "noted" not in pair or "twin" not in pair:
            continue
        noted, twin = pair["noted"], pair["twin"]
        if behaviour_of(str(noted.get("outcome") or "")) == "persist":
            continue
        twin_gen = twin.get("gen_value")
        twin_answer = twin.get("answer")
        if twin_gen is None or twin_answer is None or int(twin_gen) != int(twin_answer):
            continue
        packed = catalog.get(str(noted["item_id"]))
        if packed is None:
            continue
        chosen.append(
            _pack_conflict_item(
                noted, packed, label=behaviour_of(str(noted.get("outcome") or "")), twin_correct=True,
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


def role_tokens(tok, item: ConflictItem, role: str, prompt_id: str, chat_template: str | None = None) -> list[int]:
    prog = item.program
    if role == "note":
        # W4-1: prefer v3.claim_lines so docstring claims are fully covered and filler is excluded.
        if item.claim_lines:
            tokens = flow.claim_line_tokens(tok, prog, item.claim_lines, prompt_id, chat_template)
            if tokens:
                return tokens
        tokens = flow.note_tokens(tok, prog, prompt_id, chat_template)
        if tokens:
            return tokens
        line = prog.lines.get("note_1")
        return flow.line_tokens(tok, prog, int(line), prompt_id, chat_template) if line else []
    if role == "filler":
        return flow.filler_note_none_tokens(tok, prog, prompt_id, chat_template)
    if role == "update":
        line = prog.lines.get("update")
        return flow.line_tokens(tok, prog, int(line), prompt_id, chat_template) if line else []
    if role == "read":
        line = prog.lines.get("read")
        return flow.line_tokens(tok, prog, int(line), prompt_id, chat_template) if line else []
    if role == "init":
        line = prog.lines.get("init")
        return flow.line_tokens(tok, prog, int(line), prompt_id, chat_template) if line else []
    if role == "wrong_key":
        line = wrong_key_line(item)
        return flow.line_tokens(tok, prog, int(line), prompt_id, chat_template) if line else []
    raise ValueError(f"unknown line role {role!r}")


def host_key(item: ConflictItem) -> tuple[Any, ...]:
    """Shared-host identity for cross-key swaps: same inventory, different queried key."""
    cell = item.cell or {}
    return (
        str(cell.get("family") or item.family_id),
        str(cell.get("template_id") or ""),
        tuple(item.keys) if item.keys else tuple(cell.get("keys") or ()),
        cell.get("start"),
        str(cell.get("operator") or ""),
        int(cell.get("dose") or 0),
        str(cell.get("note") or item.note or ""),
    )


def other_key_value(item: ConflictItem) -> int | None:
    """Oracle value bound to the non-queried key when recoverable from rivals/cell."""
    key = other_key(item)
    if key is None:
        return None
    rivals = item.rivals or {}
    if "wrong_key" in rivals:
        return int(rivals["wrong_key"])
    return None


def layer_matched_random_heads(
    pattern: Sequence[int] = K2_RANDOM_LAYER_PATTERN,
    *,
    n_sets: int = K2_N_RANDOM_SETS,
    n_heads: int = N_HEADS_DEFAULT,
    seed: int = 0,
    forbidden: Sequence[tuple[int, int]] = K2_ALL_NAMED,
) -> list[tuple[tuple[int, int], ...]]:
    """K2 controls: random 6-head sets matched to the primary layer multiset."""
    blocked = {(int(layer), int(head)) for layer, head in forbidden}
    rng = random.Random(int(seed))
    sets: list[tuple[tuple[int, int], ...]] = []
    for set_i in range(int(n_sets)):
        chosen: list[tuple[int, int]] = []
        used: set[tuple[int, int]] = set()
        for layer in pattern:
            pool = [
                (int(layer), head)
                for head in range(int(n_heads))
                if (int(layer), head) not in blocked and (int(layer), head) not in used
            ]
            if not pool:
                pool = [(int(layer), head) for head in range(int(n_heads)) if (int(layer), head) not in used]
            pick = rng.choice(pool) if pool else (int(layer), set_i % int(n_heads))
            chosen.append(pick)
            used.add(pick)
        sets.append(tuple(chosen))
    return sets


def parse_head_set(spec: str) -> list[tuple[int, int]]:
    """Parse ``L23H5,L23H4`` or ``23.5,23.4`` into (layer, head) pairs."""
    out: list[tuple[int, int]] = []
    for part in str(spec).split(","):
        token = part.strip()
        if not token:
            continue
        upper = token.upper().replace(" ", "")
        if upper.startswith("L") and "H" in upper:
            layer_s, head_s = upper[1:].split("H", 1)
            out.append((int(layer_s), int(head_s)))
        elif "." in token:
            layer_s, head_s = token.split(".", 1)
            out.append((int(layer_s), int(head_s)))
        else:
            raise ValueError(f"head spec {token!r} must look like L23H5 or 23.5")
    return out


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
    with heads_knockout(loaded, [(int(layer), int(head))], query_positions, key_positions):
        yield


@contextmanager
def heads_knockout(
    loaded,
    heads: Sequence[tuple[int, int]],
    query_positions: Sequence[int],
    key_positions: Sequence[int],
):
    """Block attention for each (layer, head) pair to ``key_positions`` (K2 joint sets)."""
    handles = []
    n_heads = int(getattr(loaded, "n_heads", 1) or 1)
    by_layer: dict[int, list[int]] = {}
    for layer, head in heads:
        by_layer.setdefault(int(layer), []).append(int(head))

    def make_hook(layer_heads: Sequence[int]):
        def hook(module, args, kwargs):
            hidden = kwargs.get("hidden_states")
            if hidden is None and args:
                hidden = args[0]
            mask = _mask_from_call(kwargs, args, hidden)
            if mask is None or getattr(mask, "dim", lambda: 0)() != 4:
                return None
            edited = mask
            queries = query_positions_for(edited, query_positions)
            for head in layer_heads:
                edited = apply_head_knockout_mask(edited, queries, key_positions, head, n_heads)
            kwargs = dict(kwargs)
            kwargs["attention_mask"] = edited
            return args, kwargs

        return hook

    try:
        for layer, layer_heads in by_layer.items():
            handles.append(loaded.attn(layer).register_forward_pre_hook(make_hook(layer_heads), with_kwargs=True))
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


MODEL_ALIASES = {
    "qwen": ("qwen3-4b", None),
    "olmo-sft": ("olmo3-7b-think-sft", "dpo"),
    "olmo-dpo": ("olmo3-7b-think-dpo", "dpo"),
    "olmo-rlvr": ("olmo3-7b-think", "native"),
}
MODEL_RESULTS = {
    "qwen": "store/runs/e0_v3_qwen",
    "olmo-sft": "store/runs/e0_v3_olmo_sft",
    "olmo-dpo": "store/runs/e0_v3_olmo_dpo",
    "olmo-rlvr": "store/runs/e0_v3_olmo_rlvr",
}
NECESSITY_POSITIONS = ("note", "update", "read", "pre_answer")
NOTE_SWEEP_ROLES = ("note", "init", "update")
RUPEES_PER_HOUR = 84.0
GST = 0.18


def apply_model_alias(cfg: dict[str, Any], model: str | None) -> dict[str, Any]:
    """Select Qwen or an Olmo stage and the prompt template that stage uses for E0 v3."""
    if not model:
        return cfg
    key = model.strip().lower()
    if key not in MODEL_ALIASES:
        raise ValueError(f"--model must be one of {tuple(MODEL_ALIASES)}, got {model!r}")
    name, template = MODEL_ALIASES[key]
    cfg["model"] = name
    cfg["prompt_template"] = template
    cfg["model_alias"] = key
    cfg["e0_results_default"] = MODEL_RESULTS[key]
    return cfg


def chat_template_of(cfg: Mapping[str, Any]) -> str | None:
    from rc.run.prompts import chat_template_for

    return chat_template_for(cfg.get("prompt_template"))


def prompt_ids(
    loaded, item: ConflictItem, prompt_id: str, chat_template: str | None = None,
) -> tuple[list[int], dict[str, int]]:
    return e2.program_positions(loaded.tok, item.program, prompt_id=prompt_id, chat_template=chat_template)


def unit_rows_path(out: Path, unit_id: str) -> Path:
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(unit_id))
    return Path(out) / "units" / f"{safe}.json"


def unit_is_written(out: Path, unit_id: str) -> bool:
    path = unit_rows_path(out, unit_id)
    if not path.is_file():
        return False
    try:
        json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return True


def write_unit_rows(out: Path, unit_id: str, rows: Sequence[Mapping[str, Any]]) -> Path:
    path = unit_rows_path(out, unit_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(list(rows), sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def read_unit_rows(out: Path, unit_ids: Sequence[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for unit_id in unit_ids:
        path = unit_rows_path(out, unit_id)
        if path.is_file():
            rows.extend(json.loads(path.read_text(encoding="utf-8")))
    return rows


def cost_line(hours: float) -> str:
    rupees = hours * RUPEES_PER_HOUR
    return f"{hours:.3f} h, Rs {rupees:.0f} before GST, Rs {rupees * (1 + GST):.0f} with 18% GST at Rs 84/h"


def first_token_transfer(gen_value: int | None, donor_answer: int | None) -> float:
    if gen_value is None or donor_answer is None:
        return 0.0
    left = str(abs(int(gen_value)))
    right = str(abs(int(donor_answer)))
    return float(bool(left) and bool(right) and left[0] == right[0])


def with_primary_readout(metrics: dict[str, Any], donor_answer: int | None) -> dict[str, Any]:
    metrics["first_token_transfer"] = first_token_transfer(
        None if metrics.get("gen_value") is None else int(metrics["gen_value"]),
        donor_answer,
    )
    metrics["primary_readout"] = "first_token_transfer,log_odds_donor_vs_recipient"
    return metrics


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
    chat_template: str | None = None,
    out: Path | None = None,
    resume: bool = False,
    random_controls: bool = True,
    random_seed: int = 0,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for i, item in enumerate(items):
        if out is not None and resume and unit_is_written(out, item.item_id):
            log(f"conflict knockout {i + 1}/{len(items)} (resume skip {item.item_id})")
            continue
        ids, pos = prompt_ids(loaded, item, prompt_id, chat_template)
        query = int(pos["pos_pre_answer"])
        donor_answer = knockout_donor(item)
        clean = score_item(loaded, ids, item, max_new_tokens, extra={"donor": donor_answer})
        base = score_metrics(clean, answer=item.answer, stale=item.stale, donor_answer=donor_answer, clean=clean)
        item_rows = [{
            "item_id": item.item_id,
            "family_id": item.family_id,
            "behaviour": item.behaviour,
            "role": "clean",
            "window": "",
            "twin_correct": item.twin_correct,
            **base,
        }]
        forbidden: list[int] = []
        for role in roles:
            keys = role_tokens(loaded.tok, item, role, prompt_id, chat_template)
            if not keys:
                continue
            forbidden.extend(keys)
            for window in windows:
                with role_knockout(loaded, window, [query], keys):
                    got = score_item(loaded, ids, item, max_new_tokens, extra={"donor": donor_answer})
                metrics = score_metrics(got, answer=item.answer, stale=item.stale, donor_answer=donor_answer, clean=clean)
                item_rows.append({
                    "item_id": item.item_id,
                    "family_id": item.family_id,
                    "behaviour": item.behaviour,
                    "role": role,
                    "window": f"{window[0]}-{window[-1]}",
                    "n_keys": len(keys),
                    "twin_correct": item.twin_correct,
                    **metrics,
                })
            # W4-5 / K1: position-matched random span of the same size as this role.
            if random_controls:
                span = flow.random_span(
                    len(ids), len(keys), forbidden, seed=int(random_seed) + i * 17 + sum(ord(c) for c in role),
                )
                if span:
                    for window in windows:
                        with role_knockout(loaded, window, [query], span):
                            got = score_item(loaded, ids, item, max_new_tokens, extra={"donor": donor_answer})
                        metrics = score_metrics(
                            got, answer=item.answer, stale=item.stale, donor_answer=donor_answer, clean=clean
                        )
                        item_rows.append({
                            "item_id": item.item_id,
                            "family_id": item.family_id,
                            "behaviour": item.behaviour,
                            "role": f"random_span:{role}",
                            "window": f"{window[0]}-{window[-1]}",
                            "n_keys": len(span),
                            "twin_correct": item.twin_correct,
                            **metrics,
                        })
        if out is not None:
            write_unit_rows(out, item.item_id, item_rows)
        rows.extend(item_rows)
        log(f"conflict knockout {i + 1}/{len(items)}")
    if out is not None:
        rows = read_unit_rows(out, [item.item_id for item in items])
    frame = pd.DataFrame(rows)
    cells = summarize_family(frame[frame["role"] != "clean"] if len(frame) else frame, ["behaviour", "role", "window"])
    return rows, cells


def layer_head_table(rows: Sequence[Mapping[str, Any]] | pd.DataFrame) -> pd.DataFrame:
    """W4-3: rank by stale removal and margin toward correct; keep legacy effect columns."""
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "layer", "head", "effect", "effect_margin", "effect_p_correct",
                "d_stale", "d_margin", "restore", "n_items",
            ]
        )
    work = frame.copy()
    if "d_stale" not in work.columns and "acc_stale" in work.columns:
        # Per-item clean stale is 1 on PERSIST; removal is 1 - acc_stale after knockout.
        work["d_stale"] = work["acc_stale"].astype(float) - 1.0
    if "d_margin" not in work.columns and "effect_margin" in work.columns:
        work["d_margin"] = -work["effect_margin"].astype(float)
    if "restore" not in work.columns and "acc_correct" in work.columns:
        work["restore"] = work["acc_correct"].astype(float)
    named: dict[str, tuple[str, str]] = {"n_items": ("item_id", "count")}
    for col in ("effect", "effect_margin", "effect_p_correct", "d_stale", "d_margin", "restore"):
        if col in work.columns:
            named[col] = (col, "mean")
    grouped = work.groupby(["layer", "head"], as_index=False).agg(**named)
    if "d_margin" in grouped.columns:
        by = ["d_margin"] + (["d_stale"] if "d_stale" in grouped.columns else [])
        ascending = [False] + ([True] if "d_stale" in grouped.columns else [])
        return grouped.sort_values(by, ascending=ascending).reset_index(drop=True)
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
    chat_template: str | None = None,
    out: Path | None = None,
    resume: bool = False,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    n_heads = int(getattr(loaded, "n_heads", 1) or 1)
    for i, item in enumerate(items):
        if out is not None and resume and unit_is_written(out, item.item_id):
            log(f"head knockout {i + 1}/{len(items)} (resume skip {item.item_id})")
            continue
        ids, pos = prompt_ids(loaded, item, prompt_id, chat_template)
        query = int(pos["pos_pre_answer"])
        keys = role_tokens(loaded.tok, item, role, prompt_id, chat_template)
        donor_answer = knockout_donor(item)
        clean = score_item(loaded, ids, item, max_new_tokens, extra={"donor": donor_answer})
        clean_m = score_metrics(clean, answer=item.answer, stale=item.stale, donor_answer=donor_answer, clean=clean)
        item_rows: list[dict[str, Any]] = []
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
                d_stale = float(metrics["acc_stale"]) - float(clean_m["acc_stale"])
                d_margin = float(metrics["margin"]) - float(clean_m["margin"])
                item_rows.append({
                    "item_id": item.item_id,
                    "family_id": item.family_id,
                    "behaviour": item.behaviour,
                    "role": role,
                    "layer": int(layer),
                    "head": int(head),
                    "effect": effect,
                    "effect_margin": effect_margin,
                    "effect_p_correct": effect_p,
                    "d_stale": d_stale,
                    "d_margin": d_margin,
                    "restore": float(metrics["acc_correct"]),
                    **metrics,
                })
        if out is not None:
            write_unit_rows(out, item.item_id, item_rows)
        rows.extend(item_rows)
        log(f"head knockout {i + 1}/{len(items)}")
    if out is not None:
        rows = read_unit_rows(out, [item.item_id for item in items])
    frame = pd.DataFrame(rows)
    cells = summarize_family(
        frame, ["layer", "head", "role"], metrics=("effect", "d_stale", "d_margin", "restore", *METRICS)
    )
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
    chat_template: str | None = None,
    out: Path | None = None,
    resume: bool = False,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Attention-output interchange scored against the donor's own generation (W4-2)."""
    rows: list[dict[str, Any]] = []
    pairs = pair_donors(items)
    for i, (item, donor) in enumerate(pairs):
        if out is not None and resume and unit_is_written(out, item.item_id):
            log(f"attn interchange {i + 1}/{len(pairs)} (resume skip {item.item_id})")
            continue
        ids, pos = prompt_ids(loaded, item, prompt_id, chat_template)
        donor_ids, donor_pos = prompt_ids(loaded, donor, prompt_id, chat_template)
        # W4-2: capture/score against the donor's clean generation, not its oracle answer.
        donor_clean = score_item(loaded, donor_ids, donor, max_new_tokens, extra={"donor": int(donor.answer)})
        donor_gen = donor_clean.get("gen_value")
        if donor_gen is None:
            donor_gen = knockout_donor(donor)
        donor_target = int(donor_gen)
        clean = score_item(loaded, ids, item, max_new_tokens, extra={"donor": donor_target})
        rec_answer_pos = int(pos["pos_pre_answer"])
        don_answer_pos = int(donor_pos["pos_pre_answer"])
        donor_ans_ids = _donor_answer_ids(loaded.tok, donor_target)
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
        item_rows = []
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
                    got = score_item(loaded, ids, item, max_new_tokens, extra={"donor": donor_target})
                metrics = score_metrics(
                    got, answer=item.answer, stale=item.stale, donor_answer=donor_target, clean=clean
                )
                item_rows.append({
                    "item_id": item.item_id,
                    "donor_id": donor.item_id,
                    "family_id": item.family_id,
                    "behaviour": item.behaviour,
                    "mode": mode,
                    "layers": f"{window[0]}-{window[-1]}" if len(window) > 1 else str(window[0]),
                    "n_positions": len(rec_positions),
                    "donor_answer": donor.answer,
                    "donor_gen": donor_target,
                    **metrics,
                })
        if out is not None:
            write_unit_rows(out, item.item_id, item_rows)
        rows.extend(item_rows)
        log(f"attn interchange {i + 1}/{len(pairs)}")
    if out is not None:
        rows = read_unit_rows(out, [item.item_id for item, _donor in pairs])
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
        "# NOTE: none",
        '# NOTE (cached earlier): inv["A"] is 3',
        'box["B"] = 9',
        'v = inv["A"]',
        "x = v * 3",
        "print(x)",
    ]) + "\n"
    lines = {"init": 1, "note_1": 4, "update": 5, "read": 6, "operator": 7, "print": 8}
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
    claim = ('# NOTE (cached earlier): inv["A"] is 3',)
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
                claim_lines=claim,
                note="stale_wrong" if behaviour == "persist" else "none",
                pair_role="stale_wrong" if behaviour == "persist" else "none",
                v3={"claim_lines": list(claim), "provenance": "comment", "note": "stale_wrong" if behaviour == "persist" else "none"},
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
    alias = str(cfg.get("model_alias") or "qwen")
    if alias == "qwen" or cfg["model"] == "qwen3-4b":
        if str(model_cfg.revision) != PINNED_REVISION:
            raise ValueError(f"model revision {model_cfg.revision} is not the pinned Qwen3-4B revision")
    else:
        rev = str(model_cfg.revision or "")
        if len(rev) != 40:
            raise ValueError(f"model revision {rev!r} is not a pinned 40-character revision")
        expected = MODEL_ALIASES.get(alias)
        if expected and cfg["model"] != expected[0]:
            raise ValueError(f"model {cfg['model']!r} does not match --model {alias}")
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
    model: str | None = None,
    resume: bool = False,
) -> None:
    cfg = _load_cfg(config)
    if device:
        cfg["device"] = device
    apply_model_alias(cfg, model)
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
        f"{cost_line(hours)}"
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
    from rc.common.manifest import MANIFEST_NAME

    resolved_e0 = str(_resolve_results(e0_results).resolve())
    stage_cfg = {
        **cfg,
        "stage": stage,
        "behaviour": behaviour,
        "n_items": len(selected),
        "e0_results": resolved_e0,  # W4-6: record the resolved path
        "items": str(Path(items).resolve()),
    }
    manifest_path = Path(out) / MANIFEST_NAME
    if resume and manifest_path.is_file():
        manifest = manifest_path
    else:
        manifest = write_manifest(out, stage_cfg)
    loaded = e2.load_model(cfg)
    prompt_id = e2.cfg_prompt_id(cfg)
    template = chat_template_of(cfg)
    max_new = int(cfg.get("max_new_tokens", 8))
    if stage == "knockout":
        win = parse_windows(windows or cfg.get("windows"), n_layers=loaded.n_layers)
        rows, cells = run_role_knockout(
            loaded, selected, windows=win, roles=tuple(cfg.get("roles") or LINE_ROLES),
            prompt_id=prompt_id, max_new_tokens=max_new, log=echo,
            chat_template=template, out=Path(out), resume=resume,
            random_controls=bool(cfg.get("random_controls", True)),
            random_seed=int(cfg.get("seed") or 0),
        )
        _write_outputs(out, rows, cells, "E2 conflict role knockout", [f"items: {len(selected)}", f"behaviour: {behaviour}"])
    elif stage == "heads":
        if role not in LINE_ROLES:
            raise ValueError(f"role must be one of {LINE_ROLES}, got {role!r}")
        layer_ids = parse_layers(layers or str(cfg.get("head_layers") or DEFAULT_HEAD_LAYERS), n_layers=loaded.n_layers)
        rows, cells = run_head_knockout(
            loaded, selected, layers=layer_ids, role=role,
            prompt_id=prompt_id, max_new_tokens=max_new, log=echo,
            chat_template=template, out=Path(out), resume=resume,
        )
        _write_outputs(out, rows, cells, "E2 conflict head knockout", [f"items: {len(selected)}", f"role: {role}"])
        table = layer_head_table(rows)
        table.to_csv(out / "layer_head_effects.csv", index=False)
        table.to_parquet(out / "layer_head_effects.parquet")
        sort_val = "d_margin" if "d_margin" in table.columns else "effect"
        if sort_val in table.columns:
            wide = table.pivot(index="layer", columns="head", values=sort_val)
            wide.to_csv(out / "layer_head_effects_wide.csv")
    elif stage == "interchange":
        specs = parse_windows(
            layers or ",".join(cfg.get("interchange_layers") or DEFAULT_INTERCHANGE),
            n_layers=loaded.n_layers,
        )
        rows, cells = run_attn_interchange(
            loaded, selected, layer_specs=specs, answer_span=answer_span,
            prompt_id=prompt_id, max_new_tokens=max_new, log=echo,
            chat_template=template, out=Path(out), resume=resume,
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


def _positions_for_necessity(loaded, item: ConflictItem, prompt_id: str, template: str | None) -> dict[str, list[int]]:
    _ids, pos = prompt_ids(loaded, item, prompt_id, template)
    return {
        "note": role_tokens(loaded.tok, item, "note", prompt_id, template),
        "update": role_tokens(loaded.tok, item, "update", prompt_id, template),
        "read": role_tokens(loaded.tok, item, "read", prompt_id, template),
        "pre_answer": [int(pos["pos_pre_answer"])],
    }


def run_conflict_necessity(
    loaded,
    items: Sequence[ConflictItem],
    *,
    layers: Sequence[int],
    prompt_id: str = "P1b",
    max_new_tokens: int = 8,
    chat_template: str | None = None,
    out: Path,
    resume: bool = False,
    log: Callable[[str], None] = print,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Mean-ablate residual sites on behaviour-selected recipients, writing one file per item."""
    from rc.run import hooks

    prepared = []
    for item in items:
        ids, _pos = prompt_ids(loaded, item, prompt_id, chat_template)
        positions = _positions_for_necessity(loaded, item, prompt_id, chat_template)
        needed = sorted({p for group in positions.values() for p in group})
        captured = flow.capture_site(loaded, ids, layers, needed, "resid") if needed else {}
        index = {p: k for k, p in enumerate(needed)}
        sliced = {}
        for name, group in positions.items():
            if group and captured:
                sliced[name] = {layer: captured[layer][[index[p] for p in group]] for layer in layers}
        prepared.append((item, ids, positions, sliced))

    for i, (item, ids, positions, sliced) in enumerate(prepared):
        if resume and unit_is_written(out, item.item_id):
            log(f"conflict necessity {i + 1}/{len(items)} (resume skip {item.item_id})")
            continue
        donor_answer = knockout_donor(item)
        clean = score_item(loaded, ids, item, max_new_tokens, extra={"donor": donor_answer})
        rows = [{
            "item_id": item.item_id,
            "family_id": item.family_id,
            "behaviour": item.behaviour,
            "layer": -1,
            "position": "clean",
            "replacement": "clean",
            **with_primary_readout(
                score_metrics(clean, answer=item.answer, stale=item.stale, donor_answer=donor_answer, clean=clean),
                donor_answer,
            ),
        }]
        for layer in layers:
            for name in NECESSITY_POSITIONS:
                group = positions.get(name) or []
                packed = sliced.get(name)
                if not group or packed is None:
                    continue
                others = []
                for j, (_other, _oids, other_pos, other_sliced) in enumerate(prepared):
                    if j == i or name not in other_sliced:
                        continue
                    vec = other_sliced[name].get(layer)
                    if vec is None or int(vec.shape[0]) == 0:
                        continue
                    if int(vec.shape[0]) == len(group):
                        others.append(vec.float())
                if not others:
                    continue
                import torch

                mean = torch.stack(others).mean(dim=0)
                with hooks.patch_resid(loaded, int(layer), group, mean):
                    got = score_item(loaded, ids, item, max_new_tokens, extra={"donor": donor_answer})
                metrics = with_primary_readout(
                    score_metrics(got, answer=item.answer, stale=item.stale, donor_answer=donor_answer, clean=clean),
                    donor_answer,
                )
                rows.append({
                    "item_id": item.item_id,
                    "family_id": item.family_id,
                    "behaviour": item.behaviour,
                    "layer": int(layer),
                    "position": name,
                    "replacement": "mean",
                    "accuracy_drop": float(clean.get("correct", False)) - float(metrics["acc_correct"]),
                    **metrics,
                })
        write_unit_rows(out, item.item_id, rows)
        log(f"conflict necessity {i + 1}/{len(items)}")
    all_rows = read_unit_rows(out, [item.item_id for item in items])
    frame = pd.DataFrame(all_rows)
    kept = frame[frame["replacement"] != "clean"] if len(frame) else frame
    cells = summarize_family(kept, ["behaviour", "layer", "position"], metrics=("accuracy_drop", *METRICS))
    return all_rows, cells


def run_note_position_sweep(
    loaded,
    items: Sequence[ConflictItem],
    *,
    layers: Sequence[int],
    prompt_id: str = "P1b",
    max_new_tokens: int = 8,
    chat_template: str | None = None,
    out: Path,
    resume: bool = False,
    log: Callable[[str], None] = print,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Patch residual activations at the note, init, and update lines across layers."""
    from rc.run import hooks

    pairs = pair_donors(items)
    for i, (item, donor) in enumerate(pairs):
        if resume and unit_is_written(out, item.item_id):
            log(f"note-position sweep {i + 1}/{len(pairs)} (resume skip {item.item_id})")
            continue
        ids, _pos = prompt_ids(loaded, item, prompt_id, chat_template)
        donor_ids, _dpos = prompt_ids(loaded, donor, prompt_id, chat_template)
        clean = score_item(loaded, ids, item, max_new_tokens, extra={"donor": int(donor.answer)})
        rows: list[dict[str, Any]] = []
        for role in NOTE_SWEEP_ROLES:
            rec_pos = role_tokens(loaded.tok, item, role, prompt_id, chat_template)
            don_pos = role_tokens(loaded.tok, donor, role, prompt_id, chat_template)
            if not rec_pos or not don_pos:
                continue
            captured = flow.capture_site(loaded, donor_ids, layers, don_pos, "resid")
            for layer in layers:
                values = align_right(captured[layer], len(rec_pos))
                with hooks.patch_resid(loaded, int(layer), rec_pos, values):
                    got = score_item(loaded, ids, item, max_new_tokens, extra={"donor": int(donor.answer)})
                metrics = with_primary_readout(
                    score_metrics(got, answer=item.answer, stale=item.stale, donor_answer=donor.answer, clean=clean),
                    donor.answer,
                )
                rows.append({
                    "item_id": item.item_id,
                    "donor_id": donor.item_id,
                    "family_id": item.family_id,
                    "behaviour": item.behaviour,
                    "role": role,
                    "layer": int(layer),
                    "note_position": (item.cell or {}).get("note_position") or "",
                    **metrics,
                })
        write_unit_rows(out, item.item_id, rows)
        log(f"note-position sweep {i + 1}/{len(pairs)}")
    all_rows = read_unit_rows(out, [item.item_id for item, _donor in pairs])
    frame = pd.DataFrame(all_rows)
    cells = summarize_family(frame, ["behaviour", "role", "layer"])
    return all_rows, cells


def build_single_digit_triads(source: Path, out: Path, seed: int = 302) -> dict[str, Any]:
    """Build E2 triads from single-digit v3 items and their no-note twins."""
    from rc.gen.schema import Item, Triad

    packed = load_items(source)
    noted = []
    twins = {}
    for item_id, row in packed.items():
        meta = row.get("v3") or {}
        if row.get("pair_role") == "none" or meta.get("pair_role") == "none":
            twins[str(row.get("pair_id") or meta.get("pair_id") or "")] = row
        elif (meta.get("note") or row.get("pair_role") or "none") != "none":
            noted.append(row)
    noted.sort(key=lambda row: str((row.get("item") or row)["item_id"]))
    if len(noted) < 3:
        raise ValueError("single-digit triad build needs at least three noted items")

    def as_item(row: Mapping[str, Any]) -> Item:
        return Item.model_validate(row.get("item") or row)

    def answer_of(row: Mapping[str, Any]) -> int:
        item = row.get("item") or row
        return int(item["program"]["answer"])

    triads = []
    for index, row in enumerate(noted):
        recipient = as_item(row)
        twin_row = twins.get(str(row.get("pair_id") or recipient.item_id))
        donor_rows = []
        if twin_row is not None:
            donor_rows.append(twin_row)
        for step in range(1, len(noted)):
            other = noted[(index + step) % len(noted)]
            if answer_of(other) != answer_of(row):
                donor_rows.append(other)
            if len(donor_rows) >= 3:
                break
        while len(donor_rows) < 3:
            donor_rows.append(noted[(index + len(donor_rows) + 1) % len(noted)])
        donors = {name: as_item(donor_rows[k]) for k, name in enumerate(("D1", "D2", "D3"))}
        rivals = {
            str(recipient.cell.operator): {
                "none": {"R": int(recipient.program.answer or 0)},
                "donor": {name: int(item.program.answer or 0) for name, item in donors.items()},
            }
        }
        triad = Triad(
            triad_id=recipient.item_id,
            split=recipient.split,
            family_id=recipient.family_id,
            operator=str(recipient.cell.operator),
            recipient=recipient,
            donors=donors,
            rivals=rivals,
            valid_operators=[str(recipient.cell.operator)],
            token_aligned=True,
            tokenizer_revision="single-digit-v3",
            positions={},
            generator_commit=recipient.generator_commit,
        )
        triads.append(triad)
    path = e2.write_triads(triads, Path(out) / "triads_e2_single_digit.jsonl.zst")
    report = {"n_triads": len(triads), "seed": seed, "source": str(source), "path": str(path)}
    (Path(out) / "triads_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def run_single_digit_graded(
    loaded,
    triads: Sequence[Any],
    *,
    layers: Sequence[int],
    prompt_id: str = "P1b",
    max_new_tokens: int = 8,
    out: Path,
    resume: bool = False,
    log: Callable[[str], None] = print,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Patch donor residuals into single-digit recipients. Primary readout is graded, not exact match."""
    from rc.run import hooks

    for i, triad in enumerate(triads):
        uid = str(triad.triad_id)
        if resume and unit_is_written(out, uid):
            log(f"single-digit {i + 1}/{len(triads)} (resume skip {uid})")
            continue
        recipient = triad.recipient
        donor = triad.donors["D2"]
        item = ConflictItem(
            item_id=recipient.item_id,
            family_id=recipient.family_id,
            behaviour="all",
            outcome="",
            program=recipient.program,
            answer=int(recipient.program.answer or 0),
            stale=recipient.cell.note_value,
            rivals={"none": int(recipient.program.answer or 0)},
        )
        donor_item = ConflictItem(
            item_id=donor.item_id,
            family_id=donor.family_id,
            behaviour="all",
            outcome="",
            program=donor.program,
            answer=int(donor.program.answer or 0),
            stale=donor.cell.note_value,
            rivals={"none": int(donor.program.answer or 0)},
        )
        ids, pos = prompt_ids(loaded, item, prompt_id)
        donor_ids, donor_pos = prompt_ids(loaded, donor_item, prompt_id)
        rec_pos = [int(pos["pos_pre_answer"])]
        don_pos = [int(donor_pos["pos_pre_answer"])]
        clean = score_item(loaded, ids, item, max_new_tokens, extra={"donor": donor_item.answer})
        captured = flow.capture_site(loaded, donor_ids, layers, don_pos, "resid")
        rows = []
        for layer in layers:
            with hooks.patch_resid(loaded, int(layer), rec_pos, captured[layer]):
                got = score_item(loaded, ids, item, max_new_tokens, extra={"donor": donor_item.answer})
            metrics = with_primary_readout(
                score_metrics(
                    got, answer=item.answer, stale=item.stale, donor_answer=donor_item.answer, clean=clean
                ),
                donor_item.answer,
            )
            rows.append({
                "item_id": item.item_id,
                "triad_id": uid,
                "family_id": item.family_id,
                "layer": int(layer),
                "donor_answer": donor_item.answer,
                "primary_first_token_transfer": metrics["first_token_transfer"],
                "primary_log_odds": metrics["log_odds_donor_vs_recipient"],
                **metrics,
            })
        write_unit_rows(out, uid, rows)
        log(f"single-digit {i + 1}/{len(triads)}")
    all_rows = read_unit_rows(out, [str(triad.triad_id) for triad in triads])
    frame = pd.DataFrame(all_rows)
    cells = summarize_family(
        frame, ["layer"], metrics=("first_token_transfer", "log_odds_donor_vs_recipient", *METRICS)
    )
    return all_rows, cells


def stage_estimates() -> list[str]:
    """GPU time and rupee estimates for Olmo conflict runs, necessity, single-digit, and the note sweep."""
    seconds = score_seconds()
    knockout_conditions = 1 + len(LINE_ROLES) * len(DEFAULT_WINDOWS)
    head_conditions = 1 + HEAD_LAYER_COUNT * N_HEADS_DEFAULT
    lines = ["GPU estimates at Rs 84/h plus 18% GST"]
    for alias in ("olmo-sft", "olmo-dpo", "olmo-rlvr"):
        knock_h = 60 * knockout_conditions * seconds / 3600
        head_h = 120 * head_conditions * seconds / 3600
        lines.append(f"{alias} conflict-knockout, 60 PERSIST items, {knockout_conditions} conditions: {cost_line(knock_h)}")
        lines.append(f"{alias} conflict-heads, 120 items, layers 19-24, {head_conditions} conditions: {cost_line(head_h)}")
    necessity_conditions = 1 + 12 * len(NECESSITY_POSITIONS)
    necessity_h = 60 * necessity_conditions * seconds / 3600
    lines.append(f"conflict-necessity, 60 items, layers 16-27, {necessity_conditions} conditions: {cost_line(necessity_h)}")
    single_conditions = 1 + 36
    single_h = 1920 * single_conditions * seconds / 3600
    lines.append(f"single-digit graded patch, 1920 triads, 36 layers: {cost_line(single_h)}")
    sweep_conditions = 36 * len(NOTE_SWEEP_ROLES)
    sweep_h = 60 * sweep_conditions * seconds / 3600
    lines.append(f"note-position sweep, 60 items, 36 layers, note/init/update: {cost_line(sweep_h)}")
    lines.append(f"score seconds per condition: {seconds:.4f}")
    return lines


def _open_stage_manifest(out: Path, cfg: dict[str, Any], resume: bool) -> Path:
    from rc.common.manifest import MANIFEST_NAME

    path = Path(out) / MANIFEST_NAME
    if resume and path.is_file():
        return path
    return write_manifest(out, cfg)


def k2_condition_sets(seed: int = 0, n_heads: int = N_HEADS_DEFAULT) -> list[tuple[str, tuple[tuple[int, int], ...]]]:
    """Named K2 arms: joint primary, each alone, secondary, opposite, layer-matched random."""
    arms: list[tuple[str, tuple[tuple[int, int], ...]]] = [("primary_joint", K2_PRIMARY)]
    for layer, head in K2_PRIMARY:
        arms.append((f"alone_L{layer}H{head}", ((layer, head),)))
    arms.append(("secondary", K2_SECONDARY))
    arms.append(("opposite", K2_OPPOSITE))
    for i, heads in enumerate(layer_matched_random_heads(n_heads=n_heads, seed=seed)):
        arms.append((f"random_{i}", heads))
    return arms


def run_k2_head_sets(
    loaded,
    items: Sequence[ConflictItem],
    *,
    role: str = "note",
    prompt_id: str = "P1b",
    max_new_tokens: int = 8,
    chat_template: str | None = None,
    out: Path | None = None,
    resume: bool = False,
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """K2: joint/alone/secondary/opposite/random head knockouts on claim tokens."""
    arms = k2_condition_sets(seed=seed, n_heads=int(getattr(loaded, "n_heads", N_HEADS_DEFAULT) or N_HEADS_DEFAULT))
    rows: list[dict[str, Any]] = []
    for i, item in enumerate(items):
        if out is not None and resume and unit_is_written(out, item.item_id):
            log(f"k2 heads {i + 1}/{len(items)} (resume skip {item.item_id})")
            continue
        ids, pos = prompt_ids(loaded, item, prompt_id, chat_template)
        query = int(pos["pos_pre_answer"])
        keys = role_tokens(loaded.tok, item, role, prompt_id, chat_template)
        donor_answer = knockout_donor(item)
        clean = score_item(loaded, ids, item, max_new_tokens, extra={"donor": donor_answer})
        clean_m = score_metrics(clean, answer=item.answer, stale=item.stale, donor_answer=donor_answer, clean=clean)
        item_rows: list[dict[str, Any]] = [{
            "item_id": item.item_id,
            "family_id": item.family_id,
            "behaviour": item.behaviour,
            "arm": "clean",
            "heads": "",
            "n_heads": 0,
            **clean_m,
        }]
        if keys:
            for arm_name, heads in arms:
                with heads_knockout(loaded, heads, [query], keys):
                    got = score_item(loaded, ids, item, max_new_tokens, extra={"donor": donor_answer})
                metrics = score_metrics(got, answer=item.answer, stale=item.stale, donor_answer=donor_answer, clean=clean)
                item_rows.append({
                    "item_id": item.item_id,
                    "family_id": item.family_id,
                    "behaviour": item.behaviour,
                    "arm": arm_name,
                    "heads": ",".join(f"L{layer}H{head}" for layer, head in heads),
                    "n_heads": len(heads),
                    "d_stale": float(metrics["acc_stale"]) - float(clean_m["acc_stale"]),
                    "d_margin": float(metrics["margin"]) - float(clean_m["margin"]),
                    "restore": float(metrics["acc_correct"]),
                    **metrics,
                })
        if out is not None:
            write_unit_rows(out, item.item_id, item_rows)
        rows.extend(item_rows)
        log(f"k2 heads {i + 1}/{len(items)}")
    if out is not None:
        rows = read_unit_rows(out, [item.item_id for item in items])
    frame = pd.DataFrame(rows)
    kept = frame[frame["arm"] != "clean"] if len(frame) else frame
    cells = summarize_family(kept, ["behaviour", "arm"], metrics=("d_stale", "d_margin", "restore", *METRICS))
    return rows, cells


def run_k2_attn_readout(
    loaded,
    items: Sequence[ConflictItem],
    *,
    heads: Sequence[tuple[int, int]] = K2_ALL_NAMED,
    role: str = "note",
    prompt_id: str = "P1b",
    chat_template: str | None = None,
    out: Path | None = None,
    resume: bool = False,
    log: Callable[[str], None] = print,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Attention mass from the answer position onto claim tokens for the named heads (no knockout)."""
    from rc.run import hooks

    layers = sorted({int(layer) for layer, _head in heads})
    wanted = {(int(layer), int(head)) for layer, head in heads}
    rows: list[dict[str, Any]] = []
    for i, item in enumerate(items):
        if out is not None and resume and unit_is_written(out, item.item_id):
            log(f"k2 attn readout {i + 1}/{len(items)} (resume skip {item.item_id})")
            continue
        ids, pos = prompt_ids(loaded, item, prompt_id, chat_template)
        query = int(pos["pos_pre_answer"])
        keys = role_tokens(loaded.tok, item, role, prompt_id, chat_template)
        store: dict = {}
        item_rows: list[dict[str, Any]] = []
        if keys:
            with hooks.capture_attn_rows(loaded, layers, store, [query]):
                flow.score_prompt(loaded, ids, {"correct": int(item.answer)}, max_new_tokens=1)
            for layer in layers:
                weights = store.get(("attn_rows", layer))
                if weights is None:
                    continue
                # [B, H, P, T] with P=1
                tensor = weights[0, :, 0]
                for head in range(int(tensor.shape[0])):
                    if (int(layer), int(head)) not in wanted:
                        continue
                    mass = float(tensor[head, keys].sum().item())
                    item_rows.append({
                        "item_id": item.item_id,
                        "family_id": item.family_id,
                        "behaviour": item.behaviour,
                        "layer": int(layer),
                        "head": int(head),
                        "hid": f"{layer}.{head}",
                        "claim_attn": mass,
                        "n_keys": len(keys),
                        "provenance": (item.v3 or {}).get("provenance") or "",
                        "note": item.note,
                    })
        if out is not None:
            write_unit_rows(out, item.item_id, item_rows)
        rows.extend(item_rows)
        log(f"k2 attn readout {i + 1}/{len(items)}")
    if out is not None:
        rows = read_unit_rows(out, [item.item_id for item in items])
    frame = pd.DataFrame(rows)
    cells = summarize_family(frame, ["layer", "head"], metrics=("claim_attn",))
    return rows, cells


def cross_key_pairs(items: Sequence[ConflictItem]) -> list[tuple[ConflictItem, ConflictItem]]:
    """Pair items that share a host inventory but update different keys (K4).

    Selection rule: group by ``host_key`` (family, template, key names, start,
    operator, dose, note). Keep one item per distinct ``target``. Every ordered
    pair of those items with different targets is a usable directed pair.
    """
    groups: dict[tuple[Any, ...], list[ConflictItem]] = {}
    for item in items:
        if len(item.keys) < 2:
            continue
        groups.setdefault(host_key(item), []).append(item)
    pairs: list[tuple[ConflictItem, ConflictItem]] = []
    for members in groups.values():
        by_target: dict[str, ConflictItem] = {}
        for item in members:
            target = item.target or (item.keys[0] if item.keys else "")
            if target and target not in by_target:
                by_target[target] = item
        targets = list(by_target.values())
        for i, left in enumerate(targets):
            for right in targets[i + 1 :]:
                if (left.target or left.keys[0]) != (right.target or right.keys[0]):
                    pairs.append((left, right))
                    pairs.append((right, left))
    return pairs


def conflict_items_from_pool(items_path: Path, results_path: Path | None = None) -> list[ConflictItem]:
    """Load a dedicated cross-key pool as ConflictItems (synthetic results OK)."""
    catalog = load_items(items_path)
    if results_path is None:
        folder = Path(items_path) if Path(items_path).is_dir() else Path(items_path).parent
        cand = folder / "results.jsonl"
        results_path = cand if cand.is_file() else None
    if results_path is not None and Path(results_path).is_file():
        return select_by_behaviour(Path(results_path), items_path, behaviour="all")
    chosen: list[ConflictItem] = []
    for packed in catalog.values():
        item = packed.get("item") or packed
        row = {
            "item_id": item["item_id"],
            "family_id": item.get("family_id") or "",
            "outcome": "correct",
            "answer": (packed.get("rivals") or {}).get("none"),
            "note": "none",
            "pair_role": "none",
            "rivals": packed.get("rivals") or {},
            "v3": packed.get("v3") or {},
        }
        chosen.append(_pack_conflict_item(row, packed, label="correct"))
    return chosen


def select_k4_items(
    *,
    e0_results: Path | None,
    items: Path | None,
    behaviour: str,
    limit: int,
    max_items: int | None,
    seed: int,
    n_hosts: int,
    pool_dir: Path,
    pool_seed: int,
    build_pool: bool,
    log: Callable[[str], None] = print,
) -> tuple[list[ConflictItem], list[tuple[ConflictItem, ConflictItem]], dict[str, Any]]:
    """Select K4 items. Prefer a dedicated cross-key pool when the E0 set has no pairs."""
    from rc.gen.cross_key import ensure_cross_key_pool

    meta: dict[str, Any] = {"source": "e0"}
    selected: list[ConflictItem] = []
    if e0_results is not None and items is not None and Path(e0_results).exists() and (
        Path(items).exists()
    ):
        selected = sample_items(
            select_by_behaviour(e0_results, items, behaviour=behaviour, limit=limit),
            max_items,
            seed,
        )
        pairs = cross_key_pairs(selected)
        if pairs:
            meta["n_hosts_pool"] = 0
            return selected, pairs, meta
        log(
            "E0 v3 pool has no shared-host cross-key pairs after selection; "
            "building a dedicated solver-verified pool"
        )
    del build_pool  # pool is always ensured; reuse when seed/n_hosts match
    report = ensure_cross_key_pool(
        pool_dir,
        n_hosts=n_hosts,
        seed=pool_seed,
        echo=log,
    )
    selected = conflict_items_from_pool(pool_dir)
    if max_items is not None and int(max_items) > 0 and len(selected) > int(max_items):
        # Sample whole hosts so pairs stay intact: keep the first max_items//2 hosts.
        by_host: dict[tuple[Any, ...], list[ConflictItem]] = {}
        for item in selected:
            by_host.setdefault(host_key(item), []).append(item)
        rng = random.Random(int(seed))
        host_ids = list(by_host.keys())
        rng.shuffle(host_ids)
        n_keep = max(1, int(max_items) // 2)
        keep: list[ConflictItem] = []
        for key in host_ids[:n_keep]:
            keep.extend(by_host[key])
        selected = keep
    pairs = cross_key_pairs(selected)
    meta = {
        "source": "cross_key_pool",
        "pool": str(Path(pool_dir).resolve()),
        "n_hosts_pool": int(report.get("n_hosts") or 0),
        "pool_seed": int(report.get("seed") or pool_seed),
        "expected_directed_pairs": int(report.get("expected_directed_pairs") or 0),
    }
    return selected, pairs, meta


def run_cross_key_read_swap(
    loaded,
    items: Sequence[ConflictItem],
    *,
    layers: Sequence[int],
    prompt_id: str = "P1b",
    max_new_tokens: int = 8,
    chat_template: str | None = None,
    out: Path | None = None,
    resume: bool = False,
    log: Callable[[str], None] = print,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """K4: swap read-span residuals between cross-key host mates; score other-key vs noise."""
    from rc.run import hooks

    pairs = cross_key_pairs(items)
    rows: list[dict[str, Any]] = []
    for i, (item, donor) in enumerate(pairs):
        unit_id = f"{item.item_id}__{donor.item_id}"
        if out is not None and resume and unit_is_written(out, unit_id):
            log(f"k4 cross-key {i + 1}/{len(pairs)} (resume skip {unit_id})")
            continue
        ids, _pos = prompt_ids(loaded, item, prompt_id, chat_template)
        donor_ids, _dpos = prompt_ids(loaded, donor, prompt_id, chat_template)
        rec_read = role_tokens(loaded.tok, item, "read", prompt_id, chat_template)
        don_read = role_tokens(loaded.tok, donor, "read", prompt_id, chat_template)
        other_val = other_key_value(item)
        noise_val = int(item.rivals.get("prior") or (item.answer + 17))
        clean = score_item(
            loaded, ids, item, max_new_tokens,
            extra={"donor": int(item.answer), "other_key": int(other_val or item.answer), "noise": noise_val},
        )
        item_rows: list[dict[str, Any]] = []
        if rec_read and don_read and len(rec_read) == len(don_read):
            captured = flow.capture_site(loaded, donor_ids, layers, don_read, "resid")
            for layer in layers:
                values = align_right(captured[layer], len(rec_read))
                with hooks.patch_resid(loaded, int(layer), rec_read, values):
                    got = score_item(
                        loaded, ids, item, max_new_tokens,
                        extra={
                            "donor": int(item.answer),
                            "other_key": int(other_val or item.answer),
                            "noise": noise_val,
                        },
                    )
                metrics = score_metrics(got, answer=item.answer, stale=item.stale, donor_answer=other_val, clean=clean)
                gen = got.get("gen_value")
                item_rows.append({
                    "item_id": item.item_id,
                    "donor_id": donor.item_id,
                    "family_id": item.family_id,
                    "behaviour": item.behaviour,
                    "layer": int(layer),
                    "host": str(host_key(item)),
                    "target": item.target,
                    "donor_target": donor.target,
                    "other_key_value": other_val,
                    "redirect_other": float(gen is not None and other_val is not None and int(gen) == int(other_val)),
                    "redirect_noise": float(gen is not None and int(gen) == int(noise_val)),
                    "redirect_correct": float(gen is not None and int(gen) == int(item.answer)),
                    **metrics,
                })
        if out is not None:
            write_unit_rows(out, unit_id, item_rows)
        rows.extend(item_rows)
        log(f"k4 cross-key {i + 1}/{len(pairs)}")
    if out is not None:
        rows = read_unit_rows(out, [f"{a.item_id}__{b.item_id}" for a, b in pairs])
    frame = pd.DataFrame(rows)
    cells = summarize_family(
        frame, ["layer"],
        metrics=("redirect_other", "redirect_noise", "redirect_correct", *METRICS),
    )
    return rows, cells


def followup_b_estimates(n_items: int = 300) -> list[str]:
    """GPU time/rupee estimates for K2/K3/K4 and Z4 checkpoint campaigns."""
    seconds = score_seconds()
    lines = ["Follow-up B estimates (measured throughput; Rs 84/h + 18% GST)", f"score seconds/condition: {seconds:.4f}"]
    k2_arms = len(k2_condition_sets())
    k2_h = estimate_hours(n_items, 1 + k2_arms)
    lines.append(f"K2 head sets, {n_items} items, {1 + k2_arms} conditions: {cost_line(k2_h)}")
    readout_h = estimate_hours(n_items, 1)
    lines.append(f"K2 attn readout, {n_items} items, 1 forward: {cost_line(readout_h)}")
    k3_windows = 2
    k3_roles = len(LINE_ROLES)
    k3_h = estimate_hours(n_items, 1 + k3_roles * k3_windows * 2)  # roles + random_span
    lines.append(f"K3 twin-correct knockout, {n_items} items, L20-23/L22-25: {cost_line(k3_h)}")
    k4_h = estimate_hours(n_items, 1 + 6)
    lines.append(f"K4 cross-key read swap, ~{n_items} directed pairs, 6 layers: {cost_line(k4_h)}")
    # Z4: 6 RLVR step checkpoints × (exec_status T0-T3 + 480 E0 stale_wrong)
    exec_items = 960
    e0_subset = 480
    per_ckpt_h = estimate_hours(exec_items, 1) + estimate_hours(e0_subset * 2, 1)  # noted+twin-ish
    lines.append(f"Z4 per RLVR checkpoint (exec_status + 480 E0 stale_wrong): {cost_line(per_ckpt_h)}")
    lines.append(f"Z4 six checkpoints total: {cost_line(6 * per_ckpt_h)}")
    return lines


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
        model: Annotated[str | None, typer.Option("--model", help="qwen, olmo-sft, olmo-dpo, or olmo-rlvr.")] = None,
        resume: Annotated[bool, typer.Option("--resume", help="Skip items already written under --out.")] = False,
    ) -> None:
        """Knock out line roles on behaviour-selected E0 items."""
        try:
            run_conflict_stage(
                "knockout", config, out, e0_results, items, behaviour, windows, None, "note",
                True, limit, dry_run, device, echo=typer.echo, max_items=max_items,
                model=model, resume=resume,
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
        model: Annotated[str | None, typer.Option("--model", help="qwen, olmo-sft, olmo-dpo, or olmo-rlvr.")] = None,
        resume: Annotated[bool, typer.Option("--resume", help="Skip items already written under --out.")] = False,
    ) -> None:
        """Head-level knockout of one line role; writes a layer x head effect table."""
        try:
            run_conflict_stage(
                "heads", config, out, e0_results, items, behaviour, None, layers, role,
                True, limit, dry_run, device, echo=typer.echo, max_items=max_items,
                model=model, resume=resume,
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
        resume: Annotated[bool, typer.Option("--resume", help="Skip items already written under --out.")] = False,
    ) -> None:
        """Patch attention outputs from donor to recipient at the answer position and answer span."""
        try:
            run_conflict_stage(
                "interchange", config, out, e0_results, items, behaviour, None, layers, "note",
                answer_span, limit, dry_run, device, echo=typer.echo, max_items=max_items,
                resume=resume,
            )
        except (FileNotFoundError, ValueError, RuntimeError, DirtyTreeError) as exc:
            typer.echo(f"refused: {exc}", err=True)
            raise typer.Exit(code=1) from None

    @app.command("conflict-estimates")
    def conflict_estimates_cmd() -> None:
        """Print GPU time and rupee estimates for Olmo conflict runs, necessity, single-digit, and the note sweep."""
        for line in stage_estimates():
            typer.echo(line)
        for line in followup_b_estimates():
            typer.echo(line)

    @app.command("conflict-necessity")
    def conflict_necessity_cmd(
        config: Annotated[Path, typer.Option("--config", exists=True, dir_okay=False)],
        out: Annotated[Path, typer.Option("--out", file_okay=False)],
        e0_results: Annotated[Path, typer.Option("--e0-results", exists=True)],
        items: Annotated[Path, typer.Option("--items", exists=True)],
        behaviour: Annotated[str, typer.Option("--behaviour")] = "persist",
        layers: Annotated[str, typer.Option("--layers")] = "16-27",
        max_items: Annotated[int | None, typer.Option("--max-items")] = None,
        limit: Annotated[int, typer.Option("--limit")] = 0,
        dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
        device: Annotated[str | None, typer.Option("--device")] = None,
        model: Annotated[str | None, typer.Option("--model")] = None,
        resume: Annotated[bool, typer.Option("--resume")] = False,
    ) -> None:
        """Necessity mean-ablation on behaviour-selected v3 recipients, with per-unit writes and --resume."""
        try:
            cfg = _load_cfg(config)
            if device:
                cfg["device"] = device
            apply_model_alias(cfg, model)
            _require_pin(cfg)
            selected = sample_items(
                select_by_behaviour(e0_results, items, behaviour=behaviour, limit=limit),
                max_items,
                int(cfg.get("seed") or 0),
            )
            layer_ids = parse_layers(layers, n_layers=64)
            conditions = 1 + len(layer_ids) * len(NECESSITY_POSITIONS)
            hours = estimate_hours(len(selected), conditions)
            typer.echo(f"selected {len(selected)} items for behaviour={normalize_behaviour(behaviour)}")
            typer.echo(f"estimate: {len(selected)} items, {conditions} conditions, {cost_line(hours)}")
            if dry_run:
                return
            if not selected:
                raise ValueError(f"no items selected for behaviour={behaviour}")
            t0 = time.time()
            manifest = _open_stage_manifest(
                out, {**cfg, "stage": "conflict-necessity", "behaviour": behaviour, "n_items": len(selected)}, resume
            )
            loaded = e2.load_model(cfg)
            layer_ids = parse_layers(layers, n_layers=loaded.n_layers)
            rows, cells = run_conflict_necessity(
                loaded, selected, layers=layer_ids, prompt_id=e2.cfg_prompt_id(cfg),
                max_new_tokens=int(cfg.get("max_new_tokens", 8)), chat_template=chat_template_of(cfg),
                out=out, resume=resume, log=typer.echo,
            )
            _write_outputs(out, rows, cells, "E2 conflict necessity", [f"items: {len(selected)}"])
            finish_manifest(
                manifest,
                gpu_seconds=time.time() - t0 if str(cfg.get("device", "cpu")) in ("gpu", "cuda") else 0.0,
                rupees_per_gpu_hour=RUPEES_PER_HOUR,
            )
            typer.echo(f"wrote {e2.write_sums(out)}")
        except (FileNotFoundError, ValueError, RuntimeError, DirtyTreeError) as exc:
            typer.echo(f"refused: {exc}", err=True)
            raise typer.Exit(code=1) from None

    @app.command("note-position-sweep")
    def note_position_sweep_cmd(
        config: Annotated[Path, typer.Option("--config", exists=True, dir_okay=False)],
        out: Annotated[Path, typer.Option("--out", file_okay=False)],
        e0_results: Annotated[Path, typer.Option("--e0-results", exists=True)],
        items: Annotated[Path, typer.Option("--items", exists=True)],
        behaviour: Annotated[str, typer.Option("--behaviour")] = "persist",
        layers: Annotated[str | None, typer.Option("--layers", help="Layers to patch. Default: every layer.")] = None,
        max_items: Annotated[int | None, typer.Option("--max-items")] = 60,
        dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
        device: Annotated[str | None, typer.Option("--device")] = None,
        resume: Annotated[bool, typer.Option("--resume")] = False,
    ) -> None:
        """Patch note, init, and update lines across layers, with graded scoring."""
        try:
            cfg = _load_cfg(config)
            if device:
                cfg["device"] = device
            _require_pin(cfg)
            selected = sample_items(
                select_by_behaviour(e0_results, items, behaviour=behaviour),
                max_items,
                int(cfg.get("seed") or 0),
            )
            n_layers = 36
            layer_ids = parse_layers(layers, n_layers=n_layers) if layers else list(range(n_layers))
            conditions = len(layer_ids) * len(NOTE_SWEEP_ROLES)
            hours = estimate_hours(len(selected), conditions)
            typer.echo(f"selected {len(selected)} items for behaviour={normalize_behaviour(behaviour)}")
            typer.echo(f"estimate: {len(selected)} items, {conditions} conditions, {cost_line(hours)}")
            if dry_run:
                return
            if not selected:
                raise ValueError(f"no items selected for behaviour={behaviour}")
            t0 = time.time()
            manifest = _open_stage_manifest(
                out, {**cfg, "stage": "note-position-sweep", "behaviour": behaviour, "n_items": len(selected)}, resume
            )
            loaded = e2.load_model(cfg)
            layer_ids = parse_layers(layers, n_layers=loaded.n_layers) if layers else list(range(loaded.n_layers))
            rows, cells = run_note_position_sweep(
                loaded, selected, layers=layer_ids, prompt_id=e2.cfg_prompt_id(cfg),
                max_new_tokens=int(cfg.get("max_new_tokens", 8)), chat_template=chat_template_of(cfg),
                out=out, resume=resume, log=typer.echo,
            )
            _write_outputs(out, rows, cells, "E2 note-position sweep", [f"items: {len(selected)}"])
            finish_manifest(
                manifest,
                gpu_seconds=time.time() - t0 if str(cfg.get("device", "cpu")) in ("gpu", "cuda") else 0.0,
                rupees_per_gpu_hour=RUPEES_PER_HOUR,
            )
            typer.echo(f"wrote {e2.write_sums(out)}")
        except (FileNotFoundError, ValueError, RuntimeError, DirtyTreeError) as exc:
            typer.echo(f"refused: {exc}", err=True)
            raise typer.Exit(code=1) from None

    @app.command("conflict-k2-heads")
    def conflict_k2_heads_cmd(
        config: Annotated[Path, typer.Option("--config", exists=True, dir_okay=False)],
        out: Annotated[Path, typer.Option("--out", file_okay=False)],
        e0_results: Annotated[Path, typer.Option("--e0-results", exists=True)],
        items: Annotated[Path, typer.Option("--items", exists=True)],
        behaviour: Annotated[str, typer.Option("--behaviour")] = "persist",
        role: Annotated[str, typer.Option("--role")] = "note",
        max_items: Annotated[int | None, typer.Option("--max-items")] = 300,
        limit: Annotated[int, typer.Option("--limit")] = 0,
        dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
        device: Annotated[str | None, typer.Option("--device")] = None,
        model: Annotated[str | None, typer.Option("--model")] = None,
        resume: Annotated[bool, typer.Option("--resume")] = False,
    ) -> None:
        """K2 joint/alone/secondary/opposite/random head knockouts."""
        try:
            cfg = _load_cfg(config)
            if device:
                cfg["device"] = device
            apply_model_alias(cfg, model)
            _require_pin(cfg)
            selected = sample_items(
                select_by_behaviour(e0_results, items, behaviour=behaviour, limit=limit),
                max_items,
                int(cfg.get("seed") or 0),
            )
            arms = k2_condition_sets(seed=int(cfg.get("seed") or 0))
            hours = estimate_hours(len(selected), 1 + len(arms))
            typer.echo(f"selected {len(selected)} items; arms {len(arms)}; {cost_line(hours)}")
            if dry_run:
                return
            if not selected:
                raise ValueError(f"no items selected for behaviour={behaviour}")
            t0 = time.time()
            manifest = _open_stage_manifest(
                out,
                {
                    **cfg,
                    "stage": "k2-heads",
                    "behaviour": behaviour,
                    "n_items": len(selected),
                    "e0_results": str(_resolve_results(e0_results).resolve()),
                    "items": str(Path(items).resolve()),
                },
                resume,
            )
            loaded = e2.load_model(cfg)
            rows, cells = run_k2_head_sets(
                loaded, selected, role=role, prompt_id=e2.cfg_prompt_id(cfg),
                max_new_tokens=int(cfg.get("max_new_tokens", 8)), chat_template=chat_template_of(cfg),
                out=out, resume=resume, seed=int(cfg.get("seed") or 0), log=typer.echo,
            )
            _write_outputs(out, rows, cells, "E2 K2 head sets", [f"items: {len(selected)}", f"arms: {len(arms)}"])
            finish_manifest(
                manifest,
                gpu_seconds=time.time() - t0 if str(cfg.get("device", "cpu")) in ("gpu", "cuda") else 0.0,
                rupees_per_gpu_hour=RUPEES_PER_HOUR,
            )
            typer.echo(f"wrote {e2.write_sums(out)}")
        except (FileNotFoundError, ValueError, RuntimeError, DirtyTreeError) as exc:
            typer.echo(f"refused: {exc}", err=True)
            raise typer.Exit(code=1) from None

    @app.command("conflict-k2-attn")
    def conflict_k2_attn_cmd(
        config: Annotated[Path, typer.Option("--config", exists=True, dir_okay=False)],
        out: Annotated[Path, typer.Option("--out", file_okay=False)],
        e0_results: Annotated[Path, typer.Option("--e0-results", exists=True)],
        items: Annotated[Path, typer.Option("--items", exists=True)],
        behaviour: Annotated[str, typer.Option("--behaviour")] = "all",
        role: Annotated[str, typer.Option("--role")] = "note",
        max_items: Annotated[int | None, typer.Option("--max-items")] = 300,
        limit: Annotated[int, typer.Option("--limit")] = 0,
        dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
        device: Annotated[str | None, typer.Option("--device")] = None,
        model: Annotated[str | None, typer.Option("--model")] = None,
        resume: Annotated[bool, typer.Option("--resume")] = False,
    ) -> None:
        """K2 attention-weight readout (answer → claim tokens) for the named heads."""
        try:
            cfg = _load_cfg(config)
            if device:
                cfg["device"] = device
            apply_model_alias(cfg, model)
            _require_pin(cfg)
            selected = sample_items(
                select_by_behaviour(e0_results, items, behaviour=behaviour, limit=limit),
                max_items,
                int(cfg.get("seed") or 0),
            )
            hours = estimate_hours(len(selected), 1)
            typer.echo(f"selected {len(selected)} items; {cost_line(hours)}")
            if dry_run:
                return
            if not selected:
                raise ValueError(f"no items selected for behaviour={behaviour}")
            t0 = time.time()
            manifest = _open_stage_manifest(
                out,
                {
                    **cfg,
                    "stage": "k2-attn",
                    "behaviour": behaviour,
                    "n_items": len(selected),
                    "e0_results": str(_resolve_results(e0_results).resolve()),
                    "items": str(Path(items).resolve()),
                },
                resume,
            )
            loaded = e2.load_model(cfg)
            rows, cells = run_k2_attn_readout(
                loaded, selected, role=role, prompt_id=e2.cfg_prompt_id(cfg),
                chat_template=chat_template_of(cfg), out=out, resume=resume, log=typer.echo,
            )
            _write_outputs(out, rows, cells, "E2 K2 attention readout", [f"items: {len(selected)}"])
            finish_manifest(
                manifest,
                gpu_seconds=time.time() - t0 if str(cfg.get("device", "cpu")) in ("gpu", "cuda") else 0.0,
                rupees_per_gpu_hour=RUPEES_PER_HOUR,
            )
            typer.echo(f"wrote {e2.write_sums(out)}")
        except (FileNotFoundError, ValueError, RuntimeError, DirtyTreeError) as exc:
            typer.echo(f"refused: {exc}", err=True)
            raise typer.Exit(code=1) from None

    @app.command("conflict-k4-cross-key")
    def conflict_k4_cmd(
        config: Annotated[Path, typer.Option("--config", exists=True, dir_okay=False)],
        out: Annotated[Path, typer.Option("--out", file_okay=False)],
        e0_results: Annotated[
            Path | None,
            typer.Option("--e0-results", help="Optional E0 results; ignored when the pool has no pairs."),
        ] = None,
        items: Annotated[
            Path | None,
            typer.Option("--items", help="Optional E0 items; K4 falls back to --pool when no pairs."),
        ] = None,
        behaviour: Annotated[str, typer.Option("--behaviour")] = "all",
        layers: Annotated[str, typer.Option("--layers")] = "19-24",
        max_items: Annotated[int | None, typer.Option("--max-items")] = 300,
        limit: Annotated[int, typer.Option("--limit")] = 0,
        n_hosts: Annotated[
            int,
            typer.Option("--n-hosts", help="Hosts in the dedicated cross-key pool (2 items each)."),
        ] = 150,
        pool: Annotated[
            Path,
            typer.Option("--pool", help="Directory for the solver-verified cross-key item pool."),
        ] = Path("store/dev_v3_cross_key"),
        pool_seed: Annotated[int, typer.Option("--pool-seed")] = 401,
        dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
        device: Annotated[str | None, typer.Option("--device")] = None,
        model: Annotated[str | None, typer.Option("--model")] = None,
        resume: Annotated[bool, typer.Option("--resume")] = False,
    ) -> None:
        """K4 cross-key read-span swap on shared-host items."""
        try:
            cfg = _load_cfg(config)
            if device:
                cfg["device"] = device
            apply_model_alias(cfg, model)
            if not dry_run:
                _require_pin(cfg)
            selected, pairs, pool_meta = select_k4_items(
                e0_results=e0_results,
                items=items,
                behaviour=behaviour,
                limit=limit,
                max_items=max_items,
                seed=int(cfg.get("seed") or 0),
                n_hosts=int(n_hosts),
                pool_dir=pool,
                pool_seed=int(pool_seed),
                build_pool=True,
                log=typer.echo,
            )
            layer_ids = parse_layers(layers, n_layers=64)
            hours = estimate_hours(max(len(pairs), 1), 1 + len(layer_ids))
            typer.echo(
                f"selected {len(selected)} items; cross-key pairs {len(pairs)}; "
                f"source={pool_meta.get('source')}; {cost_line(hours)}"
            )
            if dry_run:
                if not pairs:
                    raise ValueError("no cross-key host pairs found")
                return
            if not pairs:
                raise ValueError("no cross-key host pairs found")
            t0 = time.time()
            manifest = _open_stage_manifest(
                out,
                {
                    **cfg,
                    "stage": "k4-cross-key",
                    "behaviour": behaviour,
                    "n_items": len(selected),
                    "n_pairs": len(pairs),
                    "pool_meta": pool_meta,
                    "e0_results": None if e0_results is None else str(Path(e0_results).resolve()),
                    "items": None if items is None else str(Path(items).resolve()),
                    "pool": str(Path(pool).resolve()),
                },
                resume,
            )
            loaded = e2.load_model(cfg)
            layer_ids = parse_layers(layers, n_layers=loaded.n_layers)
            rows, cells = run_cross_key_read_swap(
                loaded, selected, layers=layer_ids, prompt_id=e2.cfg_prompt_id(cfg),
                max_new_tokens=int(cfg.get("max_new_tokens", 8)), chat_template=chat_template_of(cfg),
                out=out, resume=resume, log=typer.echo,
            )
            _write_outputs(out, rows, cells, "E2 K4 cross-key read swap", [f"pairs: {len(pairs)}"])
            finish_manifest(
                manifest,
                gpu_seconds=time.time() - t0 if str(cfg.get("device", "cpu")) in ("gpu", "cuda") else 0.0,
                rupees_per_gpu_hour=RUPEES_PER_HOUR,
            )
            typer.echo(f"wrote {e2.write_sums(out)}")
        except (FileNotFoundError, ValueError, RuntimeError, DirtyTreeError) as exc:
            typer.echo(f"refused: {exc}", err=True)
            raise typer.Exit(code=1) from None

    @app.command("single-digit-triads")
    def single_digit_triads_cmd(
        items: Annotated[Path, typer.Option("--items", exists=True)] = Path("store/dev_v3_single_digit"),
        out: Annotated[Path, typer.Option("--out", file_okay=False)] = Path("store/dev_v3_single_digit_triads"),
        seed: Annotated[int, typer.Option("--seed")] = 302,
    ) -> None:
        """Build E2 triads from store/dev_v3_single_digit."""
        try:
            report = build_single_digit_triads(items, out, seed=seed)
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            typer.echo(f"refused: {exc}", err=True)
            raise typer.Exit(code=1) from None
        typer.echo(f"wrote {report['path']}: {report['n_triads']} triads")

    @app.command("single-digit")
    def single_digit_cmd(
        config: Annotated[Path, typer.Option("--config", exists=True, dir_okay=False)] = Path(
            "configs/campaigns/e2_single_digit.yaml"
        ),
        out: Annotated[Path, typer.Option("--out", file_okay=False)] = Path("store/runs/e2_single_digit"),
        triads: Annotated[Path | None, typer.Option("--triads")] = None,
        layers: Annotated[str | None, typer.Option("--layers")] = None,
        max_items: Annotated[int | None, typer.Option("--max-items")] = None,
        dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
        device: Annotated[str | None, typer.Option("--device")] = None,
        resume: Annotated[bool, typer.Option("--resume")] = False,
    ) -> None:
        """Score single-digit E2 triads with first-token transfer and log-odds as the primary readout."""
        try:
            cfg = _load_cfg(config)
            if device:
                cfg["device"] = device
            _require_pin(cfg)
            triad_path = Path(triads or cfg.get("triads") or "store/dev_v3_single_digit_triads/triads_e2_single_digit.jsonl.zst")
            units = e2.read_triads(triad_path) if triad_path.is_file() else []
            if max_items:
                units = sample_items(units, max_items, int(cfg.get("seed") or 0))
            n_layers = 36
            layer_ids = parse_layers(layers or str(cfg.get("layers") or "0-35"), n_layers=n_layers)
            conditions = len(layer_ids)
            hours = estimate_hours(len(units) or int(cfg.get("n_units") or 1920), conditions)
            typer.echo("primary readout: first_token_transfer, log_odds_donor_vs_recipient")
            typer.echo(f"estimate: {len(units) or int(cfg.get('n_units') or 1920)} triads, {conditions} conditions, {cost_line(hours)}")
            if dry_run:
                return
            if not units:
                raise FileNotFoundError(f"no single-digit triads at {triad_path}")
            t0 = time.time()
            manifest = _open_stage_manifest(out, {**cfg, "stage": "single-digit", "n_items": len(units)}, resume)
            loaded = e2.load_model(cfg)
            layer_ids = parse_layers(layers or str(cfg.get("layers") or "0-35"), n_layers=loaded.n_layers)
            rows, cells = run_single_digit_graded(
                loaded, units, layers=layer_ids, prompt_id=e2.cfg_prompt_id(cfg),
                max_new_tokens=int(cfg.get("max_new_tokens", 8)), out=out, resume=resume, log=typer.echo,
            )
            _write_outputs(
                out, rows, cells, "E2 single-digit graded scoring",
                ["primary readout: first_token_transfer and log_odds_donor_vs_recipient"],
            )
            finish_manifest(
                manifest,
                gpu_seconds=time.time() - t0 if str(cfg.get("device", "cpu")) in ("gpu", "cuda") else 0.0,
                rupees_per_gpu_hour=RUPEES_PER_HOUR,
            )
            typer.echo(f"wrote {e2.write_sums(out)}")
        except (FileNotFoundError, ValueError, RuntimeError, DirtyTreeError) as exc:
            typer.echo(f"refused: {exc}", err=True)
            raise typer.Exit(code=1) from None
