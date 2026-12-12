"""Exploratory E2 flow checks: attention knockout and activation necessity (noising).

These runs explain why single-position interchange can fail. They use the kept recipient units of a
finished localize run, the same E2 rendering (unstripped program text), and prompt P1b.

Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

import json
import random
import time
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import typer
import yaml

from rc.analysis.stats import family_bootstrap
from rc.common.config import config_hash
from rc.common.manifest import MANIFEST_NAME, DirtyTreeError, finish_manifest, write_manifest
from rc.exp import e2_interchange as e2
from rc.gen.schema import Program, Triad
from rc.run.prompts import render

WINDOWS = tuple(range(0, 34, 2))
WINDOW = 4
TOKEN_SETS = ("update", "read", "note", "value")
RANDOM_SEEDS = 5
NECESSITY_POSITIONS = ("pos_update", "pos_read", "pos_pre_answer", "update_span", "read_span")
BUDGET_HOURS = 1.5
DEFAULT_KEPT = 67
DEFAULT_FROM_RUN = Path("store/runs/e2_big_loc_refit")
PINNED_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
VALUE_DONOR = "D1"
PROMPT_TOKENS = 220
ANSWER_TOKENS = 4
GEN_STEPS = 5
N_CANDIDATES = 6
PASS_OVERHEAD_S = 0.025
TOKENS_PER_SECOND = 12000.0


def window_layers(start: int, n_layers: int, width: int = WINDOW) -> list[int]:
    return [layer for layer in range(start, start + width) if 0 <= layer < n_layers]


def knockout_windows(n_layers: int = 36) -> list[int]:
    return [start for start in WINDOWS if start < n_layers]


def _render_offsets(
    tok, prog: Program, prompt_id: str, chat_template: str | None = None,
) -> tuple[str, list[tuple[int, int]], int, str]:
    # Same unstripped rendering as e2.program_positions (E2 newline deviation).
    if chat_template is None:
        text = render(tok, prog.text, prompt_id=prompt_id)
    else:
        text = render(tok, prog.text, prompt_id=prompt_id, chat_template=chat_template)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = [tuple(o) for o in enc["offset_mapping"]]
    body = prog.text.rstrip("\n")
    start = text.find(body)
    if start < 0:
        raise ValueError("program text must appear in the rendered prompt")
    return text, offsets, start, body


def _line_ranges(body: str, start: int) -> list[tuple[int, int]]:
    ranges = []
    cursor = start
    for line in body.split("\n"):
        ranges.append((cursor, cursor + len(line)))
        cursor += len(line) + 1
    return ranges


def _overlap(offsets: Sequence[tuple[int, int]], lo: int, hi: int) -> list[int]:
    return [i for i, (a, b) in enumerate(offsets) if b > a and b > lo and a < hi]


def line_tokens(tok, prog: Program, line_no: int, prompt_id: str, chat_template: str | None = None) -> list[int]:
    _text, offsets, start, body = _render_offsets(tok, prog, prompt_id, chat_template)
    ranges = _line_ranges(body, start)
    if not 1 <= line_no <= len(ranges):
        return []
    lo, hi = ranges[line_no - 1]
    return _overlap(offsets, lo, hi)


def note_tokens(tok, prog: Program, prompt_id: str, chat_template: str | None = None) -> list[int]:
    lines = set()
    for name, number in prog.lines.items():
        if name.startswith("note"):
            lines.add(int(number))
    for i, line in enumerate(prog.text.splitlines(), start=1):
        if line.lstrip().startswith("#"):
            lines.add(i)
    out: list[int] = []
    for number in sorted(lines):
        out.extend(line_tokens(tok, prog, number, prompt_id, chat_template))
    return sorted(set(out))


def _line_numbers_matching(prog: Program, needles: Sequence[str]) -> list[int]:
    """1-based line numbers whose stripped text equals a claim/filler needle (also stripped)."""
    wanted = {str(n).strip() for n in needles if str(n).strip()}
    if not wanted:
        return []
    hits: list[int] = []
    for i, line in enumerate(prog.text.splitlines(), start=1):
        if line.strip() in wanted:
            hits.append(i)
    return hits


def claim_line_tokens(
    tok,
    prog: Program,
    claim_lines: Sequence[str],
    prompt_id: str,
    chat_template: str | None = None,
) -> list[int]:
    """Tokens covering ``v3.claim_lines`` only (W4-1); empty when no claim matches."""
    out: list[int] = []
    for number in _line_numbers_matching(prog, claim_lines):
        out.extend(line_tokens(tok, prog, number, prompt_id, chat_template))
    return sorted(set(out))


def filler_note_none_tokens(
    tok, prog: Program, prompt_id: str, chat_template: str | None = None,
) -> list[int]:
    """Tokens on filler ``# NOTE: none`` lines, as their own knockout control (W4-1)."""
    out: list[int] = []
    for number in _line_numbers_matching(prog, ("# NOTE: none",)):
        out.extend(line_tokens(tok, prog, number, prompt_id, chat_template))
    return sorted(set(out))


def value_literal_tokens(tok, prog: Program, value: int, prompt_id: str) -> list[int]:
    _text, offsets, start, body = _render_offsets(tok, prog, prompt_id)
    needle = str(int(value))
    hits: list[int] = []
    cursor = 0
    while True:
        found = body.find(needle, cursor)
        if found < 0:
            break
        before = body[found - 1] if found else ""
        after = body[found + len(needle)] if found + len(needle) < len(body) else ""
        if not before.isdigit() and not after.isdigit():
            hits.extend(_overlap(offsets, start + found, start + found + len(needle)))
        cursor = found + 1
    return sorted(set(hits))


def token_sets_for(tok, triad: Triad, prompt_id: str) -> dict[str, list[int]]:
    prog = triad.recipient.program
    update = line_tokens(tok, prog, int(prog.lines["update"]), prompt_id) if "update" in prog.lines else []
    read = line_tokens(tok, prog, int(prog.lines["read"]), prompt_id) if "read" in prog.lines else []
    return {
        "update": update,
        "read": read,
        "note": note_tokens(tok, prog, prompt_id),
        "value": value_literal_tokens(tok, prog, int(triad.recipient.cell.start), prompt_id),
    }


def random_same_size(n_tokens: int, size: int, forbidden: Sequence[int], seed: int) -> list[int]:
    blocked = set(int(x) for x in forbidden)
    pool = [i for i in range(n_tokens) if i not in blocked]
    if size <= 0 or not pool:
        return []
    rng = random.Random(seed)
    size = min(size, len(pool))
    return sorted(rng.sample(pool, size))


def random_span(n_tokens: int, size: int, forbidden: Sequence[int], seed: int) -> list[int]:
    if size <= 0 or n_tokens <= 0:
        return []
    size = min(size, n_tokens)
    blocked = set(int(x) for x in forbidden)
    rng = random.Random(seed)
    starts = list(range(0, n_tokens - size + 1))
    rng.shuffle(starts)
    for start in starts:
        span = list(range(start, start + size))
        if blocked.isdisjoint(span):
            return span
    return []


def apply_knockout_mask(mask, query_pos: int, key_positions: Sequence[int]):
    """Block attention from ``query_pos`` to ``key_positions`` on a 4D attention mask."""
    if mask is None:
        raise ValueError("attention mask is required for knockout")
    edited = mask.clone()
    keys = [int(k) for k in key_positions if 0 <= int(k) < edited.shape[-1]]
    if not keys or not 0 <= int(query_pos) < edited.shape[-2]:
        return edited
    if edited.dtype.is_floating_point:
        edited[..., int(query_pos), keys] = torch_min(edited)
    else:
        edited[..., int(query_pos), keys] = False
    return edited


def torch_min(mask) -> float:
    import torch

    if mask.dtype.is_floating_point:
        return float(torch.finfo(mask.dtype).min)
    return 0.0


def causal_additive_mask(batch: int, length: int, dtype, device):
    import torch

    mask = torch.zeros((batch, 1, length, length), dtype=dtype, device=device)
    future = torch.triu(torch.ones((length, length), dtype=torch.bool, device=device), diagonal=1)
    mask = mask.masked_fill(future, torch.finfo(dtype).min if dtype.is_floating_point else -1e9)
    return mask


@contextmanager
def attention_knockout(loaded, layers: Sequence[int], query_pos: int, key_positions: Sequence[int]):
    """Block attention edges from ``query_pos`` to ``key_positions`` in all heads of ``layers``."""
    import torch

    handles = []

    def make_hook():
        def hook(module, args, kwargs):
            hidden = kwargs.get("hidden_states")
            if hidden is None and args:
                hidden = args[0]
            mask = kwargs.get("attention_mask")
            if mask is None and hidden is not None:
                dtype = hidden.dtype if hidden.dtype.is_floating_point else torch.float32
                mask = causal_additive_mask(hidden.shape[0], hidden.shape[1], dtype, hidden.device)
            if mask is None or getattr(mask, "dim", lambda: 0)() != 4:
                return None
            kwargs = dict(kwargs)
            kwargs["attention_mask"] = apply_knockout_mask(mask, query_pos, key_positions)
            return args, kwargs

        return hook

    try:
        for layer in layers:
            handles.append(loaded.attn(layer).register_forward_pre_hook(make_hook(), with_kwargs=True))
        yield
    finally:
        for handle in handles:
            handle.remove()


def kept_ids_from_run(run_dir: Path) -> list[str]:
    """Kept recipient unit ids: localize ``rows/<unit_id>.parquet`` are the filtered clean units."""
    rows = Path(run_dir) / "rows"
    if rows.is_dir():
        ids = sorted(p.name[: -len(".parquet")] for p in rows.glob("*.parquet"))
        if ids:
            return ids
    filt_path = Path(run_dir) / "recipient_filter.json"
    if not filt_path.is_file():
        raise FileNotFoundError(f"{run_dir}: need rows/*.parquet or recipient_filter.json")
    return []


def select_kept_units(units: Sequence[Triad], run_dir: Path) -> list[Triad]:
    ids = kept_ids_from_run(run_dir)
    by_id = {e2.make_unit_id(t.triad_id, t.operator): t for t in units}
    if ids:
        missing = [uid for uid in ids if uid not in by_id]
        if missing:
            raise ValueError(f"{run_dir}: kept unit ids missing from the units file: {missing[:5]}")
        return [by_id[uid] for uid in ids]
    filt = json.loads((Path(run_dir) / "recipient_filter.json").read_text(encoding="utf-8"))
    excluded = set(filt.get("excluded_unit_ids") or [])
    for row in filt.get("excluded") or []:
        if isinstance(row, dict) and row.get("unit_id"):
            excluded.add(str(row["unit_id"]))
    if not excluded and int(filt.get("n_excluded") or 0) > 0:
        raise ValueError(f"{run_dir}: recipient filter lists exclusions but no excluded unit ids")
    return [t for t in units if e2.make_unit_id(t.triad_id, t.operator) not in excluded]


def rival_values(triad: Triad) -> dict[str, int]:
    """Correct answer and the unit's rival integers (every donor prediction of the rendered operator)."""
    rivals = triad.rivals[triad.operator]
    out: dict[str, int] = {}
    for name, per_donor in rivals.items():
        if isinstance(per_donor, dict):
            for donor, value in per_donor.items():
                out[f"{name}:{donor}"] = int(value)
        else:
            out[name] = int(per_donor[0])
    answer = triad.recipient.program.answer
    none = rivals.get("none")
    if answer is not None:
        correct = int(answer)
    elif isinstance(none, dict):
        correct = int(none["D1"])
    else:
        correct = int(none[0]) if none is not None else 0
    out["correct"] = correct
    stale = rivals.get("stale_note")
    if isinstance(stale, dict):
        out["stale_note"] = int(stale["D1"])
    elif stale is not None:
        out["stale_note"] = int(stale[0])
    if answer is None or none is None:
        out["none"] = correct
    elif isinstance(none, dict):
        out["none"] = int(none["D1"])
    else:
        out["none"] = int(none[0])
    return out


def margin_of(logp: dict[str, float], correct: int, rivals: dict[str, int]) -> float:
    correct_lp = logp[str(correct)] if str(correct) in logp else logp.get("correct", float("nan"))
    others = [
        logp[str(v)]
        for name, v in rivals.items()
        if name != "correct" and int(v) != int(correct) and str(v) in logp
    ]
    if not others:
        return float(correct_lp)
    return float(correct_lp) - float(max(others))


def candidate_map(values: dict[str, int]) -> dict[str, int]:
    """Distinct answer integers, keyed by the integer string so scoring stays unique."""
    out: dict[str, int] = {}
    for value in values.values():
        out[str(int(value))] = int(value)
    return out


def score_prompt(loaded, ids: Sequence[int], values: dict[str, int], max_new_tokens: int) -> dict[str, Any]:
    import torch

    from rc.run.generate import greedy, parse_int
    from rc.run.score import continuation_logprobs, rival_ids

    cmap = candidate_map(values)
    conts = rival_ids(loaded.tok, cmap)
    names = list(conts)
    with torch.no_grad():
        lps = continuation_logprobs(loaded, list(ids), [conts[name] for name in names]).tolist()
    logp = dict(zip(names, lps))
    generated = greedy(loaded, ids, max_new_tokens)
    text = loaded.tok.decode(generated, skip_special_tokens=True)
    value = parse_int(text)
    correct = int(values["correct"])
    stale = values.get("stale_note")
    return {
        "logp": logp,
        "margin": margin_of(logp, correct, values),
        "gen_text": text,
        "gen_value": value,
        "correct": value is not None and int(value) == correct,
        "switch_stale": stale is not None and value is not None and int(value) == int(stale) and int(stale) != correct,
        "stale": None if stale is None else int(stale),
    }


def summarize_cells(rows: pd.DataFrame, group_cols: Sequence[str], metrics: Sequence[str], seed: int = 0) -> pd.DataFrame:
    out = []
    if rows.empty:
        return pd.DataFrame()
    for key, group in rows.groupby(list(group_cols), dropna=False, sort=False):
        key_t = key if isinstance(key, tuple) else (key,)
        rec = dict(zip(group_cols, key_t))
        rec["n_units"] = int(len(group))
        rec["n_families"] = int(group["family_id"].nunique())
        families = group["family_id"].astype(str).to_numpy()
        for metric in metrics:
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
                n_boot=2000,
                seed=seed,
                alpha=0.05,
                weighting="family",
                min_families=5,
            )
            rec[metric] = boot["estimate"]
            rec[f"{metric}_lo"] = boot["lo"]
            rec[f"{metric}_hi"] = boot["hi"]
        primary = metrics[0]
        rec["effect"] = rec.get(primary)
        rec["effect_lo"] = rec.get(f"{primary}_lo")
        rec["effect_hi"] = rec.get(f"{primary}_hi")
        out.append(rec)
    return pd.DataFrame(out)


def write_summary(path: Path, title: str, cells: pd.DataFrame, extra: Sequence[str], sort_col: str) -> None:
    lines = [title, "", f"cells: {len(cells)}", *extra, ""]
    if not cells.empty and sort_col in cells.columns:
        show = cells.sort_values(sort_col, ascending=False, key=lambda s: s.abs() if s.dtype.kind == "f" else s)
        lines.append(show.head(30).to_string(index=False))
    elif not cells.empty:
        lines.append(cells.head(30).to_string(index=False))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def score_seconds() -> float:
    """Project cost model: one batched teacher-forced pass plus greedy re-forwards."""
    tf_tokens = N_CANDIDATES * (PROMPT_TOKENS + ANSWER_TOKENS)
    gen_tokens = GEN_STEPS * PROMPT_TOKENS
    passes = 1 + GEN_STEPS
    return passes * PASS_OVERHEAD_S + (tf_tokens + gen_tokens) / TOKENS_PER_SECOND


def estimate_seconds(n_units: int, n_conditions: int) -> float:
    return n_units * n_conditions * score_seconds()


def knockout_condition_count(n_layers: int = 36, match_each_set: bool = True) -> int:
    windows = len(knockout_windows(n_layers))
    named = len(TOKEN_SETS)
    random_n = named * RANDOM_SEEDS if match_each_set else RANDOM_SEEDS
    return windows * (named + random_n) + 1


def necessity_condition_count(n_layers: int = 36, random_control: str = "all") -> int:
    resid = n_layers * len(NECESSITY_POSITIONS)
    extra = n_layers * 2
    sites = resid + extra
    replacements = 2
    random_n = sites if random_control == "all" else n_layers
    return sites * replacements + random_n + 1


def choose_grids(n_units: int, n_layers: int = 36, full_grid: bool = False) -> dict[str, Any]:
    full_k = knockout_condition_count(n_layers, match_each_set=True)
    cheap_k = knockout_condition_count(n_layers, match_each_set=False)
    full_n = necessity_condition_count(n_layers, "all")
    cheap_n = necessity_condition_count(n_layers, "layer")
    options: list[dict[str, Any]] = []
    for k_match, k_count, k_name in (
        (True, full_k, "random matched to each token set"),
        (False, cheap_k, "random matched to the update-line size"),
    ):
        for r_mode, n_count, n_name in (
            ("all", full_n, "random-position control at every site"),
            ("layer", cheap_n, "random-position control once per layer"),
        ):
            knockout_s = estimate_seconds(n_units, k_count)
            necessity_s = estimate_seconds(n_units, n_count) + estimate_seconds(n_units, 6)
            seconds = knockout_s + necessity_s
            options.append({
                "match_each_set": k_match,
                "random_control": r_mode,
                "knockout_conditions": k_count,
                "necessity_conditions": n_count,
                "knockout_grid": k_name,
                "necessity_grid": n_name,
                "knockout_hours": knockout_s / 3600,
                "necessity_hours": necessity_s / 3600,
                "hours": seconds / 3600,
                "seconds": seconds,
            })
    if full_grid:
        chosen = dict(options[0])
    else:
        fitting = [opt for opt in options if float(opt["hours"]) <= BUDGET_HOURS]
        chosen = dict(fitting[0] if fitting else min(options, key=lambda o: float(o["hours"])))
    chosen["over_budget"] = float(chosen["hours"]) > BUDGET_HOURS
    chosen["full_grid"] = bool(full_grid)
    chosen["options"] = options
    chosen["token_sets"] = list(TOKEN_SETS)
    return chosen


def format_dry_run(n_units: int, n_layers: int = 36, full_grid: bool = False) -> list[str]:
    plan = choose_grids(n_units, n_layers, full_grid=full_grid)
    lines = [
        "E2 flow dry-run (exploratory; no model loaded)",
        f"kept units: {n_units}",
        f"budget: {BUDGET_HOURS:.2f} GPU-hours on A100 40GB",
        f"{'grid':54s} {'knock':>6s} {'necess':>7s} {'k_h':>7s} {'n_h':>7s} {'hours':>7s} {'fits':>6s}",
    ]
    for opt in plan["options"]:
        label = f"{opt['knockout_grid']}; {opt['necessity_grid']}"
        lines.append(
            f"{label:54.54s} {opt['knockout_conditions']:6d} {opt['necessity_conditions']:7d} "
            f"{opt['knockout_hours']:7.3f} {opt['necessity_hours']:7.3f} {opt['hours']:7.3f} "
            f"{str(opt['hours'] <= BUDGET_HOURS):>6s}"
        )
    lines.append(
        f"chosen: {plan['knockout_grid']}; {plan['necessity_grid']}; "
        f"{plan['hours']:.3f} h (knockout {plan['knockout_hours']:.3f} h, "
        f"necessity {plan['necessity_hours']:.3f} h); over_budget={plan['over_budget']}"
    )
    if plan["over_budget"] and not plan["full_grid"]:
        lines.append("over budget: cheapest grid that keeps all token sets")
    elif plan["over_budget"]:
        lines.append("over budget: full requested grid")
    lines.append("token sets kept: update, read, note, value, random same-size control")
    lines.append(
        "cost: pass_overhead_s 0.025, tokens_per_second 12000, "
        f"{PROMPT_TOKENS} prompt tokens, batched rival scores plus greedy"
    )
    return lines


def _positions_for(kind: str, ids_pos: dict[str, int], spans: dict[str, list[int]]) -> list[int]:
    if kind in spans:
        return list(spans[kind])
    if kind not in ids_pos:
        return []
    return [int(ids_pos[kind])]


def capture_site(loaded, ids: Sequence[int], layers: Sequence[int], positions: Sequence[int], site: str) -> dict[int, Any]:
    import torch

    from rc.run import hooks

    store: dict = {}
    with torch.no_grad(), hooks.capture(loaded, site, list(layers), store, list(positions)):
        loaded.model(input_ids=torch.tensor([list(ids)], device=loaded.device), use_cache=False)
    return {layer: store[(site, layer)][0].detach().cpu() for layer in layers}


def _knock_row(triad, uid, name, window, seed, got, clean, n_keys) -> dict[str, Any]:
    return {
        "unit_id": uid,
        "family_id": triad.family_id,
        "token_set": name,
        "window": int(window),
        "seed": int(seed),
        "n_keys": int(n_keys),
        "margin": got["margin"],
        "clean_margin": clean["margin"],
        "margin_change": got["margin"] - clean["margin"],
        "correct": bool(got["correct"]),
        "clean_correct": bool(clean["correct"]),
        "accuracy": float(bool(got["correct"])),
        "accuracy_drop": float(clean["correct"]) - float(got["correct"]),
        "switch_stale": float(bool(got["switch_stale"])),
        "gen_value": got["gen_value"],
    }


def unit_rows_path(out: Path, unit_id: str) -> Path:
    return Path(out) / "units" / f"{unit_id}.parquet"


def unit_is_written(out: Path, unit_id: str) -> bool:
    """True when this unit's result file exists and can be read."""
    path = unit_rows_path(out, unit_id)
    if not path.is_file():
        return False
    try:
        pd.read_parquet(path)
    except Exception:
        return False
    return True


def write_unit_rows(out: Path, unit_id: str, rows: Sequence[dict[str, Any]]) -> Path:
    """Write one unit's rows atomically so a crash cannot leave a finished-looking partial file."""
    path = unit_rows_path(out, unit_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    pd.DataFrame(list(rows)).to_parquet(tmp)
    tmp.replace(path)
    return path


def assemble_unit_rows(out: Path, units: Sequence[Triad]) -> pd.DataFrame:
    """Concatenate per-unit files in the kept-unit order."""
    frames = []
    for triad in units:
        uid = e2.make_unit_id(triad.triad_id, triad.operator)
        path = unit_rows_path(out, uid)
        if path.is_file():
            frames.append(pd.read_parquet(path))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def run_knockout(
    loaded,
    cfg: dict[str, Any],
    units: Sequence[Triad],
    out: Path,
    plan: dict[str, Any],
    log: Callable[[str], None] = print,
    resume: bool = False,
) -> dict[str, Any]:
    prompt_id = e2.cfg_prompt_id(cfg)
    max_new = int(cfg.get("max_new_tokens", 8))
    windows = knockout_windows(loaded.n_layers)
    for i, triad in enumerate(units):
        uid = e2.make_unit_id(triad.triad_id, triad.operator)
        if resume and unit_is_written(out, uid):
            log(f"knockout {i + 1}/{len(units)} units (resume skip {uid})")
            continue
        rows: list[dict[str, Any]] = []
        ids, pos = e2.program_positions(loaded.tok, triad.recipient.program, prompt_id=prompt_id)
        sets = token_sets_for(loaded.tok, triad, prompt_id)
        values = rival_values(triad)
        clean = score_prompt(loaded, ids, values, max_new)
        rows.append(_knock_row(triad, uid, "clean", -1, -1, clean, clean, 0))
        jobs: list[tuple[str, int, list[int]]] = [(name, 0, sets[name]) for name in TOKEN_SETS]
        if plan.get("match_each_set", True):
            for name in TOKEN_SETS:
                for seed in range(RANDOM_SEEDS):
                    forbidden = list(sets[name]) + [int(pos["pos_pre_answer"])]
                    jobs.append((
                        f"random:{name}",
                        seed,
                        random_same_size(len(ids), len(sets[name]), forbidden, seed + 17 * i),
                    ))
        else:
            for seed in range(RANDOM_SEEDS):
                forbidden = list(sets["update"]) + [int(pos["pos_pre_answer"])]
                jobs.append((
                    "random",
                    seed,
                    random_same_size(len(ids), len(sets["update"]), forbidden, seed + 17 * i),
                ))
        query = int(pos["pos_pre_answer"])
        for start in windows:
            layers = window_layers(start, loaded.n_layers)
            for name, seed, keys in jobs:
                if not keys:
                    continue
                with attention_knockout(loaded, layers, query, keys):
                    got = score_prompt(loaded, ids, values, max_new)
                rows.append(_knock_row(triad, uid, name, start, seed, got, clean, len(keys)))
        write_unit_rows(out, uid, rows)
        log(f"knockout {i + 1}/{len(units)} units")
    frame = assemble_unit_rows(out, units)
    frame.to_parquet(out / "rows.parquet")
    cells = summarize_cells(
        frame[frame["token_set"] != "clean"],
        ["token_set", "window", "seed"],
        ["accuracy_drop", "switch_stale", "margin_change"],
        seed=int(cfg.get("seed", 0)),
    )
    cells.to_parquet(out / "cells.parquet")
    write_summary(
        out / "summary.md",
        "E2 attention knockout (exploratory)",
        cells,
        [
            f"units: {len(units)}",
            f"families: {frame['family_id'].nunique() if len(frame) else 0}",
            f"grid: {'each token set' if plan.get('match_each_set', True) else 'update-line size'} random controls",
            "effect: accuracy_drop vs the clean recipient run",
        ],
        "accuracy_drop",
    )
    return {"n_units": len(units), "n_rows": len(frame), "n_cells": len(cells), "n_families": int(frame["family_id"].nunique())}


def _nec_row(triad, uid, layer, position, kind, replacement, got, clean) -> dict[str, Any]:
    return {
        "unit_id": uid,
        "family_id": triad.family_id,
        "layer": int(layer),
        "position": position,
        "kind": kind,
        "replacement": replacement,
        "margin": got["margin"],
        "clean_margin": clean["margin"],
        "margin_drop": clean["margin"] - got["margin"],
        "correct": bool(got["correct"]),
        "accuracy": float(bool(got["correct"])),
        "accuracy_drop": float(clean["correct"]) - float(got["correct"]),
        "switch_stale": float(bool(got["switch_stale"])),
        "gen_value": got["gen_value"],
    }


def _patch_and_score(
    loaded, ids, values, max_new, site, layer, positions, replacement, rows, triad, uid, pname, replacement_name, clean,
) -> None:
    import torch

    from rc.run import hooks

    tensor = replacement if torch.is_tensor(replacement) else torch.as_tensor(replacement)
    if site == "resid":
        ctx = hooks.patch_resid(loaded, layer, positions, tensor)
    else:
        ctx = hooks.patch_component(loaded, layer, site, positions, tensor)
    with ctx:
        got = score_prompt(loaded, ids, values, max_new)
    rows.append(_nec_row(triad, uid, layer, pname, site, replacement_name, got, clean))


def _align_donor(donor_vec, n_positions: int):
    if donor_vec is None or n_positions <= 0 or donor_vec.shape[0] == 0:
        return None
    if int(donor_vec.shape[0]) == n_positions:
        return donor_vec
    idx = [min(i, int(donor_vec.shape[0]) - 1) for i in range(n_positions)]
    return donor_vec[idx]


def _mean_others(cache: list[dict[str, Any]], i: int, site: str, pname: str, layer: int, length: int):
    import torch

    same = []
    relative: list[list[Any]] = [[] for _ in range(length)]
    for j, other in enumerate(cache):
        if j == i:
            continue
        packed = other["rec"].get((site, pname))
        if packed is None:
            continue
        vec = packed[1].get(layer)
        if vec is None or vec.shape[0] == 0:
            continue
        if int(vec.shape[0]) == length:
            same.append(vec.float())
        for k in range(length):
            if k < int(vec.shape[0]):
                relative[k].append(vec[k].float())
    if same:
        return torch.stack(same).mean(dim=0)
    if length and all(relative[k] for k in range(length)):
        return torch.stack([torch.stack(relative[k]).mean(dim=0) for k in range(length)])
    return None


def run_necessity(
    loaded,
    cfg: dict[str, Any],
    units: Sequence[Triad],
    out: Path,
    plan: dict[str, Any],
    log: Callable[[str], None] = print,
    resume: bool = False,
) -> dict[str, Any]:
    from rc.run import hooks

    prompt_id = e2.cfg_prompt_id(cfg)
    max_new = int(cfg.get("max_new_tokens", 8))
    prepared = []
    for triad in units:
        ids, pos = e2.program_positions(loaded.tok, triad.recipient.program, prompt_id=prompt_id)
        sets = token_sets_for(loaded.tok, triad, prompt_id)
        spans = {"update_span": sets["update"], "read_span": sets["read"]}
        prepared.append((triad, ids, pos, spans, rival_values(triad)))

    layers = list(range(loaded.n_layers))
    cache: list[dict[str, Any]] = []
    for triad, ids, pos, spans, values in prepared:
        donor = triad.donors[VALUE_DONOR]
        donor_ids, donor_pos = e2.program_positions(loaded.tok, donor.program, prompt_id=prompt_id)
        donor_sets = token_sets_for(loaded.tok, triad.model_copy(update={"recipient": donor}), prompt_id)
        donor_spans = {"update_span": donor_sets["update"], "read_span": donor_sets["read"]}
        entry: dict[str, Any] = {"rec": {}, "donor": {}}
        for site, positions_needed in (
            ("resid", NECESSITY_POSITIONS),
            ("attn", ("pos_pre_answer",)),
            ("mlp", ("pos_pre_answer",)),
        ):
            rec_needed: list[int] = []
            don_needed: list[int] = []
            rec_map: dict[str, list[int]] = {}
            don_map: dict[str, list[int]] = {}
            for pname in positions_needed:
                rec_pos = _positions_for(pname, pos, spans)
                don_pos = _positions_for(pname, donor_pos, donor_spans)
                rec_map[pname] = rec_pos
                don_map[pname] = don_pos
                rec_needed.extend(rec_pos)
                don_needed.extend(don_pos)
            if rec_needed:
                uniq = sorted(set(rec_needed))
                packed = capture_site(loaded, ids, layers, uniq, site)
                index = {p: k for k, p in enumerate(uniq)}
                for pname, rec_pos in rec_map.items():
                    if not rec_pos:
                        continue
                    sliced = {layer: packed[layer][[index[p] for p in rec_pos]] for layer in layers}
                    entry["rec"][(site, pname)] = (rec_pos, sliced)
            if don_needed:
                uniq_d = sorted(set(don_needed))
                packed_d = capture_site(loaded, donor_ids, layers, uniq_d, site)
                index_d = {p: k for k, p in enumerate(uniq_d)}
                for pname, don_pos in don_map.items():
                    if not don_pos:
                        continue
                    entry["donor"][(site, pname)] = {
                        layer: packed_d[layer][[index_d[p] for p in don_pos]] for layer in layers
                    }
        cache.append(entry)

    random_all = plan.get("random_control", "all") == "all"
    for i, ((triad, ids, pos, spans, values), entry) in enumerate(zip(prepared, cache, strict=True)):
        uid = e2.make_unit_id(triad.triad_id, triad.operator)
        if resume and unit_is_written(out, uid):
            log(f"necessity {i + 1}/{len(units)} units (resume skip {uid})")
            continue
        rows: list[dict[str, Any]] = []
        clean = score_prompt(loaded, ids, values, max_new)
        rows.append(_nec_row(triad, uid, -1, "clean", "resid", "clean", clean, clean))
        sham_pos = [int(pos["pos_pre_answer"])]
        with hooks.sham(loaded, "resid", 0, sham_pos):
            sham = score_prompt(loaded, ids, values, max_new)
        rows.append(_nec_row(triad, uid, 0, "pos_pre_answer", "resid", "sham", sham, clean))

        sites: list[tuple[int, str, str]] = []
        for layer in layers:
            for pname in NECESSITY_POSITIONS:
                sites.append((layer, pname, "resid"))
            sites.append((layer, "pos_pre_answer", "attn"))
            sites.append((layer, "pos_pre_answer", "mlp"))

        for layer, pname, site in sites:
            packed = entry["rec"].get((site, pname))
            if packed is None:
                continue
            positions, captured = packed
            mean = _mean_others(cache, i, site, pname, layer, len(positions))
            if mean is not None:
                _patch_and_score(
                    loaded, ids, values, max_new, site, layer, positions, mean,
                    rows, triad, uid, pname, "mean", clean,
                )
            donor_cap = entry["donor"].get((site, pname))
            if donor_cap is not None and layer in donor_cap:
                aligned = _align_donor(donor_cap[layer], len(positions))
                if aligned is not None:
                    _patch_and_score(
                        loaded, ids, values, max_new, site, layer, positions, aligned,
                        rows, triad, uid, pname, "donor", clean,
                    )
            do_random = random_all or (pname == "pos_pre_answer" and site == "resid")
            if do_random and mean is not None:
                span = random_span(len(ids), len(positions), positions, seed=i + layer)
                if span and len(span) == len(positions):
                    source = mean if mean.shape[0] == len(span) else captured[layer]
                    _patch_and_score(
                        loaded, ids, values, max_new, site, layer, span, source,
                        rows, triad, uid, pname, "random_position", clean,
                    )
        write_unit_rows(out, uid, rows)
        log(f"necessity {i + 1}/{len(units)} units")

    frame = assemble_unit_rows(out, units)
    frame.to_parquet(out / "rows.parquet")
    cells = summarize_cells(
        frame[frame["replacement"] != "clean"],
        ["layer", "position", "kind", "replacement"],
        ["margin_drop", "accuracy_drop", "switch_stale"],
        seed=int(cfg.get("seed", 0)),
    )
    cells.to_parquet(out / "cells.parquet")
    write_summary(
        out / "summary.md",
        "E2 necessity / noising (exploratory)",
        cells,
        [
            f"units: {len(units)}",
            f"families: {frame['family_id'].nunique() if len(frame) else 0}",
            f"random-position control: {plan.get('random_control', 'all')}",
            f"value donor: {VALUE_DONOR}",
            "effect: margin_drop vs the clean recipient run",
        ],
        "margin_drop",
    )
    return {"n_units": len(units), "n_rows": len(frame), "n_cells": len(cells), "n_families": int(frame["family_id"].nunique())}


def units_path_for(cfg: dict[str, Any], units_path: Path | None, run_dir: Path) -> Path:
    if units_path is not None:
        return Path(units_path)
    manifest = Path(run_dir) / "manifest.json"
    if manifest.is_file():
        recorded = (json.loads(manifest.read_text(encoding="utf-8")).get("config") or {}).get("dev_units")
        if recorded and e2.resolve_units_path(recorded).is_file():
            return Path(recorded)
    return Path(cfg["dev_units"])


def _load_units(cfg: dict[str, Any], units_path: Path | None, run_dir: Path) -> list[Triad]:
    path = e2.resolve_units_path(units_path_for(cfg, units_path, run_dir))
    if not path.is_file():
        raise FileNotFoundError(f"units file not found: {path}")
    units = e2.read_triads(path)
    return select_kept_units(units, run_dir)


def _require_pin(cfg: dict[str, Any]) -> None:
    from rc.run.model import load_cfg

    model_cfg = load_cfg(cfg["model"])
    if str(model_cfg.revision) != PINNED_REVISION:
        raise ValueError(f"model revision {model_cfg.revision} is not the pinned Qwen3-4B revision")
    if e2.cfg_prompt_id(cfg) != "P1b":
        raise ValueError("E2 flow runs use prompt P1b")


def run_stage(
    stage: str,
    config: Path,
    out: Path,
    from_run: Path,
    units_path: Path | None,
    dry_run: bool,
    device: str | None,
    full_grid: bool = False,
    echo: Callable[[str], None] = print,
    resume: bool = False,
) -> None:
    cfg = e2.merge_config(yaml.safe_load(Path(config).read_text(encoding="utf-8")) or {})
    if device:
        cfg["device"] = device
    _require_pin(cfg)
    n_layers = e2._model_layers(cfg)
    n_units = DEFAULT_KEPT
    if Path(from_run).is_dir():
        try:
            ids = kept_ids_from_run(Path(from_run))
            if ids:
                n_units = len(ids)
        except FileNotFoundError:
            pass
    plan = choose_grids(n_units, n_layers, full_grid=full_grid)
    if dry_run:
        for line in format_dry_run(n_units, n_layers, full_grid=full_grid):
            echo(line)
        return
    if not Path(from_run).is_dir():
        raise FileNotFoundError(f"from-run not found: {from_run}")
    t0 = time.time()
    stage_cfg = {**cfg, "stage": stage, "from_run": str(from_run), "exploratory": True, "grid": {
        "match_each_set": plan["match_each_set"],
        "random_control": plan["random_control"],
        "hours": plan["hours"],
        "over_budget": plan["over_budget"],
        "full_grid": plan["full_grid"],
    }}
    manifest_path = Path(out) / MANIFEST_NAME
    if resume and manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("config_sha256") != config_hash(stage_cfg):
            raise ValueError("resume refused: config hash differs from the existing manifest")
        manifest = manifest_path
    else:
        manifest = write_manifest(out, stage_cfg)
    kept = _load_units(cfg, units_path, Path(from_run))
    if kept and n_units != len(kept):
        echo(f"kept units: {len(kept)} (from-run rows)")
    loaded = e2.load_model(cfg)
    if stage == "knockout":
        summary = run_knockout(loaded, cfg, kept, out, plan, log=echo, resume=resume)
    else:
        summary = run_necessity(loaded, cfg, kept, out, plan, log=echo, resume=resume)
    (out / "summary.json").write_text(
        json.dumps({
            **summary,
            "grid": plan["knockout_grid"],
            "necessity_grid": plan["necessity_grid"],
            "estimated_hours": plan["hours"],
            "over_budget": plan["over_budget"],
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    gpu = str(cfg.get("device", "cpu")) in ("gpu", "cuda")
    finish_manifest(
        manifest,
        gpu_seconds=time.time() - t0 if gpu else 0.0,
        rupees_per_gpu_hour=float(cfg["cost"]["rupees_per_gpu_hour"]),
    )
    echo(f"wrote {e2.write_sums(out)}")


def register(app: typer.Typer) -> None:
    @app.command("knockout")
    def knockout_cmd(
        config: Annotated[Path, typer.Option("--config", exists=True, dir_okay=False)],
        out: Annotated[Path, typer.Option("--out", file_okay=False)],
        from_run: Annotated[Path, typer.Option("--from-run", help="Localize run whose kept units are reused.")]
        = DEFAULT_FROM_RUN,
        units: Annotated[Path | None, typer.Option("--units", help="Dev units file (default: the localize manifest).")] = None,
        dry_run: Annotated[bool, typer.Option("--dry-run", help="Print the cost estimate and exit.")] = False,
        device: Annotated[str | None, typer.Option("--device", help="Override config device.")] = None,
        full_grid: Annotated[bool, typer.Option("--full-grid", help="Run the full requested grid.")] = False,
        resume: Annotated[bool, typer.Option("--resume", help="Skip units already written under --out.")] = False,
    ) -> None:
        """Attention knockout from pos_pre_answer to named token sets."""
        try:
            run_stage("knockout", config, out, from_run, units, dry_run, device, full_grid, echo=typer.echo, resume=resume)
        except (FileNotFoundError, ValueError, RuntimeError, DirtyTreeError) as exc:
            typer.echo(f"refused: {exc}", err=True)
            raise typer.Exit(code=1) from None

    @app.command("necessity")
    def necessity_cmd(
        config: Annotated[Path, typer.Option("--config", exists=True, dir_okay=False)],
        out: Annotated[Path, typer.Option("--out", file_okay=False)],
        from_run: Annotated[Path, typer.Option("--from-run", help="Localize run whose kept units are reused.")]
        = DEFAULT_FROM_RUN,
        units: Annotated[Path | None, typer.Option("--units", help="Dev units file (default: the localize manifest).")] = None,
        dry_run: Annotated[bool, typer.Option("--dry-run", help="Print the cost estimate and exit.")] = False,
        device: Annotated[str | None, typer.Option("--device", help="Override config device.")] = None,
        full_grid: Annotated[bool, typer.Option("--full-grid", help="Run the full requested grid.")] = False,
        resume: Annotated[bool, typer.Option("--resume", help="Skip units already written under --out.")] = False,
    ) -> None:
        """Necessity noising at residual sites and at attention/MLP on pos_pre_answer."""
        try:
            run_stage(
                "necessity", config, out, from_run, units, dry_run, device, full_grid,
                echo=typer.echo, resume=resume,
            )
        except (FileNotFoundError, ValueError, RuntimeError, DirtyTreeError) as exc:
            typer.echo(f"refused: {exc}", err=True)
            raise typer.Exit(code=1) from None
