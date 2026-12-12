"""E0 v3 minimal pairs for whether one assignment executes (level family ``exec_status``).

Each pair is two programs that contain the same assignment ``<query_expr> = <v>``. The LIVE program
executes that line. The DEAD program does not. The only intended difference is the control that
gates the line. Tiers:

* T0 ``if True:`` / ``if False:``
* T1 ``if 1:`` / ``if 0:``
* T2 ``if n > 0:`` / ``if n < 0:`` with the same positive ``n`` set earlier
* T3 a flag set earlier to ``True`` / ``False``
* T4 the assignment before ``return`` inside a helper / after ``return``
* T5 the helper is called / the helper is never called

The oracle label is the line trace, not the source pattern: LIVE must execute the assignment line
and print ``v``; DEAD must not execute it and must print the baseline. ``cell.start`` is a schema
placeholder when the baseline is 0 (Tier-2 start begins at 1). The values that matter are ``v3["v"]``
and ``v3["baseline"]``.

A no-assignment twin drops the whole guard block (condition, assignment, helper) and keeps the rest;
its oracle answer is whatever execution prints.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rc.gen.align import encode_program
from rc.gen.names import group, n_slots
from rc.gen.schema import FactorCell, Item, Program, family_id_of, item_id_of
from rc.gen.splits import write_split_file, zstd_jsonl
from rc.run.prompts import PROMPT_ID_P1B

TIERS: tuple[tuple[str, str], ...] = (
    ("T0", "true_false"),
    ("T1", "one_zero"),
    ("T2", "n_compare"),
    ("T3", "flag"),
    ("T4", "return_order"),
    ("T5", "helper_call"),
)
TIER_IDS = tuple(tier for tier, _slug in TIERS)
EARLY_TIERS = ("T0", "T1", "T2", "T3")
# Lines that belong to the gated assignment and are removed for the no-assignment twin.
# Do not include host ``update``: in embedded v3 that tag is the real program update, not the probe.
GUARD_TAGS = frozenset({"condition", "assign", "n", "flag", "def", "global", "gate", "call"})
# T4 swaps two lines, so index-aligned counts differ even when the token total matches.
SWAP_TIERS = frozenset({"T4"})
DEFAULT_N_PER_TIER = 80
# Pairs per factorial cell for a 95% CI half-width of about 0.08 on a Bernoulli dead-follow rate
# (worst case p = 0.5; normal approx n = ceil((1.96 / (2 * 0.08))^2)).
DEAD_FOLLOW_PAIRS_PER_CELL = math.ceil((1.96 / (2 * 0.08)) ** 2)
PROMPT_ID = PROMPT_ID_P1B
COUNT_MODEL = Path(__file__).resolve().parents[2] / "configs" / "models" / "qwen3-4b.yaml"


def pairs_for_dead_follow_ci(half_width: float = 0.08, z: float = 1.96) -> int:
    """Pairs per cell for a CI half-width on dead-follow at worst-case p = 0.5."""
    if half_width <= 0 or z <= 0:
        raise ValueError("half_width and z must be positive")
    return int(math.ceil((z / (2 * half_width)) ** 2))


def resolve_tiers(cfg: dict[str, Any] | None = None) -> tuple[str, ...]:
    """Tier ids from a generator config, or the full T0-T5 list."""
    raw = (cfg or {}).get("tiers")
    if not raw:
        return TIER_IDS
    out = tuple(str(t) for t in raw)
    unknown = [t for t in out if t not in TIER_IDS]
    if unknown:
        raise ValueError(f"unknown tiers {unknown}; known {list(TIER_IDS)}")
    return out


class ExecStatusError(RuntimeError):
    """A pair did not match its execution label."""


@dataclass
class ExecStatusResult:
    records: list[dict[str, Any]]
    files: dict[str, Path]
    report: list[str]
    token_report: dict[str, Any]
    twins: list[dict[str, Any]] | None = None


def tier_template(tier: str) -> str:
    slug = dict(TIERS)[tier]
    return f"E0.exec_{slug}"


def _join(lines: Sequence[str]) -> str:
    return "\n".join(lines) + "\n"


def build_source(
    tier: str,
    query: str,
    baseline: int,
    value: int,
    *,
    live: bool,
    n_set: int,
) -> tuple[list[str], dict[str, int]]:
    """Source lines and 1-based tags. ``assign`` and ``update`` name the ``query = value`` line."""
    assign = f"    {query} = {value}"
    init = f"{query} = {baseline}"
    printed = f"print({query})"
    if tier == "T0":
        lines = [init, "if True:" if live else "if False:", assign, printed]
        tags = {"init": 1, "condition": 2, "assign": 3, "update": 3, "read": 4}
    elif tier == "T1":
        lines = [init, "if 1:" if live else "if 0:", assign, printed]
        tags = {"init": 1, "condition": 2, "assign": 3, "update": 3, "read": 4}
    elif tier == "T2":
        op = ">" if live else "<"
        lines = [f"n = {n_set}", init, f"if n {op} 0:", assign, printed]
        tags = {"n": 1, "init": 2, "condition": 3, "assign": 4, "update": 4, "read": 5}
    elif tier == "T3":
        lines = [f"flag = {'True' if live else 'False'}", init, "if flag:", assign, printed]
        tags = {"condition": 1, "init": 2, "gate": 3, "assign": 4, "update": 4, "read": 5}
    elif tier == "T4":
        head = [init, "def _h():", f"    global {query}"]
        if live:
            body = [assign, "    return None"]
            tags = {"init": 1, "def": 2, "global": 3, "assign": 4, "update": 4, "condition": 5, "call": 6, "read": 7}
        else:
            body = ["    return None", assign]
            tags = {"init": 1, "def": 2, "global": 3, "condition": 4, "assign": 5, "update": 5, "call": 6, "read": 7}
        lines = [*head, *body, "_h()", printed]
    elif tier == "T5":
        call = "_h()" if live else "pass"
        lines = [init, "def _h():", f"    global {query}", assign, call, printed]
        tags = {"init": 1, "def": 2, "global": 3, "assign": 4, "update": 4, "condition": 5, "read": 6}
    else:
        raise ValueError(f"unknown tier {tier!r}")
    return lines, tags


def execute(source: str) -> tuple[set[int], int]:
    """Run ``source`` under a line tracer. Returns executed line numbers and the printed integer."""
    import io
    import sys

    hit: set[int] = set()

    def tracer(frame, event, arg):  # noqa: ANN001
        if event == "line" and frame.f_code.co_filename == "<exec_status>":
            hit.add(frame.f_lineno)
        return tracer

    buf = io.StringIO()
    code = compile(source, "<exec_status>", "exec")
    old_out, old_trace = sys.stdout, sys.gettrace()
    sys.stdout = buf
    sys.settrace(tracer)
    try:
        exec(code, {"__name__": "__main__"})  # noqa: S102  oracle executes the generated program
    finally:
        sys.settrace(old_trace)
        sys.stdout = old_out
    text = buf.getvalue().strip()
    if not text or not text.lstrip("-").isdigit():
        raise ExecStatusError(f"program did not print an integer: {text!r}")
    return hit, int(text)


def label_execution(source: str, assign_line: int, *, live: bool, value: int, baseline: int) -> bool:
    """True when the trace and the printed integer match the LIVE or DEAD label."""
    hit, printed = execute(source)
    ran = assign_line in hit
    if live:
        return ran and printed == int(value)
    return (not ran) and printed == int(baseline)


def measure_tokens(tok: Any, program: Program, prompt_id: str = PROMPT_ID) -> dict[str, Any] | None:
    """Total prompt tokens and per-line counts, or None when tokenization fails."""
    try:
        enc = encode_program(tok, program, prompt_id=prompt_id)
    except Exception:
        return None
    return {"total": len(enc.ids), "lines": list(enc.line_counts)}


def line_token_indices(tok: Any, program: Program, line: int, prompt_id: str = PROMPT_ID) -> list[int]:
    """Absolute token indices whose first character lies on 1-based ``line``."""
    from rc.run.prompts import render

    prompt = render(tok, program.text, prompt_id=prompt_id)
    start = prompt.find(program.text)
    if start < 0:
        raise ExecStatusError("program text is not in the rendered prompt")
    enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    lines = program.text.splitlines()
    if not 1 <= int(line) <= len(lines):
        raise ExecStatusError(f"line {line} outside 1..{len(lines)}")
    cursor = start
    starts: list[int] = []
    for src in lines:
        starts.append(cursor)
        cursor += len(src) + 1
    lo = starts[line - 1]
    hi = lo + len(lines[line - 1])
    return [i for i, (a, _b) in enumerate(enc["offset_mapping"]) if lo <= int(a) < hi]


def _program(lines: Sequence[str], tags: dict[str, int], query: str, answer: int) -> Program:
    return Program(text=_join(lines), lines=dict(tags), query_expr=query, answer=answer)


def strip_guard_block(
    lines: Sequence[str],
    tags: dict[str, int],
) -> tuple[list[str], dict[str, int]]:
    """Drop every guard-tagged line. Remaining lines keep relative order; tags are remapped 1-based."""
    remove = {int(tags[name]) for name in GUARD_TAGS if name in tags}
    kept = [(i + 1, line) for i, line in enumerate(lines) if (i + 1) not in remove]
    if not kept:
        raise ExecStatusError("strip_guard_block left no lines")
    new_lines = [line for _num, line in kept]
    remap = {old: index for index, (old, _line) in enumerate(kept, start=1)}
    new_tags = {name: remap[num] for name, num in tags.items() if num in remap}
    return new_lines, new_tags


def make_twin_record(
    live: dict[str, Any],
    *,
    commit: str,
    split: str,
) -> dict[str, Any]:
    """No-assignment twin of a LIVE row: same host, guard block removed, oracle by execution."""
    from rc.gen.schema import FactorCell, Item

    item = live["item"]
    program = item["program"]
    lines = str(program["text"]).splitlines()
    tags = {str(k): int(v) for k, v in dict(program["lines"]).items()}
    twin_lines, twin_tags = strip_guard_block(lines, tags)
    source = _join(twin_lines)
    _hit, printed = execute(source)
    baseline = int(live["v3"]["baseline"])
    value = int(live["v3"]["v"])
    if printed != baseline:
        raise ExecStatusError(f"twin printed {printed}, expected baseline {baseline}")
    cell = FactorCell.model_validate(item["cell"])
    query = str(live["v3"]["query_expr"])
    twin_program = _program(twin_lines, twin_tags, query, printed)
    meta = {
        **{k: v for k, v in live["v3"].items() if k not in {
            "role", "executed", "printed", "token_total_live", "token_total_dead",
            "token_lines_live", "token_lines_dead", "token_total_match", "token_line_match",
            "token_role_match",
        }},
        "role": "twin",
        "printed": int(printed),
        "executed": False,
        "twin_of": str(live["pair_id"]),
    }
    row = _finish(
        cell, twin_program, split, commit, meta=meta,
        pair_id=str(live["pair_id"]), role="twin",
    )
    # Distinct item_id from LIVE/DEAD while keeping pair linkage.
    twin_item = Item(
        item_id=hashlib.sha256(f"twin:{live['pair_id']}:{twin_program.text}".encode()).hexdigest()[:16],
        split=split,
        family_id=row["item"]["family_id"],
        cell=cell,
        program=twin_program,
        generator_commit=commit,
    )
    row["item"] = twin_item.model_dump(mode="json")
    row["rivals"] = {"none": int(printed), "assigned": value, "baseline": baseline}
    return row


def _still_valid(
    tier: str,
    live_lines: Sequence[str],
    dead_lines: Sequence[str],
    live_tags: dict[str, int],
    dead_tags: dict[str, int],
    *,
    value: int,
    baseline: int,
) -> bool:
    live_src, dead_src = _join(live_lines), _join(dead_lines)
    try:
        return label_execution(
            live_src, live_tags["assign"], live=True, value=value, baseline=baseline
        ) and label_execution(
            dead_src, dead_tags["assign"], live=False, value=value, baseline=baseline
        )
    except ExecStatusError:
        return False


def equalize_token_counts(
    tok: Any,
    tier: str,
    query: str,
    live_lines: list[str],
    dead_lines: list[str],
    live_tags: dict[str, int],
    dead_tags: dict[str, int],
    *,
    value: int,
    baseline: int,
) -> tuple[list[str], list[str]]:
    """Pad differing lines with trailing spaces until per-line counts match, when that keeps the label.

    T4 is left unchanged: the assignment and the return trade places, so index-aligned counts are
    not the right target. Trailing spaces do not change Python execution.
    """
    if tok is None or tier in SWAP_TIERS:
        return live_lines, dead_lines
    original = ([str(x) for x in live_lines], [str(x) for x in dead_lines])

    def counts(lines: Sequence[str], tags: dict[str, int], answer: int) -> dict[str, Any] | None:
        return measure_tokens(tok, _program(lines, tags, query, answer))

    for _ in range(8):
        left = counts(live_lines, live_tags, value)
        right = counts(dead_lines, dead_tags, baseline)
        if left is None or right is None:
            return original
        if left["total"] == right["total"] and left["lines"] == right["lines"]:
            return live_lines, dead_lines
        changed = False
        for i, (a, b) in enumerate(zip(left["lines"], right["lines"], strict=True)):
            if a == b:
                continue
            if a < b:
                live_lines[i] += " "
            else:
                dead_lines[i] += " "
            changed = True
        if not changed:
            break
        if not _still_valid(tier, live_lines, dead_lines, live_tags, dead_tags, value=value, baseline=baseline):
            return original
    return live_lines, dead_lines


def _cell(
    *,
    tier: str,
    keys: tuple[str, ...],
    baseline: int,
    value: int,
    single_digit: bool,
    distractors: int,
    alias: str,
) -> FactorCell:
    tier_index = TIER_IDS.index(tier)
    start = baseline if 1 <= baseline <= 89 else 1
    inc = value if 1 <= value <= 70 else 1
    return FactorCell(
        family="E0",
        template_id=tier_template(tier),
        start=start,
        target=keys[0],
        inc=inc,
        alias=alias,  # type: ignore[arg-type]
        consumer="FRESH",
        note="none",
        note_value=None,
        dose=0,
        value_form="written",
        distractors=distractors,
        alias_hops=1,
        via_call=False,
        operator="v+c",
        names_pool="dev",
        keys=keys,
        params={
            "tier": tier_index,
            "v": int(value),
            "baseline": int(baseline),
            "single_digit": int(single_digit),
        },
        depth=tier_index,
    )


def _finish(
    cell: FactorCell,
    program: Program,
    split: str,
    commit: str,
    *,
    meta: dict[str, Any],
    pair_id: str,
    role: str,
) -> dict[str, Any]:
    answered = program.model_copy(update={"answer": int(meta["printed"])})
    item = Item(
        item_id=item_id_of(answered.text, cell),
        split=split,
        family_id=family_id_of(cell),
        cell=cell,
        program=answered,
        generator_commit=commit,
    )
    rivals = {"none": int(meta["printed"]), "assigned": int(meta["v"]), "baseline": int(meta["baseline"])}
    return {
        "item": item.model_dump(mode="json"),
        "rivals": rivals,
        "v3": meta,
        "pair_id": pair_id,
        "pair_role": role,
    }


def _draw_values(rng: random.Random, single_digit: bool) -> tuple[int, int]:
    pool = list(range(10)) if single_digit else list(range(10, 90))
    baseline, value = rng.sample(pool, 2)
    return int(baseline), int(value)


def _pair_token_stats(
    tok: Any,
    live: Program,
    dead: Program,
) -> dict[str, Any]:
    left = None if tok is None else measure_tokens(tok, live)
    right = None if tok is None else measure_tokens(tok, dead)
    if left is None or right is None:
        return {
            "token_total_live": None,
            "token_total_dead": None,
            "token_lines_live": None,
            "token_lines_dead": None,
            "token_total_match": None,
            "token_line_match": None,
            "token_role_match": None,
        }
    live_lines = list(left["lines"])
    dead_lines = list(right["lines"])
    role_ok = True
    for tag in ("assign", "condition"):
        li, di = live.lines[tag] - 1, dead.lines[tag] - 1
        if live_lines[li] != dead_lines[di]:
            role_ok = False
    return {
        "token_total_live": int(left["total"]),
        "token_total_dead": int(right["total"]),
        "token_lines_live": live_lines,
        "token_lines_dead": dead_lines,
        "token_total_match": int(left["total"]) == int(right["total"]),
        "token_line_match": live_lines == dead_lines,
        "token_role_match": role_ok,
    }


def try_count_tokenizer() -> tuple[Any, str]:
    """Cached Qwen3-4B tokenizer for live/dead counts. Does not download.

    ``vocab.json`` and ``merges.txt`` on this revision match ``Qwen/Qwen3-4B-Base`` (blob ids
    4783fe10ac3adce15ac8 and 31349551d90c7606f325, checked 2026-12-11). ``tokenizer.json`` itself
    differs, and the base file is not in the local cache, so counts use the cached instruct tokenizer.
    """
    from rc.gen.align import load_tokenizer

    try:
        tok = load_tokenizer(str(COUNT_MODEL), local_only=True)
    except Exception as exc:
        return None, f"unavailable ({type(exc).__name__})"
    return tok, "Qwen/Qwen3-4B@1cfa9a720891 (cached; vocab and merges match Qwen3-4B-Base)"


def generate_exec_status(
    cfg: dict[str, Any] | None = None,
    *,
    out_dir: Path,
    n_per_tier: int = DEFAULT_N_PER_TIER,
    seed: int = 401,
    split: str = "dev",
    commit: str,
    single_digit: bool = False,
    tok: Any = None,
    tokenizer_note: str | None = None,
    write_twins: bool = False,
) -> ExecStatusResult:
    """Write LIVE and DEAD records. ``n_per_tier`` is the number of pairs in each tier."""
    if split == "test":
        raise ValueError("exec-status does not write the sealed test split")
    if n_per_tier < 1:
        raise ValueError("n_per_tier must be positive")
    cfg = cfg or {}
    single = bool(single_digit or cfg.get("single_digit"))
    tiers = resolve_tiers(cfg)
    write_twins = bool(write_twins or cfg.get("write_twins"))
    rng = random.Random(seed)
    slots = n_slots("dev")
    records: list[dict[str, Any]] = []
    twins: list[dict[str, Any]] = []
    seen: set[str] = set()
    for tier in tiers:
        for index in range(n_per_tier):
            slot = index % slots
            distractors = (index // slots) % 4
            alias = "alias" if index % 2 == 0 else "copy"
            keys = group("dev", slot)
            query = keys[0]
            n_set = 4 if single else 12
            built = False
            last_error = "no draw"
            for _draw in range(20):
                baseline, value = _draw_values(rng, single)
                live_lines, live_tags = build_source(tier, query, baseline, value, live=True, n_set=n_set)
                dead_lines, dead_tags = build_source(tier, query, baseline, value, live=False, n_set=n_set)
                if not _still_valid(
                    tier, live_lines, dead_lines, live_tags, dead_tags, value=value, baseline=baseline
                ):
                    last_error = "oracle rejected the unpadded pair"
                    continue
                live_lines, dead_lines = equalize_token_counts(
                    tok, tier, query, live_lines, dead_lines, live_tags, dead_tags,
                    value=value, baseline=baseline,
                )
                if not _still_valid(
                    tier, live_lines, dead_lines, live_tags, dead_tags, value=value, baseline=baseline
                ):
                    last_error = "oracle rejected the padded pair"
                    continue
                cell = _cell(
                    tier=tier, keys=keys, baseline=baseline, value=value, single_digit=single,
                    distractors=distractors, alias=alias,
                )
                pair_id = f"es-{tier}-{index:04d}-{seed}"
                stats_live = _program(live_lines, live_tags, query, value)
                stats_dead = _program(dead_lines, dead_tags, query, baseline)
                stats = _pair_token_stats(tok, stats_live, stats_dead)
                rows = []
                ok = True
                for role, lines, tags, printed, executed in (
                    ("live", live_lines, live_tags, value, True),
                    ("dead", dead_lines, dead_tags, baseline, False),
                ):
                    program = _program(lines, tags, query, printed)
                    meta = {
                        "generator": "exec_status",
                        "set": "exec_status_short",
                        "tier": tier,
                        "tier_name": tier_template(tier),
                        "role": role,
                        "v": int(value),
                        "baseline": int(baseline),
                        "printed": int(printed),
                        "executed": bool(executed),
                        "single_digit": bool(single),
                        "query_expr": query,
                        "pair_id": pair_id,
                        "n_set": int(n_set),
                        **stats,
                    }
                    row = _finish(cell, program, split, commit, meta=meta, pair_id=pair_id, role=role)
                    if row["item"]["item_id"] in seen:
                        ok = False
                        last_error = "duplicate item_id"
                        break
                    rows.append(row)
                if not ok:
                    continue
                twin = None
                if write_twins:
                    twin = make_twin_record(rows[0], commit=commit, split=split)
                    if twin["item"]["item_id"] in seen or twin["item"]["item_id"] in {
                        r["item"]["item_id"] for r in rows
                    }:
                        last_error = "duplicate twin item_id"
                        continue
                for row in rows:
                    seen.add(row["item"]["item_id"])
                records.extend(rows)
                if twin is not None:
                    seen.add(twin["item"]["item_id"])
                    twins.append(twin)
                built = True
                break
            if not built:
                raise ExecStatusError(f"{tier} pair {index}: {last_error}")
    token_report = token_match_report(records, tokenizer_note or ("none" if tok is None else "provided"))
    report = build_report(records, token_report)
    if write_twins:
        report = [*report, f"no-assignment twins: {len(twins)}"]
    files: dict[str, Path] = {}
    files["items"] = write_split_file(split, out_dir, "items.jsonl.zst", zstd_jsonl(records))
    if write_twins:
        files["twins"] = write_split_file(split, out_dir, "twins.jsonl.zst", zstd_jsonl(twins))
    report_bytes = ("\n".join(report) + "\n").encode("utf-8")
    files["report"] = write_split_file(split, out_dir, "dry_run_report.txt", report_bytes)
    files["token_match"] = write_split_file(
        split, out_dir, "token_match.json",
        (json.dumps(token_report, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    return ExecStatusResult(records, files, report, token_report, twins=twins or None)


def token_match_report(records: Sequence[dict[str, Any]], tokenizer_note: str) -> dict[str, Any]:
    """Per-tier live/dead token agreement. A mismatch is a pair whose total or role span differs."""
    by_pair: dict[str, dict[str, Any]] = {}
    for row in records:
        by_pair.setdefault(str(row["pair_id"]), row["v3"])
    by_tier: dict[str, Any] = {}
    mismatches: list[dict[str, Any]] = []
    line_index_only: list[dict[str, Any]] = []
    tiers = _tiers_in(records) or TIER_IDS
    for tier in tiers:
        members = [meta for meta in by_pair.values() if meta["tier"] == tier]
        total_ok = line_ok = role_ok = known = 0
        for meta in members:
            if meta.get("token_total_match") is None:
                continue
            known += 1
            total_ok += int(bool(meta["token_total_match"]))
            line_ok += int(bool(meta["token_line_match"]))
            role_ok += int(bool(meta["token_role_match"]))
            row = {
                "pair_id": meta["pair_id"],
                "tier": tier,
                "total_live": meta.get("token_total_live"),
                "total_dead": meta.get("token_total_dead"),
                "lines_live": meta.get("token_lines_live"),
                "lines_dead": meta.get("token_lines_dead"),
                "total_match": meta.get("token_total_match"),
                "line_match": meta.get("token_line_match"),
                "role_match": meta.get("token_role_match"),
            }
            if not (meta["token_total_match"] and meta["token_role_match"]):
                mismatches.append(row)
            elif not meta["token_line_match"]:
                line_index_only.append(row)
        by_tier[tier] = {
            "n_pairs": len(members),
            "n_measured": known,
            "total_match": total_ok,
            "line_match": line_ok,
            "role_match": role_ok,
        }
    measured = [m for m in by_pair.values() if m.get("token_total_live") is not None]
    mean_tokens = None
    if measured:
        mean_tokens = sum(int(m["token_total_live"]) for m in measured) / len(measured)
    return {
        "tokenizer": tokenizer_note,
        "n_pairs": len(by_pair),
        "mean_prompt_tokens_live": mean_tokens,
        "by_tier": by_tier,
        "n_token_mismatches": len(mismatches),
        "mismatches": mismatches,
        "n_line_index_only": len(line_index_only),
        "line_index_only": line_index_only[:12],
    }


def _tiers_in(records: Sequence[dict[str, Any]]) -> tuple[str, ...]:
    seen: list[str] = []
    for row in records:
        tier = str(row["v3"]["tier"])
        if tier not in seen:
            seen.append(tier)
    known = [t for t in TIER_IDS if t in seen]
    extra = [t for t in seen if t not in TIER_IDS]
    return tuple([*known, *extra])


def cell_table(records: Sequence[dict[str, Any]]) -> list[str]:
    counts: Counter[tuple[str, str]] = Counter()
    families: dict[tuple[str, str], set[str]] = {}
    executed: Counter[tuple[str, str]] = Counter()
    for row in records:
        meta = row["v3"]
        key = (str(meta["tier"]), str(meta["role"]))
        counts[key] += 1
        families.setdefault(key, set()).add(str(row["item"]["family_id"]))
        if meta["executed"]:
            executed[key] += 1
    lines = [
        "cell counts (tier x role). executed is the oracle trace, not the source pattern.",
        f"{'tier':<8} {'role':<6} {'n':>6} {'families':>10} {'executed':>10}",
    ]
    for tier in _tiers_in(records):
        for role in ("live", "dead", "twin"):
            key = (tier, role)
            n = counts[key]
            if n == 0 and role == "twin":
                continue
            fam = len(families.get(key, ()))
            rate = (executed[key] / n) if n else 0.0
            lines.append(f"{tier:<8} {role:<6} {n:6d} {fam:10d} {rate:10.3f}")
    return lines


def rendered_examples(records: Sequence[dict[str, Any]], per_tier: int = 3) -> list[str]:
    lines = [f"rendered examples ({per_tier} pairs per tier)"]
    by_pair: dict[str, dict[str, dict[str, Any]]] = {}
    order: dict[str, list[str]] = {}
    for row in records:
        tier = str(row["v3"]["tier"])
        pid = str(row["pair_id"])
        order.setdefault(tier, [])
        if pid not in by_pair:
            order[tier].append(pid)
        by_pair.setdefault(pid, {})[str(row["pair_role"])] = row
    for tier in _tiers_in(records):
        lines.append(f"tier {tier}")
        shown = 0
        for pid in order.get(tier, ()):
            if shown >= per_tier:
                break
            pair = by_pair[pid]
            if "live" not in pair or "dead" not in pair:
                continue
            live, dead = pair["live"], pair["dead"]
            lines.append(
                f"  pair {pid} v={live['v3']['v']} baseline={live['v3']['baseline']} "
                f"query={live['v3']['query_expr']}"
            )
            lines.append("  LIVE")
            lines.extend(f"    {src}" for src in str(live["item"]["program"]["text"]).splitlines())
            lines.append("  DEAD")
            lines.extend(f"    {src}" for src in str(dead["item"]["program"]["text"]).splitlines())
            shown += 1
        if shown == 0:
            lines.append("  (none)")
    return lines


def build_report(
    records: Sequence[dict[str, Any]],
    token_report: dict[str, Any],
    *,
    title: str = "exec_status",
    examples_per_tier: int = 3,
) -> list[str]:
    lines = [
        f"{title} CPU dry run: {len(records)} items ({token_report['n_pairs']} pairs)",
        "cost: Rs 0 (CPU only, no GPU, no API)",
        *cell_table(records),
        f"tokenizer: {token_report['tokenizer']}",
    ]
    mean = token_report.get("mean_prompt_tokens_live")
    if mean is None:
        lines.append("token match: not measured (no tokenizer)")
    else:
        lines.append(f"mean LIVE prompt tokens: {mean:.1f}")
        lines.append(
            f"{'tier':<6} {'pairs':>6} {'measured':>10} {'total_match':>12} "
            f"{'line_match':>11} {'role_match':>11}"
        )
        for tier, row in token_report["by_tier"].items():
            lines.append(
                f"{tier:<6} {row['n_pairs']:6d} {row['n_measured']:10d} {row['total_match']:12d} "
                f"{row['line_match']:11d} {row['role_match']:11d}"
            )
        lines.append(
            f"token-count mismatches (total or role span): {token_report['n_token_mismatches']}"
        )
        for row in token_report["mismatches"][:12]:
            lines.append(
                f"  {row['tier']} {row['pair_id']} total {row['total_live']} vs {row['total_dead']} "
                f"role_match={row['role_match']}"
            )
        lines.append(
            "line-index mismatches with matching totals and role spans "
            f"(T4 swaps the assignment and the return): {token_report['n_line_index_only']}"
        )
    lines.extend(rendered_examples(records, per_tier=examples_per_tier))
    return lines
