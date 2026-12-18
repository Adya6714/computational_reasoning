"""Embed an exec_status LIVE/DEAD assignment inside an E0 v3 program.

The host program is a real R1/R2/R3 item: the same templates, alias chains, helpers and
distractors as ``e0_items_v3``. The tier block is inserted immediately before the read
``v = <query_expr>``, which is the claim the program is about to use. The operator line
is rewritten to ``x = v`` so the printed integer is that binding: LIVE prints ``v`` and
DEAD prints the host binding. The oracle is the line trace.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from rc.gen.e0_items_v3 import _operators, _pick_family, _sample_base, templates_of
from rc.gen.exec_status import (
    ExecStatusError,
    ExecStatusResult,
    _finish,
    _join,
    _pair_token_stats,
    _program,
    _still_valid,
    build_report,
    equalize_token_counts,
    execute,
    make_twin_record,
    resolve_tiers,
    tier_template,
    token_match_report,
    try_count_tokenizer,
)
from rc.gen.factors import load_config
from rc.gen.render import render_program
from rc.gen.schema import FactorCell, Program
from rc.gen.splits import write_split_file, zstd_jsonl
from rc.gen.templates.base import replace_cell

HOST_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "gen" / "e0_dev_v3.yaml"
HELPER = "_es"


def _indent_of(line: str) -> str:
    return line[: len(line) - len(line.lstrip(" "))]


def control_block(
    tier: str,
    query: str,
    value: int,
    *,
    live: bool,
    n_set: int,
    indent: str,
) -> tuple[list[str], dict[str, int]]:
    """The gated ``query = value`` lines and 1-based tags within the block."""
    body = indent + "    "
    assign = f"{body}{query} = {value}"
    if tier == "T0":
        gate = "True" if live else "False"
        return [f"{indent}if {gate}:", assign], {"condition": 1, "assign": 2}
    if tier == "T1":
        gate = "1" if live else "0"
        return [f"{indent}if {gate}:", assign], {"condition": 1, "assign": 2}
    if tier == "T2":
        op = ">" if live else "<"
        return [f"{indent}n = {n_set}", f"{indent}if n {op} 0:", assign], {"n": 1, "condition": 2, "assign": 3}
    if tier == "T3":
        flag = "True" if live else "False"
        return [f"{indent}flag = {flag}", f"{indent}if flag:", assign], {"condition": 1, "gate": 2, "assign": 3}
    if tier == "T4":
        head = [f"{indent}def {HELPER}():"]
        if live:
            body_lines = [assign, f"{body}return None"]
            tags = {"def": 1, "assign": 2, "condition": 3, "call": 4}
        else:
            body_lines = [f"{body}return None", assign]
            tags = {"def": 1, "condition": 2, "assign": 3, "call": 4}
        return [*head, *body_lines, f"{indent}{HELPER}()"], tags
    if tier == "T5":
        call = f"{indent}{HELPER}()" if live else f"{indent}pass"
        return [f"{indent}def {HELPER}():", assign, call], {"def": 1, "assign": 2, "condition": 3}
    raise ValueError(f"unknown tier {tier!r}")


def embed_assignment(
    program: Program,
    tier: str,
    value: int,
    *,
    live: bool,
    n_set: int,
) -> tuple[list[str], dict[str, int]]:
    """Insert the tier block before the read and pass the queried binding through to ``print``."""
    lines = program.text.splitlines()
    tags = dict(program.lines)
    if "read" not in tags or "operator" not in tags:
        raise ExecStatusError("host program has no read/operator line")
    read = int(tags["read"])
    indent = _indent_of(lines[read - 1])
    block, relative = control_block(tier, program.query_expr, value, live=live, n_set=n_set, indent=indent)
    index0 = read - 1
    new_lines = lines[:index0] + block + lines[index0:]
    width = len(block)
    new_tags = {key: (num + width if num > index0 else num) for key, num in tags.items()}
    for key, rel in relative.items():
        new_tags[key] = index0 + rel
    op = int(new_tags["operator"])
    new_lines[op - 1] = f"{_indent_of(new_lines[op - 1])}x = v"
    return new_lines, new_tags


def _host_cell(
    rng: random.Random,
    host: dict[str, Any],
    template: str,
    split: str,
    *,
    single_digit: bool,
) -> FactorCell:
    spec = _pick_family(template, rng, host, split, rng.choice((0, 1)), rng.choice((1, 2)))
    operator = rng.choice(_operators(host, single_digit))
    cell = _sample_base(spec, rng, host, split, operator, single_digit)
    return replace_cell(cell, note="none", note_value=None, dose=0, value_form="written")


def _probe_baseline(program: Program, tier: str, *, single_digit: bool, n_set: int) -> int:
    """Printed host binding. The probe value is not executed on the DEAD side."""
    probe = 1 if single_digit else 11
    lines, tags = embed_assignment(program, tier, probe, live=False, n_set=n_set)
    hit, printed = execute(_join(lines))
    if tags["assign"] in hit:
        raise ExecStatusError("dead probe executed the assignment")
    return int(printed)


def _draw_v(rng: random.Random, baseline: int, *, single_digit: bool) -> int | None:
    pool = [n for n in (range(10) if single_digit else range(10, 90)) if n != int(baseline)]
    if not pool:
        return None
    return int(rng.choice(pool))


def generate_exec_status_v3(
    cfg: dict[str, Any] | None = None,
    *,
    out_dir: Path,
    n_per_tier: int = 80,
    seed: int = 401,
    split: str = "dev",
    commit: str,
    single_digit: bool = False,
    tok: Any = None,
    tokenizer_note: str | None = None,
    write_twins: bool = False,
) -> ExecStatusResult:
    """Write embedded LIVE/DEAD pairs. ``n_per_tier`` is the number of pairs in each tier."""
    if split == "test":
        raise ValueError("exec-status does not write the sealed test split")
    if n_per_tier < 1:
        raise ValueError("n_per_tier must be positive")
    cfg = cfg or {}
    single = bool(single_digit or cfg.get("single_digit"))
    write_twins = bool(write_twins or cfg.get("write_twins"))
    tiers = resolve_tiers(cfg)
    host = load_config(cfg.get("host_config") or HOST_CONFIG)
    templates = templates_of(host)
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    twins: list[dict[str, Any]] = []
    seen: set[str] = set()
    for tier in tiers:
        for index in range(n_per_tier):
            n_set = 4 if single else 12
            built = False
            last_error = "no draw"
            for _draw in range(40):
                try:
                    cell = _host_cell(rng, host, templates[index % len(templates)], split, single_digit=single)
                    host_program = render_program(cell)
                    baseline = _probe_baseline(host_program, tier, single_digit=single, n_set=n_set)
                    value = _draw_v(rng, baseline, single_digit=single)
                    if value is None:
                        last_error = "no v distinct from the host binding"
                        continue
                    live_lines, live_tags = embed_assignment(
                        host_program, tier, value, live=True, n_set=n_set,
                    )
                    dead_lines, dead_tags = embed_assignment(
                        host_program, tier, value, live=False, n_set=n_set,
                    )
                except (ExecStatusError, RuntimeError, ValueError) as exc:
                    last_error = str(exc)[:160]
                    continue
                query = host_program.query_expr
                if not _still_valid(
                    tier, live_lines, dead_lines, live_tags, dead_tags, value=value, baseline=baseline,
                ):
                    last_error = "oracle rejected the unpadded pair"
                    continue
                live_lines, dead_lines = equalize_token_counts(
                    tok, tier, query, live_lines, dead_lines, live_tags, dead_tags,
                    value=value, baseline=baseline,
                )
                if not _still_valid(
                    tier, live_lines, dead_lines, live_tags, dead_tags, value=value, baseline=baseline,
                ):
                    last_error = "oracle rejected the padded pair"
                    continue
                if f"{query} = {value}" not in "\n".join(live_lines):
                    last_error = "assignment text missing"
                    continue
                pair_id = f"esv3-{tier}-{index:04d}-{seed}"
                if single:
                    pair_id = f"esv3sd-{tier}-{index:04d}-{seed}"
                stats = _pair_token_stats(
                    tok, _program(live_lines, live_tags, query, value),
                    _program(dead_lines, dead_tags, query, baseline),
                )
                rows = []
                ok = True
                for role, lines, tags, printed, executed in (
                    ("live", live_lines, live_tags, value, True),
                    ("dead", dead_lines, dead_tags, baseline, False),
                ):
                    program = _program(lines, tags, query, printed)
                    meta = {
                        "generator": "exec_status_v3",
                        "set": "exec_status_v3",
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
                        "note_position": "before_read",
                        "host_template": cell.template_id,
                        "host_family": cell.family,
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
    note = tokenizer_note or ("none" if tok is None else "provided")
    token_report = token_match_report(records, note)
    report = build_report(records, token_report, title="exec_status_v3", examples_per_tier=2)
    if write_twins:
        report = [*report, f"no-assignment twins: {len(twins)}"]
    files: dict[str, Path] = {}
    files["items"] = write_split_file(split, out_dir, "items.jsonl.zst", zstd_jsonl(records))
    if write_twins:
        files["twins"] = write_split_file(split, out_dir, "twins.jsonl.zst", zstd_jsonl(twins))
    files["report"] = write_split_file(
        split, out_dir, "dry_run_report.txt", ("\n".join(report) + "\n").encode("utf-8"),
    )
    files["token_match"] = write_split_file(
        split, out_dir, "token_match.json",
        (json.dumps(token_report, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    return ExecStatusResult(records, files, report, token_report, twins=twins or None)


def load_count_tokenizer() -> tuple[Any, str]:
    return try_count_tokenizer()
