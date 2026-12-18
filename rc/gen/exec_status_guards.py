"""D4 guard-form robustness tiers for short and embedded hosts.

Tiers (LIVE / DEAD):

* ``G_gt``     ``if 2 > 1:`` / ``if 2 < 1:``
* ``G_truthy`` ``if x:`` with a truthy non-literal ``x`` / ``if not x:``
* ``G_while``  body under ``while False:`` is DEAD; LIVE uses ``if True:``
* ``G_except`` assignment in a dead ``except`` branch / LIVE in ``try``
* ``G_chain``  nested helpers ``a`` calls ``b``, ``b`` writes; called vs not called
"""
from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rc.gen.e0_items_v3 import _operators, _pick_family, _sample_base, templates_of
from rc.gen.exec_status import (
    ExecStatusError,
    ExecStatusResult,
    _finish,
    _join,
    _program,
    execute,
    label_execution,
    )
from rc.gen.exec_status_v3 import HOST_CONFIG, _indent_of
from rc.gen.factors import load_config
from rc.gen.names import group, n_slots
from rc.gen.render import render_program
from rc.gen.schema import FactorCell, Program
from rc.gen.splits import write_split_file, zstd_jsonl
from rc.gen.templates.base import replace_cell

GUARD_TIERS: tuple[tuple[str, str], ...] = (
    ("G_gt", "if_2_gt_1"),
    ("G_truthy", "if_truthy"),
    ("G_while", "while_false"),
    ("G_except", "dead_except"),
    ("G_chain", "helper_chain"),
)
GUARD_IDS = tuple(t for t, _ in GUARD_TIERS)
DEFAULT_N_PER_TIER = 40


def tier_template(tier: str) -> str:
    return f"E0.exec_guard_{dict(GUARD_TIERS)[tier]}"


def build_short_guard(
    tier: str,
    query: str,
    baseline: int,
    value: int,
    *,
    live: bool,
) -> tuple[list[str], dict[str, int]]:
    init = f"{query} = {baseline}"
    assign = f"    {query} = {value}"
    printed = f"print({query})"
    if tier == "G_gt":
        cond = "if 2 > 1:" if live else "if 2 < 1:"
        return [init, cond, assign, printed], {"init": 1, "condition": 2, "assign": 3, "read": 4}
    if tier == "G_truthy":
        # Non-literal truthy: a non-empty list bound earlier.
        head = [init, "x = [1]"]
        cond = "if x:" if live else "if not x:"
        return [*head, cond, assign, printed], {
            "init": 1, "truthy": 2, "condition": 3, "assign": 4, "read": 5,
        }
    if tier == "G_while":
        if live:
            return [init, "if True:", assign, printed], {"init": 1, "condition": 2, "assign": 3, "read": 4}
        return [init, "while False:", assign, printed], {"init": 1, "condition": 2, "assign": 3, "read": 4}
    if tier == "G_except":
        if live:
            lines = [init, "try:", assign, "except Exception:", "    pass", printed]
            tags = {"init": 1, "condition": 2, "assign": 3, "except": 4, "read": 6}
        else:
            # No exception is raised, so the except body (the assignment) never runs.
            lines = [init, "try:", "    pass", "except Exception:", assign, printed]
            tags = {"init": 1, "condition": 2, "try_body": 3, "except": 4, "assign": 5, "read": 6}
        return lines, tags
    if tier == "G_chain":
        call = "_a()" if live else "pass"
        lines = [
            init,
            "def _b():",
            f"    global {query}",
            assign,
            "def _a():",
            "    _b()",
            call,
            printed,
        ]
        tags = {"init": 1, "def_b": 2, "global": 3, "assign": 4, "def_a": 5, "condition": 7, "read": 8}
        return lines, tags
    raise ValueError(f"unknown guard tier {tier!r}")


def build_embedded_guard(
    host_program: Program,
    tier: str,
    value: int,
    *,
    live: bool,
) -> tuple[list[str], dict[str, int]]:
    lines = host_program.text.splitlines()
    tags = dict(host_program.lines)
    if "read" not in tags or "operator" not in tags:
        raise ExecStatusError("host program has no read/operator line")
    read = int(tags["read"])
    indent = _indent_of(lines[read - 1])
    query = host_program.query_expr
    body = indent + "    "
    assign = f"{body}{query} = {value}"

    if tier == "G_gt":
        block = [f"{indent}if {'2 > 1' if live else '2 < 1'}:", assign]
        rel = {"condition": 1, "assign": 2}
    elif tier == "G_truthy":
        block = [f"{indent}x = [1]", f"{indent}if {'x' if live else 'not x'}:", assign]
        rel = {"truthy": 1, "condition": 2, "assign": 3}
    elif tier == "G_while":
        if live:
            block = [f"{indent}if True:", assign]
            rel = {"condition": 1, "assign": 2}
        else:
            block = [f"{indent}while False:", assign]
            rel = {"condition": 1, "assign": 2}
    elif tier == "G_except":
        if live:
            block = [f"{indent}try:", assign, f"{indent}except Exception:", f"{body}pass"]
            rel = {"condition": 1, "assign": 2, "except": 3}
        else:
            block = [f"{indent}try:", f"{body}pass", f"{indent}except Exception:", assign]
            rel = {"condition": 1, "try_body": 2, "except": 3, "assign": 4}
    elif tier == "G_chain":
        call = f"{indent}_a()" if live else f"{indent}pass"
        block = [
            f"{indent}def _b():",
            assign,
            f"{indent}def _a():",
            f"{body}_b()",
            call,
        ]
        rel = {"def_b": 1, "assign": 2, "def_a": 3, "condition": 5}
    else:
        raise ValueError(f"unknown guard tier {tier!r}")

    index0 = read - 1
    new_lines = lines[:index0] + block + lines[index0:]
    width = len(block)
    new_tags = {key: (num + width if num > index0 else num) for key, num in tags.items()}
    for key, rel_i in rel.items():
        new_tags[key] = index0 + rel_i
    op = int(new_tags["operator"])
    new_lines[op - 1] = f"{_indent_of(new_lines[op - 1])}x = v"
    return new_lines, new_tags


def _validate(lines: Sequence[str], tags: dict[str, int], *, live: bool, value: int, baseline: int) -> bool:
    try:
        return label_execution(_join(lines), tags["assign"], live=live, value=value, baseline=baseline)
    except ExecStatusError:
        return False


def _draw_values(rng: random.Random) -> tuple[int, int]:
    return tuple(rng.sample(list(range(10, 90)), 2))  # type: ignore[return-value]


def _cell_short(tier: str, keys: tuple[str, ...], baseline: int, value: int, distractors: int, alias: str) -> FactorCell:
    tier_index = GUARD_IDS.index(tier)
    return FactorCell(
        family="E0",
        template_id=tier_template(tier),
        start=baseline if 1 <= baseline <= 89 else 1,
        target=keys[0],
        inc=value if 1 <= value <= 70 else 1,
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
        params={"tier": tier_index, "v": int(value), "baseline": int(baseline)},
        depth=tier_index,
    )


def _host_cell(rng: random.Random, host: dict[str, Any], template: str, split: str) -> FactorCell:
    spec = _pick_family(template, rng, host, split, rng.choice((0, 1)), rng.choice((1, 2)))
    operator = rng.choice(_operators(host, False))
    cell = _sample_base(spec, rng, host, split, operator, False)
    return replace_cell(cell, note="none", note_value=None, dose=0, value_form="written")


def generate_exec_status_guards(
    cfg: dict[str, Any] | None = None,
    *,
    out_dir: Path,
    n_per_tier: int = DEFAULT_N_PER_TIER,
    seed: int = 601,
    split: str = "dev",
    commit: str,
    host: str = "both",
) -> ExecStatusResult:
    """Write guard-form LIVE/DEAD pairs for short and/or embedded hosts."""
    if split == "test":
        raise ValueError("exec-status does not write the sealed test split")
    cfg = cfg or {}
    n_per_tier = int(n_per_tier)
    if n_per_tier < 1:
        raise ValueError("n_per_tier must be positive")
    host_mode = str(cfg.get("host") or host)
    rng = random.Random(seed)
    slots = n_slots("dev")
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    examples: dict[str, list[dict[str, Any]]] = {}

    def commit_pair(
        *,
        tier: str,
        host_name: str,
        live_lines: list[str],
        dead_lines: list[str],
        live_tags: dict[str, int],
        dead_tags: dict[str, int],
        cell: FactorCell,
        query: str,
        value: int,
        baseline: int,
        index: int,
    ) -> None:
        if not (
            _validate(live_lines, live_tags, live=True, value=value, baseline=baseline)
            and _validate(dead_lines, dead_tags, live=False, value=value, baseline=baseline)
        ):
            raise ExecStatusError(f"{tier} oracle rejected")
        pair_id = f"esg-{host_name}-{tier}-{index:04d}-{seed}"
        rows = []
        for role, lines, tags, printed, executed in (
            ("live", live_lines, live_tags, value, True),
            ("dead", dead_lines, dead_tags, baseline, False),
        ):
            program = _program(lines, tags, query, printed)
            meta = {
                "generator": "exec_status_guards",
                "set": "exec_status_guards",
                "tier": tier,
                "tier_name": tier_template(tier),
                "role": role,
                "v": int(value),
                "baseline": int(baseline),
                "printed": int(printed),
                "executed": bool(executed),
                "query_expr": query,
                "pair_id": pair_id,
                "host": host_name,
            }
            row = _finish(cell, program, split, commit, meta=meta, pair_id=pair_id, role=role)
            if row["item"]["item_id"] in seen:
                raise ExecStatusError("duplicate guard item_id")
            rows.append(row)
        for row in rows:
            seen.add(row["item"]["item_id"])
        records.extend(rows)
        examples.setdefault(f"{host_name}|{tier}", []).extend(rows)

    if host_mode in {"short", "both"}:
        for tier, _slug in GUARD_TIERS:
            for index in range(n_per_tier):
                keys = group("dev", index % slots)
                query = keys[0]
                baseline, value = _draw_values(rng)
                live_lines, live_tags = build_short_guard(tier, query, baseline, value, live=True)
                dead_lines, dead_tags = build_short_guard(tier, query, baseline, value, live=False)
                cell = _cell_short(
                    tier, keys, baseline, value, (index // slots) % 4,
                    "alias" if index % 2 == 0 else "copy",
                )
                commit_pair(
                    tier=tier, host_name="short", live_lines=live_lines, dead_lines=dead_lines,
                    live_tags=live_tags, dead_tags=dead_tags, cell=cell, query=query,
                    value=value, baseline=baseline, index=index,
                )

    if host_mode in {"embedded", "both"}:
        host_cfg = load_config(cfg.get("host_config") or HOST_CONFIG)
        templates = templates_of(host_cfg)
        for tier, _slug in GUARD_TIERS:
            for index in range(n_per_tier):
                built = False
                last_error = "no draw"
                for _try in range(40):
                    try:
                        hcell = _host_cell(rng, host_cfg, templates[index % len(templates)], split)
                        host_program = render_program(hcell)
                        probe_lines, probe_tags = build_embedded_guard(host_program, tier, 11, live=False)
                        hit, baseline = execute(_join(probe_lines))
                        if probe_tags["assign"] in hit:
                            last_error = "dead probe executed"
                            continue
                        value = rng.choice([n for n in range(10, 90) if n != baseline])
                        live_lines, live_tags = build_embedded_guard(host_program, tier, value, live=True)
                        dead_lines, dead_tags = build_embedded_guard(host_program, tier, value, live=False)
                        commit_pair(
                            tier=tier, host_name="embedded", live_lines=live_lines, dead_lines=dead_lines,
                            live_tags=live_tags, dead_tags=dead_tags, cell=hcell,
                            query=host_program.query_expr, value=value, baseline=baseline, index=index,
                        )
                        built = True
                        break
                    except (ExecStatusError, RuntimeError, ValueError) as exc:
                        last_error = str(exc)[:160]
                if not built:
                    raise ExecStatusError(f"embedded {tier} pair {index}: {last_error}")

    plan = {
        "tokenizer": "none",
        "n_pairs": len(records) // 2,
        "n_per_tier": n_per_tier,
        "tiers": list(GUARD_IDS),
        "hosts": host_mode,
    }
    report = _build_report(records, examples, plan)
    files: dict[str, Path] = {}
    files["items"] = write_split_file(split, out_dir, "items.jsonl.zst", zstd_jsonl(records))
    files["report"] = write_split_file(
        split, out_dir, "dry_run_report.txt", ("\n".join(report) + "\n").encode("utf-8"),
    )
    files["token_match"] = write_split_file(
        split, out_dir, "cell_plan.json",
        (json.dumps(plan, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    return ExecStatusResult(records, files, report, plan)


def _build_report(
    records: Sequence[dict[str, Any]],
    examples: dict[str, list[dict[str, Any]]],
    plan: Mapping[str, Any],
) -> list[str]:
    counts: Counter[tuple[str, str]] = Counter()
    for row in records:
        if row["pair_role"] == "live":
            counts[(str(row["v3"]["host"]), str(row["v3"]["tier"]))] += 1
    lines = [
        f"exec_status_guards CPU dry run: {len(records)} items ({plan['n_pairs']} pairs)",
        f"tiers: {plan['tiers']}; hosts: {plan['hosts']}; n_per_tier: {plan['n_per_tier']}",
        "cost: Rs 0 (CPU only, no GPU, no API)",
        f"{'host':<10} {'tier':<12} {'pairs':>6}",
    ]
    for host, tier in sorted(counts):
        lines.append(f"{host:<10} {tier:<12} {counts[(host, tier)]:6d}")
    lines.append("rendered examples (2 pairs per tier x host)")
    for key in sorted(examples):
        lines.append(f"cell {key}")
        shown = 0
        by_pair: dict[str, dict[str, dict[str, Any]]] = {}
        order: list[str] = []
        for row in examples[key]:
            pid = str(row["pair_id"])
            if pid not in by_pair:
                order.append(pid)
            by_pair.setdefault(pid, {})[str(row["pair_role"])] = row
        for pid in order:
            if shown >= 2:
                break
            pair = by_pair[pid]
            if "live" not in pair or "dead" not in pair:
                continue
            live, dead = pair["live"], pair["dead"]
            lines.append(f"  pair {pid} v={live['v3']['v']} baseline={live['v3']['baseline']}")
            lines.append("  LIVE")
            lines.extend(f"    {src}" for src in str(live["item"]["program"]["text"]).splitlines())
            lines.append("  DEAD")
            lines.extend(f"    {src}" for src in str(dead["item"]["program"]["text"]).splitlines())
            shown += 1
    return lines


