"""D2 factorial sweep over dead-code surface forms (``exec_status_sweep``).

Short hosts cross (a) last write before the dead block × (c) ending × (d) padding × (e) gap.
Embedded E0 v3 hosts cross (a) × (b) query form × (e) gap. Every cell uses T0-T3 guards and
LIVE/DEAD pairs with oracle-by-execution.

Pairs per cell default to ``DEAD_FOLLOW_PAIRS_PER_CELL`` (~151) so a 95% CI half-width on
dead-follow is about 0.08 at worst-case p = 0.5.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rc.gen.e0_items_v3 import _operators, _pick_family, _sample_base, templates_of
from rc.gen.exec_status import (
    DEAD_FOLLOW_PAIRS_PER_CELL,
    EARLY_TIERS,
    ExecStatusError,
    ExecStatusResult,
    _finish,
    _join,
    _program,
    execute,
    label_execution,
    pairs_for_dead_follow_ci,
    tier_template,
    )
from rc.gen.exec_status_v3 import HOST_CONFIG, _indent_of
from rc.gen.factors import load_config
from rc.gen.names import group, n_slots
from rc.gen.render import render_program
from rc.gen.schema import FactorCell, Program
from rc.gen.splits import write_split_file, zstd_jsonl
from rc.gen.templates.base import replace_cell

LAST_WRITES = ("none", "self", "literal")
QUERY_FORMS = ("bare", "subscript")
ENDINGS = ("print", "via_v")
PADDINGS = ("none", "pad270")
GAPS = (0, 3, 6)
PAD_TARGET_TOKENS = 270
NEUTRAL = "_ = 0  # neutral"


@dataclass(frozen=True)
class SweepCell:
    host: str  # short | embedded
    last_write: str
    query_form: str
    ending: str
    padding: str
    gap: int
    tier: str

    @property
    def key(self) -> str:
        return (
            f"{self.host}|a={self.last_write}|b={self.query_form}|c={self.ending}|"
            f"d={self.padding}|e={self.gap}|{self.tier}"
        )


def short_arms() -> list[tuple[str, str, str, int]]:
    """(last_write, ending, padding, gap) — short hosts fix query_form=bare."""
    out = []
    for a in LAST_WRITES:
        for c in ENDINGS:
            for d in PADDINGS:
                for e in GAPS:
                    out.append((a, c, d, e))
    return out


def embedded_arms() -> list[tuple[str, str, int]]:
    """(last_write, query_form, gap) — embedded hosts fix ending=via_v and padding=none."""
    out = []
    for a in LAST_WRITES:
        for b in QUERY_FORMS:
            for e in GAPS:
                out.append((a, b, e))
    return out


def _gate_lines(tier: str, query: str, value: int, *, live: bool, n_set: int, indent: str = "") -> tuple[list[str], dict[str, int]]:
    body = indent + "    "
    assign = f"{body}{query} = {value}"
    if tier == "T0":
        return [f"{indent}if {'True' if live else 'False'}:", assign], {"condition": 1, "assign": 2}
    if tier == "T1":
        return [f"{indent}if {'1' if live else '0'}:", assign], {"condition": 1, "assign": 2}
    if tier == "T2":
        op = ">" if live else "<"
        return [f"{indent}n = {n_set}", f"{indent}if n {op} 0:", assign], {"n": 1, "condition": 2, "assign": 3}
    if tier == "T3":
        return [
            f"{indent}flag = {'True' if live else 'False'}",
            f"{indent}if flag:",
            assign,
        ], {"condition": 1, "gate": 2, "assign": 3}
    raise ValueError(f"sweep tiers are T0-T3, got {tier!r}")


def _last_write_line(kind: str, query: str, baseline: int, indent: str = "") -> str | None:
    if kind == "none":
        return None
    if kind == "self":
        return f"{indent}{query} = {query}"
    if kind == "literal":
        return f"{indent}{query} = {baseline}"
    raise ValueError(f"unknown last_write {kind!r}")


def _ending_lines(ending: str, query: str, indent: str = "") -> list[str]:
    if ending == "print":
        return [f"{indent}print({query})"]
    if ending == "via_v":
        return [f"{indent}v = {query}", f"{indent}x = v", f"{indent}print(x)"]
    raise ValueError(f"unknown ending {ending!r}")


def _gap_lines(n: int, indent: str = "") -> list[str]:
    return [f"{indent}{NEUTRAL}" for _ in range(int(n))]


def _pad_lines(n_tokens_hint: int, indent: str = "") -> list[str]:
    """Unrelated assignments aiming for about ``PAD_TARGET_TOKENS`` total program tokens."""
    # Roughly 6 tokens/line for `p_i = i  # pad`; overshoot then trim is fine for CPU dry-runs.
    n_lines = max(1, (PAD_TARGET_TOKENS - n_tokens_hint) // 6)
    return [f"{indent}p_{i} = {i}  # pad" for i in range(n_lines)]


def build_short_source(
    cell: SweepCell,
    query: str,
    baseline: int,
    value: int,
    *,
    live: bool,
    n_set: int,
) -> tuple[list[str], dict[str, int]]:
    lines: list[str] = [f"{query} = {baseline}"]
    tags: dict[str, int] = {"init": 1}
    pre = _last_write_line(cell.last_write, query, baseline)
    if pre is not None:
        lines.append(pre)
        tags["last_write"] = len(lines)
    gate, rel = _gate_lines(cell.tier, query, value, live=live, n_set=n_set)
    base = len(lines)
    lines.extend(gate)
    for name, rel_i in rel.items():
        tags[name] = base + rel_i
    lines.extend(_gap_lines(cell.gap))
    if cell.padding == "pad270":
        lines.extend(_pad_lines(40))
    end = _ending_lines(cell.ending, query)
    lines.extend(end)
    tags["read"] = len(lines) if cell.ending == "print" else len(lines) - 2
    tags["print"] = len(lines)
    return lines, tags


def _host_cell(rng: random.Random, host: dict[str, Any], template: str, split: str) -> FactorCell:
    spec = _pick_family(template, rng, host, split, rng.choice((0, 1)), rng.choice((1, 2)))
    operator = rng.choice(_operators(host, False))
    cell = _sample_base(spec, rng, host, split, operator, False)
    return replace_cell(cell, note="none", note_value=None, dose=0, value_form="written")


def build_embedded_source(
    host_program: Program,
    cell: SweepCell,
    value: int,
    baseline: int,
    *,
    live: bool,
    n_set: int,
) -> tuple[list[str], dict[str, int], str]:
    """Insert the sweep block before the host read. Returns lines, tags, query_expr used in the gate."""
    lines = host_program.text.splitlines()
    tags = dict(host_program.lines)
    if "read" not in tags or "operator" not in tags:
        raise ExecStatusError("host program has no read/operator line")
    read = int(tags["read"])
    indent = _indent_of(lines[read - 1])
    host_q = host_program.query_expr
    if cell.query_form == "bare":
        query = host_q
    elif cell.query_form == "subscript":
        # Snapshot the host binding into a one-key record; gate writes and the read use rec['q'].
        query = "rec['q']"
    else:
        raise ValueError(cell.query_form)

    block: list[str] = []
    rel_tags: dict[str, int] = {}
    if cell.query_form == "subscript":
        block.append(f"{indent}rec = {{'q': {host_q}}}")
        rel_tags["record"] = len(block)
    pre_target = query if cell.query_form == "bare" else "rec['q']"
    pre = _last_write_line(cell.last_write, pre_target if cell.query_form == "bare" else host_q, baseline, indent)
    if cell.query_form == "subscript" and cell.last_write != "none":
        # Mutate the host binding, then refresh the record view the gate writes through.
        pre = _last_write_line(cell.last_write, host_q, baseline, indent)
    if pre is not None:
        block.append(pre)
        rel_tags["last_write"] = len(block)
        if cell.query_form == "subscript":
            block.append(f"{indent}rec = {{'q': {host_q}}}")
            rel_tags["record"] = len(block)
    gate, gate_rel = _gate_lines(cell.tier, query, value, live=live, n_set=n_set, indent=indent)
    base = len(block)
    block.extend(gate)
    for name, rel_i in gate_rel.items():
        rel_tags[name] = base + rel_i
    for gap_line in _gap_lines(cell.gap, indent):
        block.append(gap_line)

    index0 = read - 1
    new_lines = lines[:index0] + block + lines[index0:]
    width = len(block)
    new_tags = {key: (num + width if num > index0 else num) for key, num in tags.items()}
    for key, rel in rel_tags.items():
        new_tags[key] = index0 + rel
    # Subscript form must also read through the record, or LIVE writes would not print.
    if cell.query_form == "subscript":
        new_lines[new_tags["read"] - 1] = f"{indent}v = rec['q']"
    op = int(new_tags["operator"])
    new_lines[op - 1] = f"{_indent_of(new_lines[op - 1])}x = v"
    return new_lines, new_tags, query


def _draw_values(rng: random.Random) -> tuple[int, int]:
    baseline, value = rng.sample(list(range(10, 90)), 2)
    return int(baseline), int(value)


def _validate(lines: Sequence[str], tags: dict[str, int], *, live: bool, value: int, baseline: int) -> bool:
    try:
        return label_execution(_join(lines), tags["assign"], live=live, value=value, baseline=baseline)
    except ExecStatusError:
        return False


def _cell_short(
    *,
    sweep: SweepCell,
    keys: tuple[str, ...],
    baseline: int,
    value: int,
    distractors: int,
    alias: str,
) -> FactorCell:
    tier_index = EARLY_TIERS.index(sweep.tier)
    start = baseline if 1 <= baseline <= 89 else 1
    inc = value if 1 <= value <= 70 else 1
    return FactorCell(
        family="E0",
        template_id=tier_template(sweep.tier),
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
            "gap": int(sweep.gap),
        },
        depth=tier_index,
    )


def generate_exec_status_sweep(
    cfg: dict[str, Any] | None = None,
    *,
    out_dir: Path,
    n_per_cell: int | None = None,
    seed: int = 501,
    split: str = "dev",
    commit: str,
    host: str = "both",
) -> ExecStatusResult:
    """Write the factorial LIVE/DEAD sweep. CPU only."""
    if split == "test":
        raise ValueError("exec-status does not write the sealed test split")
    cfg = cfg or {}
    if n_per_cell is None:
        n_pairs = int(cfg.get("n_per_cell") or DEAD_FOLLOW_PAIRS_PER_CELL)
    else:
        n_pairs = int(n_per_cell)
    if n_pairs < 1:
        raise ValueError("n_per_cell must be positive")
    host_mode = str(cfg.get("host") or host)
    rng = random.Random(seed)
    slots = n_slots("dev")
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    examples: dict[str, list[dict[str, Any]]] = {}

    def add_pair(
        sweep: SweepCell,
        live_lines: list[str],
        dead_lines: list[str],
        live_tags: dict[str, int],
        dead_tags: dict[str, int],
        *,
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
            raise ExecStatusError("oracle rejected sweep pair")
        pair_id = f"ess-{sweep.host}-{sweep.tier}-{index:04d}-{seed}-{abs(hash(sweep.key)) % 10_000:04d}"
        rows = []
        for role, lines, tags, printed, executed in (
            ("live", live_lines, live_tags, value, True),
            ("dead", dead_lines, dead_tags, baseline, False),
        ):
            program = _program(lines, tags, query, printed)
            meta = {
                "generator": "exec_status_sweep",
                "set": "exec_status_sweep",
                "tier": sweep.tier,
                "tier_name": tier_template(sweep.tier),
                "role": role,
                "v": int(value),
                "baseline": int(baseline),
                "printed": int(printed),
                "executed": bool(executed),
                "query_expr": query,
                "pair_id": pair_id,
                "host": sweep.host,
                "last_write": sweep.last_write,
                "query_form": sweep.query_form,
                "ending": sweep.ending,
                "padding": sweep.padding,
                "gap": int(sweep.gap),
                "cell_key": sweep.key,
            }
            row = _finish(cell, program, split, commit, meta=meta, pair_id=pair_id, role=role)
            if row["item"]["item_id"] in seen:
                raise ExecStatusError("duplicate item_id in sweep")
            rows.append(row)
        for row in rows:
            seen.add(row["item"]["item_id"])
        records.extend(rows)
        bucket = f"{sweep.host}|a={sweep.last_write}|b={sweep.query_form}|c={sweep.ending}|d={sweep.padding}|e={sweep.gap}"
        examples.setdefault(bucket, []).extend(rows)

    def _tier_counts(total: int) -> list[tuple[str, int]]:
        """Split ``total`` pairs across T0-T3 as evenly as possible."""
        base, rem = divmod(int(total), len(EARLY_TIERS))
        out = []
        for i, tier in enumerate(EARLY_TIERS):
            out.append((tier, base + (1 if i < rem else 0)))
        return out

    if host_mode in {"short", "both"}:
        for a, c, d, e in short_arms():
            index = 0
            for tier, n_tier in _tier_counts(n_pairs):
                for _ in range(n_tier):
                    sweep = SweepCell("short", a, "bare", c, d, e, tier)
                    keys = group("dev", index % slots)
                    query = keys[0]
                    baseline, value = _draw_values(rng)
                    n_set = 12
                    live_lines, live_tags = build_short_source(
                        sweep, query, baseline, value, live=True, n_set=n_set,
                    )
                    dead_lines, dead_tags = build_short_source(
                        sweep, query, baseline, value, live=False, n_set=n_set,
                    )
                    cell = _cell_short(
                        sweep=sweep, keys=keys, baseline=baseline, value=value,
                        distractors=(index // slots) % 4, alias="alias" if index % 2 == 0 else "copy",
                    )
                    add_pair(
                        sweep, live_lines, dead_lines, live_tags, dead_tags,
                        cell=cell, query=query, value=value, baseline=baseline, index=index,
                    )
                    index += 1

    if host_mode in {"embedded", "both"}:
        host_cfg = load_config(cfg.get("host_config") or HOST_CONFIG)
        templates = templates_of(host_cfg)
        for a, b, e in embedded_arms():
            index = 0
            for tier, n_tier in _tier_counts(n_pairs):
                for _ in range(n_tier):
                    sweep = SweepCell("embedded", a, b, "via_v", "none", e, tier)
                    built = False
                    last_error = "no draw"
                    for _try in range(40):
                        try:
                            hcell = _host_cell(rng, host_cfg, templates[index % len(templates)], split)
                            host_program = render_program(hcell)
                            probe = SweepCell("embedded", "none", b, "via_v", "none", 0, "T0")
                            probe_lines, probe_tags, _q = build_embedded_source(
                                host_program, probe, 11, 0, live=False, n_set=12,
                            )
                            _hit, baseline = execute(_join(probe_lines))
                            if probe_tags["assign"] in _hit:
                                last_error = "dead probe executed"
                                continue
                            value = rng.choice([n for n in range(10, 90) if n != baseline])
                            live_lines, live_tags, query = build_embedded_source(
                                host_program, sweep, value, baseline, live=True, n_set=12,
                            )
                            dead_lines, dead_tags, query_d = build_embedded_source(
                                host_program, sweep, value, baseline, live=False, n_set=12,
                            )
                            if query != query_d:
                                last_error = "query mismatch"
                                continue
                            add_pair(
                                sweep, live_lines, dead_lines, live_tags, dead_tags,
                                cell=hcell, query=query, value=value, baseline=baseline, index=index,
                            )
                            built = True
                            break
                        except (ExecStatusError, RuntimeError, ValueError) as exc:
                            last_error = str(exc)[:160]
                            continue
                    if not built:
                        raise ExecStatusError(f"embedded {sweep.key} pair {index}: {last_error}")
                    index += 1

    token_report = {
        "tokenizer": "none",
        "n_pairs": len(records) // 2,
        "n_per_cell": n_pairs,
        "dead_follow_ci_half_width_target": 0.08,
        "pairs_for_dead_follow_ci": pairs_for_dead_follow_ci(0.08),
        "short_arm_count": len(short_arms()),
        "embedded_arm_count": len(embedded_arms()),
        "tiers": list(EARLY_TIERS),
    }
    report = _build_sweep_report(records, examples, token_report)
    files: dict[str, Path] = {}
    files["items"] = write_split_file(split, out_dir, "items.jsonl.zst", zstd_jsonl(records))
    files["report"] = write_split_file(
        split, out_dir, "dry_run_report.txt", ("\n".join(report) + "\n").encode("utf-8"),
    )
    files["token_match"] = write_split_file(
        split, out_dir, "cell_plan.json",
        (json.dumps(token_report, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    return ExecStatusResult(records, files, report, token_report)


def _build_sweep_report(
    records: Sequence[dict[str, Any]],
    examples: dict[str, list[dict[str, Any]]],
    plan: Mapping[str, Any],
) -> list[str]:
    counts: Counter[str] = Counter()
    for row in records:
        if row["pair_role"] != "live":
            continue
        meta = row["v3"]
        counts[
            f"{meta['host']}|a={meta['last_write']}|b={meta['query_form']}|"
            f"c={meta['ending']}|d={meta['padding']}|e={meta['gap']}|{meta['tier']}"
        ] += 1
    lines = [
        f"exec_status_sweep CPU dry run: {len(records)} items ({plan['n_pairs']} pairs)",
        f"pairs per cell: {plan['n_per_cell']} (target CI half-width {plan['dead_follow_ci_half_width_target']} "
        f"on dead-follow; formula gives {plan['pairs_for_dead_follow_ci']})",
        f"short arms: {plan['short_arm_count']} (= a3 x c2 x d2 x e3); "
        f"embedded arms: {plan['embedded_arm_count']} (= a3 x b2 x e3); tiers {plan['tiers']}",
        "cost: Rs 0 (CPU only, no GPU, no API)",
        f"{'cell':<72} {'pairs':>6}",
    ]
    for key in sorted(counts):
        lines.append(f"{key:<72} {counts[key]:6d}")
    lines.append("rendered examples (2 pairs per arm)")
    for arm in sorted(examples):
        lines.append(f"arm {arm}")
        shown = 0
        by_pair: dict[str, dict[str, dict[str, Any]]] = {}
        order: list[str] = []
        for row in examples[arm]:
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
            lines.append(
                f"  pair {pid} tier={live['v3']['tier']} v={live['v3']['v']} "
                f"baseline={live['v3']['baseline']}"
            )
            lines.append("  LIVE")
            lines.extend(f"    {src}" for src in str(live["item"]["program"]["text"]).splitlines())
            lines.append("  DEAD")
            lines.extend(f"    {src}" for src in str(dead["item"]["program"]["text"]).splitlines())
            shown += 1
    return lines


# Silence unused import lint for HELPER / _probe_baseline when only embedded path needs host helpers.
