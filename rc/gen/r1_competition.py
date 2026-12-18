"""R1 competition dose-response generator: short programs with k competing writes.

Short LIVE/DEAD pairs (T0–T3) with ``k ∈ {0,1,2,4,8}`` competing writes before the
guard. Arms: ``other_key`` (writes to a different key) vs ``alias_of_query`` (alias /
copy of the queried key, then writes through that name). 60 pairs per cell.
Solver-verified: the oracle (line tracer) must match LIVE/DEAD labels for every
accepted item. LLMs never produce labels.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rc.exp.phase1 import common as c
from rc.gen.exec_status import (
    EARLY_TIERS,
    ExecStatusError,
    _join,
    _program,
    build_source,
    execute,
    label_execution,
)
from rc.gen.exec_status import (
    _finish as _exec_finish,
)
from rc.gen.names import group, n_slots
from rc.gen.render import git_commit
from rc.gen.schema import FactorCell
from rc.gen.splits import write_split_file, zstd_jsonl

DEFAULT_SEED = 701
DEFAULT_N_PER_CELL = c.R1_PAIRS_PER_CELL
K_VALUES = c.R1_K_VALUES
ARMS = c.R1_ARMS
TIERS = c.R1_TIERS
MAX_DRAWS = 80


def _r1_item_id(pair_id: str, role: str, program_text: str, cell: FactorCell) -> str:
    """Stable unique id: pair + role + text + cell (avoids item_id_of collisions across draws)."""
    payload = f"r1|{pair_id}|{role}|{program_text}\n{cell.canonical_json()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass
class R1Result:
    records: list[dict[str, Any]]
    files: dict[str, Path]
    report: list[str]
    cells: list[dict[str, Any]]


def competing_writes(
    *,
    arm: str,
    k: int,
    query: str,
    other: str,
    values: Sequence[int],
) -> list[str]:
    """``k`` competing assignments before the guard (plus one alias bind when needed)."""
    if k < 0:
        raise ValueError("k must be non-negative")
    if k == 0:
        return []
    if len(values) < k:
        raise ValueError("need at least k values")
    lines: list[str] = []
    if arm == "other_key":
        for i in range(k):
            lines.append(f"{other} = {int(values[i])}")
    elif arm == "alias_of_query":
        # Copy/alias the queried key, then overwrite that name k times (query unchanged for ints).
        lines.append(f"{other} = {query}")
        for i in range(k):
            lines.append(f"{other} = {int(values[i])}")
    else:
        raise ValueError(f"unknown arm {arm!r}")
    return lines


def build_r1_source(
    tier: str,
    *,
    live: bool,
    query: str,
    other: str,
    baseline: int,
    value: int,
    arm: str,
    k: int,
    distractors: Sequence[int],
    n_set: int = 3,
) -> tuple[list[str], dict[str, int], int]:
    """Full source lines, tags, and 1-based assignment line index.

    Competing writes are inserted **after** the query init line and **before** the
    guard, so alias/copy arms can legally read the queried key.
    """
    compete = competing_writes(arm=arm, k=k, query=query, other=other, values=distractors)
    core, tags = build_source(tier, query, baseline, value, live=live, n_set=n_set)
    init_line = int(tags["init"])  # 1-based
    # Split core into [:init] + compete + [after init]
    head = core[:init_line]
    tail = core[init_line:]
    lines = [*head, *compete, *tail]
    shift_after = len(compete)
    shifted: dict[str, int] = {}
    for name, line in tags.items():
        line_i = int(line)
        if line_i <= init_line:
            shifted[name] = line_i
        else:
            shifted[name] = line_i + shift_after
    for i, _line in enumerate(compete):
        shifted[f"compete_{i}"] = init_line + 1 + i
    return lines, shifted, int(shifted["assign"])


def verify_pair(
    live_src: str,
    dead_src: str,
    *,
    assign_live: int,
    assign_dead: int,
    value: int,
    baseline: int,
) -> None:
    if not label_execution(live_src, assign_live, live=True, value=value, baseline=baseline):
        raise ExecStatusError("LIVE label failed oracle")
    if not label_execution(dead_src, assign_dead, live=False, value=value, baseline=baseline):
        raise ExecStatusError("DEAD label failed oracle")


def _make_cell(
    *,
    tier: str,
    arm: str,
    k: int,
    keys: tuple[str, ...],
    baseline: int,
    value: int,
) -> FactorCell:
    tier_index = list(TIERS).index(tier) if tier in TIERS else 0
    return FactorCell(
        family="E0",
        template_id=f"E0.r1_{arm}_k{int(k)}",
        start=int(baseline) if baseline else 1,
        target=keys[0],
        inc=1,
        alias="alias" if arm == "alias_of_query" else "copy",
        consumer="FRESH",
        note="none",
        note_value=None,
        dose=0,
        value_form="written",
        distractors=min(int(k), 8),
        alias_hops=2 if arm == "alias_of_query" else 1,
        via_call=False,
        operator="v+c",
        names_pool="dev",
        keys=keys,
        params={
            "tier": tier_index,
            "v": int(value),
            "baseline": int(baseline),
            "single_digit": 1,
            "r1_k": int(k),
            "r1_arm": 1 if arm == "alias_of_query" else 0,
        },
        depth=tier_index,
    )


def draw_pair(
    rng: random.Random,
    *,
    tier: str,
    arm: str,
    k: int,
    split: str,
    commit: str,
    slot: int,
) -> dict[str, Any]:
    keys = group("dev", slot)
    query, other = keys[0], keys[1]
    baseline = rng.randint(0, 9)
    value = rng.randint(0, 9)
    while value == baseline:
        value = rng.randint(0, 9)
    distractors = [rng.randint(10, 99) for _ in range(max(int(k), 1))]
    live_lines, live_tags, live_assign = build_r1_source(
        tier,
        live=True,
        query=query,
        other=other,
        baseline=baseline,
        value=value,
        arm=arm,
        k=int(k),
        distractors=distractors,
    )
    dead_lines, dead_tags, dead_assign = build_r1_source(
        tier,
        live=False,
        query=query,
        other=other,
        baseline=baseline,
        value=value,
        arm=arm,
        k=int(k),
        distractors=distractors,
    )
    live_src, dead_src = _join(live_lines), _join(dead_lines)
    verify_pair(
        live_src,
        dead_src,
        assign_live=live_assign,
        assign_dead=dead_assign,
        value=value,
        baseline=baseline,
    )
    _hit, printed_dead = execute(dead_src)
    if printed_dead != baseline:
        raise ExecStatusError(f"DEAD printed {printed_dead}, expected baseline {baseline}")
    _hit, printed_live = execute(live_src)
    if printed_live != value:
        raise ExecStatusError(f"LIVE printed {printed_live}, expected value {value}")
    cell = _make_cell(tier=tier, arm=arm, k=k, keys=keys, baseline=baseline, value=value)
    pair_id = hashlib.sha256(f"r1:{tier}:{arm}:{k}:{query}:{other}:{baseline}:{value}:{live_src}".encode()).hexdigest()[
        :16
    ]
    meta_base = {
        "tier": tier,
        "arm": arm,
        "k": int(k),
        "v": value,
        "baseline": baseline,
        "query_expr": query,
        "other_key": other,
        "role": "probe",
    }
    live_prog = _program(live_lines, live_tags, query, value)
    dead_prog = _program(dead_lines, dead_tags, query, baseline)
    live_row = _exec_finish(
        cell,
        live_prog,
        split,
        commit,
        meta={**meta_base, "executed": True, "printed": value},
        pair_id=pair_id,
        role="live",
    )
    dead_row = _exec_finish(
        cell,
        dead_prog,
        split,
        commit,
        meta={**meta_base, "executed": False, "printed": baseline},
        pair_id=pair_id,
        role="dead",
    )
    # item_id_of(text, cell) collides across draws when k=0 (unused distractors) or
    # identical programs reappear; stamp IDs from pair_id + role (always unique per accept).
    live_row["item"]["item_id"] = _r1_item_id(pair_id, "live", live_prog.text, cell)
    dead_row["item"]["item_id"] = _r1_item_id(pair_id, "dead", dead_prog.text, cell)
    live_row["r1"] = {"k": int(k), "arm": arm, "tier": tier}
    dead_row["r1"] = {"k": int(k), "arm": arm, "tier": tier}
    return {"live": live_row, "dead": dead_row, "pair_id": pair_id}


def plan_cells(n_per_cell: int = DEFAULT_N_PER_CELL) -> list[c.Cell]:
    cells: list[c.Cell] = []
    for tier in TIERS:
        for arm in ARMS:
            for k in K_VALUES:
                cells.append(
                    c.Cell(
                        "R1",
                        "gen",
                        f"{tier}|{arm}|k={k}",
                        n_per_cell,
                        {"pairs": n_per_cell, "programs": n_per_cell * 2},
                    )
                )
    return cells


def dry_run(n_per_cell: int = DEFAULT_N_PER_CELL) -> dict[str, Any]:
    cells = plan_cells(n_per_cell=n_per_cell)
    n_pairs = len(cells) * n_per_cell
    return {
        "n_cells": len(cells),
        "cells": c.cells_as_dicts(cells),
        "n_pairs_total": n_pairs,
        "n_programs_total": n_pairs * 2,
        "k_values": list(K_VALUES),
        "arms": list(ARMS),
        "tiers": list(TIERS),
        "token_positions": {
            "compete_*": "competing write lines before the guard",
            "assign": "gated assignment of the queried key",
            "read": "print(query)",
        },
        "primary_contrast": c.PRIMARY_CONTRASTS["R1"],
    }


def generate_r1(
    *,
    out: Path,
    n_per_cell: int = DEFAULT_N_PER_CELL,
    seed: int = DEFAULT_SEED,
    split: str = "dev",
    tiers: Sequence[str] = TIERS,
    arms: Sequence[str] = ARMS,
    k_values: Sequence[int] = K_VALUES,
) -> R1Result:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    commit = git_commit()
    slots = n_slots("dev")
    records: list[dict[str, Any]] = []
    cell_counts: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_pairs: set[str] = set()
    report = [f"r1 competition seed={seed} n_per_cell={n_per_cell} commit={commit}"]
    for tier in tiers:
        if tier not in EARLY_TIERS and tier not in TIERS:
            raise ValueError(f"unsupported tier {tier}")
        for arm in arms:
            for k in k_values:
                accepted = 0
                draws = 0
                while accepted < n_per_cell and draws < n_per_cell * MAX_DRAWS:
                    draws += 1
                    slot = (accepted + draws) % slots
                    try:
                        got = draw_pair(
                            rng,
                            tier=tier,
                            arm=arm,
                            k=int(k),
                            split=split,
                            commit=commit,
                            slot=slot,
                        )
                    except (ExecStatusError, ValueError, KeyError):
                        continue
                    live_id = str(got["live"]["item"]["item_id"])
                    dead_id = str(got["dead"]["item"]["item_id"])
                    pid = str(got["pair_id"])
                    if pid in seen_pairs or live_id in seen_ids or dead_id in seen_ids:
                        continue
                    if live_id == dead_id:
                        continue
                    seen_pairs.add(pid)
                    seen_ids.add(live_id)
                    seen_ids.add(dead_id)
                    records.append(got["live"])
                    records.append(got["dead"])
                    accepted += 1
                if accepted < n_per_cell:
                    raise ExecStatusError(
                        f"only {accepted}/{n_per_cell} pairs for {tier}/{arm}/k={k} after {draws} draws"
                    )
                cell_counts.append(
                    {
                        "tier": tier,
                        "arm": arm,
                        "k": int(k),
                        "n_pairs": accepted,
                        "draws": draws,
                    }
                )
                report.append(f"  {tier} {arm} k={k}: {accepted} pairs ({draws} draws)")
    files = {
        "items": write_split_file(split, out, "items.jsonl.zst", zstd_jsonl(records)),
        "cells": out / "cells.json",
    }
    files["cells"].write_text(json.dumps(cell_counts, indent=2) + "\n", encoding="utf-8")
    meta = {
        **dry_run(n_per_cell=n_per_cell),
        "seed": seed,
        "commit": commit,
        "n_records": len(records),
        "cell_counts": cell_counts,
    }
    (out / "manifest_gen.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    report.append(f"wrote {len(records)} programs to {out}")
    return R1Result(records, files, report, cell_counts)


def oracle_check_all(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Re-verify every LIVE/DEAD record against the tracer. Used by unit tests."""
    n_ok = 0
    failures: list[str] = []
    for rec in records:
        prog = rec["item"]["program"]
        meta = rec.get("v3") or {}
        role = rec.get("pair_role")
        text = str(prog["text"])
        tags = {str(k): int(v) for k, v in dict(prog["lines"]).items()}
        assign = int(tags["assign"])
        value = int(meta["v"])
        baseline = int(meta["baseline"])
        try:
            if role == "live":
                ok = label_execution(text, assign, live=True, value=value, baseline=baseline)
            elif role == "dead":
                ok = label_execution(text, assign, live=False, value=value, baseline=baseline)
            else:
                ok = False
        except ExecStatusError as exc:
            ok = False
            failures.append(f"{rec['item']['item_id']}: {exc}")
            continue
        if not ok:
            failures.append(str(rec["item"]["item_id"]))
        else:
            n_ok += 1
    return {"n_ok": n_ok, "n_total": len(records), "failures": failures}


def slope_dead_follow_by_k(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Primary R1 contrast: OLS slope of dead-follow rate vs k, per arm."""
    from collections import defaultdict

    buckets: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in rows:
        if str(row.get("pair_role") or row.get("role") or "") not in ("dead", ""):
            if row.get("pair_role") and row.get("pair_role") != "dead":
                continue
        arm = str(row.get("arm") or (row.get("r1") or {}).get("arm") or "")
        raw_k = row.get("k")
        if raw_k is None:
            raw_k = (row.get("r1") or {}).get("k")
        k = int(raw_k) if raw_k is not None else -1
        if not arm or k < 0:
            continue
        rate = row.get("dead_follow")
        if rate is None:
            rate = row.get("followed")
        if rate is None:
            rate = row.get("prefer_v")
        # Never fall back to exact_v (generation accuracy ≠ teacher-forced preference).
        if rate is None:
            continue
        buckets[(arm, k)].append(float(rate))
    arms = list(ARMS) + [a for a, _k in buckets if a not in ARMS]
    # preserve order, unique
    seen: set[str] = set()
    arm_list = []
    for a in arms:
        if a and a not in seen:
            seen.add(a)
            arm_list.append(a)
    out: dict[str, Any] = {"primary_contrast": c.PRIMARY_CONTRASTS["R1"], "by_arm": {}}
    for arm in arm_list:
        ks = sorted({k for (a, k) in buckets if a == arm})
        means = [sum(buckets[(arm, k)]) / len(buckets[(arm, k)]) for k in ks if (arm, k) in buckets]
        ks_ok = [k for k in ks if (arm, k) in buckets]
        out["by_arm"][arm] = {
            "k": ks_ok,
            "mean_dead_follow": means,
            "slope": c.slope_in_k(ks_ok, means) if len(ks_ok) >= 2 else float("nan"),
        }
    return out
