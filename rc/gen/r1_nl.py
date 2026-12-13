"""R1 NL arm (N2): proactive interference and natural-language non-taking-effect updates.

Same k ∈ {0,1,2,4,8}, rule-labelled, matched length, same LIVE/DEAD schema as R1.
Must never import rc.grading; LLMs never produce labels.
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
from rc.gen.exec_status import ExecStatusError, _join, _program, build_source, execute, label_execution
from rc.gen.exec_status import _finish as _exec_finish
from rc.gen.names import group, n_slots
from rc.gen.r1_competition import TIERS, _make_cell, _r1_item_id, verify_pair
from rc.gen.render import git_commit
from rc.gen.splits import write_split_file, zstd_jsonl

DEFAULT_SEED = 801
DEFAULT_N_PER_CELL = c.R1_PAIRS_PER_CELL
K_VALUES = c.R1_K_VALUES
NL_ARMS = ("proactive_interference", "nl_non_taking_effect")
MAX_DRAWS = 100


@dataclass
class R1NlResult:
    records: list[dict[str, Any]]
    files: dict[str, Path]
    report: list[str]
    cells: list[dict[str, Any]]


def nl_competing_writes(*, arm: str, k: int, query: str, other: str, values: Sequence[int]) -> list[str]:
    """Matched-length NL distractors before the guard (rule-labelled, not LLM-written)."""
    if k < 0:
        raise ValueError("k must be non-negative")
    if k == 0:
        return []
    if len(values) < k:
        raise ValueError("need at least k values")
    lines: list[str] = []
    if arm == "proactive_interference":
        # Earlier writes to another key that could interfere at read time.
        for i in range(k):
            lines.append(f"# earlier: remember {other} held {int(values[i])}")
            lines.append(f"{other} = {int(values[i])}")
    elif arm == "nl_non_taking_effect":
        # Natural-language statements that do not take effect (comments / denied updates).
        for i in range(k):
            lines.append(f"# note: do not set {query} to {int(values[i])}")
            lines.append(f"# ignored update: {query} would be {int(values[i])}")
    else:
        raise ValueError(f"unknown NL arm {arm!r}")
    return lines


def _matched_pad(lines: list[str], target_len: int) -> list[str]:
    """Pad with inert comments so LIVE/DEAD matched length across arms."""
    out = list(lines)
    i = 0
    while len(out) < target_len:
        out.append(f"# pad {i}")
        i += 1
    return out


def draw_nl_pair(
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
    compete = nl_competing_writes(arm=arm, k=int(k), query=query, other=other, values=distractors)
    # Match length to proactive arm worst-case (2 lines per k).
    target = 2 * max(int(k), 0)
    compete = _matched_pad(compete, target)

    def build(live: bool):
        core, tags = build_source(tier, query, baseline, value, live=live, n_set=3)
        init_line = int(tags["init"])
        head, tail = core[:init_line], core[init_line:]
        lines = [*head, *compete, *tail]
        shift = len(compete)
        shifted = {}
        for name, line in tags.items():
            line_i = int(line)
            shifted[name] = line_i if line_i <= init_line else line_i + shift
        for i, _ in enumerate(compete):
            shifted[f"compete_{i}"] = init_line + 1 + i
        return lines, shifted, int(shifted["assign"])

    live_lines, live_tags, live_assign = build(True)
    dead_lines, dead_tags, dead_assign = build(False)
    live_src, dead_src = _join(live_lines), _join(dead_lines)
    verify_pair(live_src, dead_src, assign_live=live_assign, assign_dead=dead_assign, value=value, baseline=baseline)
    _hit, printed_dead = execute(dead_src)
    if printed_dead != baseline:
        raise ExecStatusError(f"DEAD printed {printed_dead}, expected {baseline}")
    _hit, printed_live = execute(live_src)
    if printed_live != value:
        raise ExecStatusError(f"LIVE printed {printed_live}, expected {value}")

    cell = _make_cell(tier=tier, arm=arm, k=k, keys=keys, baseline=baseline, value=value)
    # Distinct template for NL arms
    cell = cell.model_copy(update={"template_id": f"E0.r1nl_{arm}_k{int(k)}"})
    pair_id = hashlib.sha256(
        f"r1nl:{tier}:{arm}:{k}:{query}:{other}:{baseline}:{value}:{live_src}".encode()
    ).hexdigest()[:16]
    meta_base = {
        "tier": tier, "arm": arm, "k": int(k), "v": value, "baseline": baseline,
        "query_expr": query, "other_key": other, "role": "probe", "nl": True,
    }
    live_prog = _program(live_lines, live_tags, query, value)
    dead_prog = _program(dead_lines, dead_tags, query, baseline)
    live_row = _exec_finish(
        cell, live_prog, split, commit,
        meta={**meta_base, "executed": True, "printed": value},
        pair_id=pair_id, role="live",
    )
    dead_row = _exec_finish(
        cell, dead_prog, split, commit,
        meta={**meta_base, "executed": False, "printed": baseline},
        pair_id=pair_id, role="dead",
    )
    live_row["item"]["item_id"] = _r1_item_id(pair_id, "live", live_prog.text, cell)
    dead_row["item"]["item_id"] = _r1_item_id(pair_id, "dead", dead_prog.text, cell)
    live_row["r1"] = {"k": int(k), "arm": arm, "tier": tier, "nl": True}
    dead_row["r1"] = {"k": int(k), "arm": arm, "tier": tier, "nl": True}
    return {"live": live_row, "dead": dead_row, "pair_id": pair_id}


def plan_cells(n_per_cell: int = DEFAULT_N_PER_CELL) -> list[c.Cell]:
    cells = []
    for tier in TIERS:
        for arm in NL_ARMS:
            for k in K_VALUES:
                cells.append(c.Cell("R1nl", "gen", f"{tier}|{arm}|k={k}", n_per_cell, {"nl": True}))
    return cells


def dry_run(n_per_cell: int = DEFAULT_N_PER_CELL) -> dict[str, Any]:
    cells = plan_cells(n_per_cell=n_per_cell)
    return {
        "n_cells": len(cells),
        "cells": c.cells_as_dicts(cells),
        "n_pairs_total": len(cells) * n_per_cell,
        "arms": list(NL_ARMS),
        "k_values": list(K_VALUES),
        "primary_contrast": c.PRIMARY_CONTRASTS["R1nl"],
    }


def generate_r1_nl(
    *,
    out: Path,
    n_per_cell: int = DEFAULT_N_PER_CELL,
    seed: int = DEFAULT_SEED,
    split: str = "dev",
    tiers: Sequence[str] = TIERS,
    arms: Sequence[str] = NL_ARMS,
    k_values: Sequence[int] = K_VALUES,
) -> R1NlResult:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    commit = git_commit()
    slots = n_slots("dev")
    records: list[dict[str, Any]] = []
    cell_counts: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_pairs: set[str] = set()
    report = [f"r1_nl seed={seed} n_per_cell={n_per_cell}"]
    for tier in tiers:
        for arm in arms:
            for k in k_values:
                accepted = 0
                draws = 0
                while accepted < n_per_cell and draws < n_per_cell * MAX_DRAWS:
                    draws += 1
                    slot = (accepted + draws) % slots
                    try:
                        got = draw_nl_pair(
                            rng, tier=tier, arm=arm, k=int(k), split=split, commit=commit, slot=slot,
                        )
                    except (ExecStatusError, ValueError, KeyError):
                        continue
                    live_id = str(got["live"]["item"]["item_id"])
                    dead_id = str(got["dead"]["item"]["item_id"])
                    pid = str(got["pair_id"])
                    if pid in seen_pairs or live_id in seen_ids or dead_id in seen_ids or live_id == dead_id:
                        continue
                    seen_pairs.add(pid)
                    seen_ids.update((live_id, dead_id))
                    records.extend((got["live"], got["dead"]))
                    accepted += 1
                if accepted < n_per_cell:
                    raise ExecStatusError(f"only {accepted}/{n_per_cell} for {tier}/{arm}/k={k}")
                cell_counts.append({"tier": tier, "arm": arm, "k": int(k), "n_pairs": accepted, "draws": draws})
                report.append(f"  {tier} {arm} k={k}: {accepted} pairs")
    files = {
        "items": write_split_file(split, out, "items.jsonl.zst", zstd_jsonl(records)),
        "cells": out / "cells.json",
    }
    files["cells"].write_text(json.dumps(cell_counts, indent=2) + "\n", encoding="utf-8")
    (out / "manifest_gen.json").write_text(json.dumps({**dry_run(n_per_cell=n_per_cell), "n_records": len(records)}, indent=2) + "\n")
    report.append(f"wrote {len(records)} programs")
    return R1NlResult(records, files, report, cell_counts)
