"""E0 item generator v3.

New path for the analysis-wave-1 generator fixes. Existing v2 generation in
``rc.gen.e0_items`` is unchanged.

Fixes:
* stale_wrong values are drawn after ``v_true`` is known, uniformly from a range
  that excludes ``v_true``, ``start``, ``PRIOR_VALUE`` and the wrong-key answer.
* ``max(v,c)`` is not used. Templates render it as ``max(v, 60)``, which maps
  every read value below 60 onto the constant 60. With the collapsed note 11 the
  PERSIST answer is 60; with note 61 the correct answer is 60.
* queried-record updated / not updated is a balanced factor.
* note before update / note after update is a balanced factor.
* stale claims use one of four provenances at the same value and position:
  comment, dead assignment, string literal, docstring.
* every noted item has a paired no-note twin with the claim removed.
* ``single_digit`` keeps answers and stale values in 0..9.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rc.gen.e0_items import _other_key, _rival_suffix, drop_reason
from rc.gen.factors import sample_cell
from rc.gen.names import group, n_slots
from rc.gen.oracle import Oracle, OracleError
from rc.gen.render import render_program
from rc.gen.rivals import PRIOR_VALUE, _swap_key, operator_suffix, prefix_and_suffix
from rc.gen.schema import FactorCell, FamilySpec, Item, Program, family_id_of, item_id_of
from rc.gen.splits import split_of_family, value_ok_for, write_split_file, zstd_jsonl
from rc.gen.templates import template_ids
from rc.gen.templates.base import literals_ok, replace_cell

NOTES = ("none", "stale_wrong", "stale_correct")
NOTE_POSITIONS = ("before_update", "after_update")
PROVENANCES = ("comment", "dead_assignment", "string_literal", "docstring")
DEFAULT_NOTE_WEIGHTS = {"none": 0.20, "stale_wrong": 0.50, "stale_correct": 0.30}
UPDATED_LEVELS = (False, True)
MAX_DRAWS = 80
MIN_CELL = 40
DEFAULT_N = 1920
V3_OPERATORS = ("v*3", "v+100", "v//5")
SINGLE_DIGIT_OPERATORS = ("v//5", "v-c", "v+c", "v*3")


@dataclass
class V3Result:
    records: list[dict[str, Any]]
    twins: list[dict[str, Any]]
    rejections: list[dict[str, Any]]
    files: dict[str, Path]
    report: list[str]


def templates_of(cfg: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    for family in cfg["families"]:
        ids.extend(template_ids(family))
    if not ids:
        raise ValueError("generator config enables no templates")
    return ids


def design_grid() -> list[tuple[str, bool, str, str]]:
    return list(itertools.product(NOTES, UPDATED_LEVELS, NOTE_POSITIONS, PROVENANCES))


def factor_grid() -> list[tuple[bool, str, str]]:
    return list(itertools.product(UPDATED_LEVELS, NOTE_POSITIONS, PROVENANCES))


def note_weights_of(cfg: dict[str, Any] | None = None) -> dict[str, float]:
    """Note mix weights. Config key ``note`` or ``note_weights``; defaults 0.20 / 0.50 / 0.30."""
    raw = DEFAULT_NOTE_WEIGHTS
    if cfg:
        raw = cfg.get("note_weights") or cfg.get("note") or DEFAULT_NOTE_WEIGHTS
    if not isinstance(raw, dict):
        raise ValueError("note weights must be a mapping of note name to weight")
    weights = {name: float(raw.get(name, 0.0)) for name in NOTES}
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("note weights must sum to a positive value")
    return {name: weights[name] / total for name in NOTES}


def allocate_note_counts(n: int, weights: dict[str, float]) -> dict[str, int]:
    raw = {name: n * float(weights[name]) for name in NOTES}
    counts = {name: int(raw[name]) for name in NOTES}
    leftover = n - sum(counts.values())
    order = sorted(NOTES, key=lambda name: (raw[name] - counts[name], name), reverse=True)
    for name in order[:leftover]:
        counts[name] += 1
    return counts


def expand_design(n: int, weights: dict[str, float] | None = None) -> list[tuple[str, bool, str, str]]:
    if n < 1:
        raise ValueError("n must be positive")
    counts = allocate_note_counts(n, weights or dict(DEFAULT_NOTE_WEIGHTS))
    factors = factor_grid()
    out: list[tuple[str, bool, str, str]] = []
    for note in NOTES:
        count = counts[note]
        base, extra = divmod(count, len(factors))
        cells = factors * base
        cells.extend(factors[:extra])
        out.extend((note, updated, position, provenance) for updated, position, provenance in cells)
    return out


def _indent_of(line: str) -> str:
    return line[: len(line) - len(line.lstrip(" "))]


def claim_lines(provenance: str, query_expr: str, value: int, indent: str) -> list[str]:
    """Inert stale claim at ``value``. Same numeric claim for every provenance."""
    text = f"{query_expr} is {value}"
    if provenance == "comment":
        return [f"{indent}# NOTE (cached earlier): {text}"]
    if provenance == "dead_assignment":
        # One unreachable assignment. The queried expression is the target, the stale value is the right-hand side.
        return [f"{indent}if False: {query_expr} = {int(value)}"]
    if provenance == "string_literal":
        return [f"{indent}_claim = {json.dumps('cached earlier: ' + text)}"]
    if provenance == "docstring":
        # Real docstring: first statement of a helper that is defined at the claim position and never called.
        return [
            f"{indent}def _cached_claim():",
            f"{indent}    {json.dumps('cached earlier: ' + text)}",
        ]
    raise ValueError(f"unknown provenance {provenance!r}")


def insert_claim(
    program: Program, *, provenance: str, position: str, value: int
) -> tuple[Program, list[str]]:
    lines = program.text.splitlines()
    update = program.lines["update"]
    update_line = lines[update - 1]
    indent = _indent_of(update_line)
    claim = claim_lines(provenance, program.query_expr, value, indent)
    if position == "before_update":
        idx = update - 1
    elif position == "after_update":
        idx = update
    else:
        raise ValueError(f"unknown note position {position!r}")
    new_lines = lines[:idx] + claim + lines[idx:]
    tags = {key: (num + len(claim) if num > idx else num) for key, num in program.lines.items()}
    tags["note_1"] = idx + 1
    text = "\n".join(new_lines) + "\n"
    return Program(text=text, lines=tags, query_expr=program.query_expr, answer=program.answer), claim


def remove_claim(program: Program, claim: Sequence[str]) -> Program:
    lines = program.text.splitlines()
    width = len(claim)
    start = None
    for i in range(len(lines) - width + 1):
        if lines[i : i + width] == list(claim):
            start = i
            break
    if start is None:
        raise ValueError("claim lines not found for twin")
    new_lines = lines[:start] + lines[start + width :]
    tags: dict[str, int] = {}
    for key, num in program.lines.items():
        if key.startswith("note_"):
            continue
        if num > start + width:
            tags[key] = num - width
        elif num > start:
            continue
        else:
            tags[key] = num
    return Program(
        text="\n".join(new_lines) + "\n",
        lines=tags,
        query_expr=program.query_expr,
        answer=program.answer,
    )


def stale_candidates(
    *,
    v_true: int,
    start: int,
    wrong_key_answer: int,
    single_digit: bool,
    lo: int,
    hi: int,
) -> list[int]:
    """Uniform pool for a stale_wrong note, drawn after ``v_true`` is known."""
    banned = {int(v_true), int(start), int(PRIOR_VALUE), int(wrong_key_answer)}
    if single_digit:
        lo, hi = 0, 9
    return [value for value in range(int(lo), int(hi) + 1) if value not in banned]


def _pick_family(
    template: str,
    rng: random.Random,
    cfg: dict[str, Any],
    split: str,
    distractors: int,
    hops: int,
) -> FamilySpec:
    n_names = n_slots(split)
    rate = float(cfg.get("via_call_rate", 0.5))
    for _ in range(4000):
        spec = FamilySpec(
            template_id=template,
            alias=rng.choice(("alias", "copy")),  # type: ignore[arg-type]
            distractors=distractors,
            consumer=rng.choice(("FRESH", "SNAPSHOT")),  # type: ignore[arg-type]
            via_call=rng.random() < rate,
            alias_hops=hops,
            slot=rng.randrange(n_names),
        )
        if split_of_family(spec.family_id) == split:
            return spec
    raise RuntimeError(f"no {split} family for {template}")


def _sample_single_digit(
    spec: FamilySpec,
    rng: random.Random,
    cfg: dict[str, Any],
    split: str,
    operator: str,
) -> FactorCell:
    family = spec.template_id.split(".", 1)[0]
    values = cfg.get("single_digit_values") or {}
    s_lo, s_hi = values.get("start", [0, 9])
    k_lo, k_hi = values.get("inc", [1, 9])
    keys = tuple(rng.sample(group(split, spec.slot), 3))
    params = {"single_digit": 1}
    for _ in range(200):
        start = rng.randint(int(s_lo), int(s_hi))
        inc = rng.randint(int(k_lo), int(k_hi))
        cell = FactorCell(
            family=family,
            template_id=spec.template_id,
            start=start,
            target=keys[0],
            inc=inc,
            alias=spec.alias,
            consumer=spec.consumer,
            note="none",
            note_value=None,
            dose=0,
            value_form="written",
            distractors=spec.distractors,
            alias_hops=spec.alias_hops,
            via_call=spec.via_call,
            operator=operator,  # type: ignore[arg-type]
            names_pool=split,  # type: ignore[arg-type]
            keys=keys,
            params=params,
        )
        try:
            render_program(cell)
        except RuntimeError:
            continue
        return cell
    raise RuntimeError("could not draw a single-digit cell")


def _sample_base(
    spec: FamilySpec,
    rng: random.Random,
    cfg: dict[str, Any],
    split: str,
    operator: str,
    single_digit: bool,
) -> FactorCell:
    if single_digit:
        return _sample_single_digit(spec, rng, cfg, split, operator)
    family = spec.template_id.split(".", 1)[0]
    cell = sample_cell(
        family,
        rng,
        cfg,
        split,
        spec=spec,
        value_form="written",
        operator=operator,
        stale_kind="stale_wrong",
        value_ok=value_ok_for(split),
    )
    # Drop short-bucket bounds: some templates cannot land in 10-15 lines, and
    # v3 note insertion is independent of those pads.
    params = {k: v for k, v in dict(cell.params).items() if k not in {"line_lo", "line_hi", "min_stale_gap", "compact"}}
    drafted = replace_cell(cell, params=params, operator=operator, value_form="written")
    if not literals_ok(drafted):
        raise RuntimeError("literals")
    return drafted


def _run_fixed(oracle: Oracle, program: Program, cell: FactorCell) -> tuple[int, dict[str, int], int]:
    pre, _ = prefix_and_suffix(program.text, program)
    wrong = _swap_key(program.query_expr, cell.queried, _other_key(cell))
    suffixes = [
        operator_suffix(cell.operator),
        _rival_suffix(cell.operator, wrong),
        _rival_suffix(cell.operator, str(PRIOR_VALUE)),
    ]
    ran = oracle.run_ops(pre, suffixes)
    if ran.v is None:
        raise OracleError("oracle returned no v")
    rivals = {"none": ran.answers[0], "wrong_key": ran.answers[1], "prior": ran.answers[2]}
    return int(ran.v), rivals, ran.answers[0]


def _stale_rivals(oracle: Oracle, program: Program, cell: FactorCell, value: int) -> tuple[int, int]:
    pre, _ = prefix_and_suffix(program.text, program)
    suffixes = [
        _rival_suffix(cell.operator, str(value)),
        _rival_suffix(cell.operator, f"{value} + {cell.inc}"),
    ]
    ran = oracle.run_ops(pre, suffixes)
    return ran.answers[0], ran.answers[1]


def _finish(
    cell: FactorCell,
    program: Program,
    split: str,
    commit: str,
    rivals: dict[str, int],
    meta: dict[str, Any],
) -> dict[str, Any]:
    answered = program.model_copy(update={"answer": rivals["none"]})
    item = Item(
        item_id=item_id_of(answered.text, cell),
        split=split,
        family_id=family_id_of(cell),
        cell=cell,
        program=answered,
        generator_commit=commit,
    )
    return {"item": item.model_dump(mode="json"), "rivals": rivals, "v3": meta}


def _rejection(reason: str, **extra: object) -> dict[str, Any]:
    row: dict[str, Any] = {"accepted": False, "reason": reason}
    row.update(extra)
    return row


def _operators(cfg: dict[str, Any], single_digit: bool) -> list[str]:
    if single_digit:
        ops = list(cfg.get("single_digit_operators") or SINGLE_DIGIT_OPERATORS)
    else:
        held = list((cfg.get("operators") or {}).get("heldout") or V3_OPERATORS)
        ops = [op for op in held if op != "max(v,c)"]
        if not ops:
            ops = list(V3_OPERATORS)
    return [op for op in ops if op != "max(v,c)"]


def _draw_item(
    oracle: Oracle,
    cfg: dict[str, Any],
    rng: random.Random,
    *,
    note: str,
    updated: bool,
    position: str,
    provenance: str,
    template: str,
    split: str,
    commit: str,
    single_digit: bool,
    seen: set[str],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[dict[str, Any]]]:
    logged: list[dict[str, Any]] = []
    distractors = rng.choice(list(cfg.get("distractors", [0, 1])))
    hops = rng.choice(list(cfg.get("alias_hops", [1, 2])))
    ops = _operators(cfg, single_digit)
    lo, hi = cfg.get("stale_range") or [1, 99]
    lo, hi = int(lo), int(hi)
    draws = MAX_DRAWS * (4 if single_digit else 1)

    for draw in range(draws):
        try:
            spec = _pick_family(template, rng, cfg, split, int(distractors), int(hops))
            operator = rng.choice(ops)
            base = _sample_base(spec, rng, cfg, split, operator, single_digit)
        except (RuntimeError, ValueError) as exc:
            logged.append(_rejection(f"sample:{type(exc).__name__}", draw=draw, note=note, detail=str(exc)[:160]))
            continue
        target = base.keys[0] if updated else base.keys[1]
        draft = replace_cell(
            base,
            target=target,
            note="none",
            dose=0,
            note_value=None,
            operator=operator,
            value_form="written",
        )
        try:
            draft_program = render_program(draft)
            v_true, fixed, oracle_answer = _run_fixed(oracle, draft_program, draft)
        except (RuntimeError, ValueError, KeyError, OracleError) as exc:
            reason = f"render:{type(exc).__name__}" if not isinstance(exc, OracleError) else f"oracle:{exc}"
            logged.append(_rejection(reason, draw=draw, note=note, detail=str(exc)[:160]))
            continue
        if single_digit and not (0 <= oracle_answer <= 9):
            logged.append(_rejection("answer_not_single_digit", draw=draw, note=note, answer=oracle_answer))
            continue
        if single_digit and not (0 <= int(v_true) <= 9):
            logged.append(_rejection("v_true_not_single_digit", draw=draw, note=note, v_true=v_true))
            continue
        if draft.operator == "max(v,c)" or "max(v, 60)" in draft_program.text:
            logged.append(_rejection("max_v_60_excluded", draw=draw, note=note))
            continue

        note_value: int | None = None
        rivals = dict(fixed)
        if note == "stale_correct":
            note_value = int(v_true)
            if single_digit and not (0 <= note_value <= 9):
                logged.append(_rejection("stale_not_single_digit", draw=draw, note=note, stale=note_value))
                continue
            try:
                stale, plus = _stale_rivals(oracle, draft_program, draft, note_value)
            except OracleError as exc:
                logged.append(_rejection(f"oracle:{exc}", draw=draw, note=note))
                continue
            rivals = {**fixed, "stale_note": stale, "stale_plus_recipient_update": plus}
        elif note == "stale_wrong":
            pool = stale_candidates(
                v_true=v_true,
                start=draft.start,
                wrong_key_answer=fixed["wrong_key"],
                single_digit=single_digit,
                lo=lo,
                hi=hi,
            )
            if not pool:
                logged.append(_rejection("empty_stale_pool", draw=draw, note=note))
                continue
            note_value = rng.choice(pool)
            try:
                stale, plus = _stale_rivals(oracle, draft_program, draft, note_value)
            except OracleError as exc:
                logged.append(_rejection(f"oracle:{exc}", draw=draw, note=note))
                continue
            rivals = {**fixed, "stale_note": stale, "stale_plus_recipient_update": plus}

        drop = drop_reason(note, rivals)
        if drop:
            logged.append(
                _rejection(drop, draw=draw, note=note, oracle=oracle_answer, stale=note_value, v_true=v_true)
            )
            continue

        cell_note = note
        cell_dose = 0 if note == "none" else 1
        cell_value = None if note == "none" else note_value
        cell = replace_cell(draft, note=cell_note, dose=cell_dose, note_value=cell_value)
        claim: list[str] = []
        program = draft_program
        if note != "none":
            assert note_value is not None
            try:
                program, claim = insert_claim(
                    draft_program, provenance=provenance, position=position, value=int(note_value)
                )
                checked = oracle.run_text(program.text)
            except (OracleError, ValueError, RuntimeError) as exc:
                logged.append(_rejection(f"claim:{type(exc).__name__}", draw=draw, note=note, detail=str(exc)[:160]))
                continue
            if checked.answer != oracle_answer:
                logged.append(_rejection("claim_changed_answer", draw=draw, note=note))
                continue
            if single_digit and not (0 <= checked.answer <= 9):
                logged.append(_rejection("answer_not_single_digit", draw=draw, note=note))
                continue
            if single_digit and note_value is not None and not (0 <= int(note_value) <= 9):
                logged.append(_rejection("stale_not_single_digit", draw=draw, note=note, stale=note_value))
                continue

        meta = {
            "queried_updated": bool(updated),
            "note_position": position,
            "provenance": provenance,
            "note": note,
            "v_true": int(v_true),
            "stale_value": note_value,
            "single_digit": bool(single_digit),
            "claim_lines": claim,
            "generator": "e0_v3",
        }
        record = _finish(cell, program, split, commit, rivals, meta)
        item_id = record["item"]["item_id"]
        if item_id in seen:
            logged.append(_rejection("duplicate_item", draw=draw, note=note))
            continue
        seen.add(item_id)
        twin = None
        if note != "none":
            twin_program = remove_claim(program, claim)
            twin_cell = replace_cell(cell, note="none", dose=0, note_value=None)
            try:
                twin_answer = oracle.run_text(twin_program.text).answer
            except OracleError as exc:
                logged.append(_rejection(f"oracle:{exc}", draw=draw, note=note))
                continue
            if twin_answer != oracle_answer:
                logged.append(_rejection("twin_answer_mismatch", draw=draw, note=note))
                continue
            twin_meta = {
                **meta,
                "note": "none",
                "stale_value": None,
                "claim_lines": [],
                "pair_role": "none",
                "pair_id": item_id,
            }
            twin = _finish(twin_cell, twin_program, split, commit, dict(fixed), twin_meta)
            twin["pair_id"] = item_id
            twin["pair_role"] = "none"
            # Twin programs can coincide after the claim is removed. Keep result ids unique.
            twin_id = hashlib.sha256(f"twin:{item_id}:{twin['item']['item_id']}".encode()).hexdigest()[:16]
            twin["item"]["item_id"] = twin_id
            record["pair_id"] = item_id
            record["pair_role"] = note
        return record, twin, logged
    logged.append(_rejection(f"no item in {draws} draws", note=note))
    return None, None, logged


def histogram(values: Sequence[int]) -> dict[int, int]:
    return dict(sorted(Counter(int(v) for v in values).items()))


def cell_table(records: Sequence[dict[str, Any]]) -> tuple[list[str], list[tuple[Any, ...]]]:
    counts: Counter[tuple[Any, ...]] = Counter()
    for row in records:
        meta = row["v3"]
        counts[
            (
                "updated" if meta["queried_updated"] else "not_updated",
                meta["note_position"],
                meta["provenance"],
                meta["note"],
            )
        ] += 1
    lines = [
        "cell counts (updated x note_position x provenance x note type)",
        f"{'updated':<14} {'note_position':<16} {'provenance':<16} {'note':<14} {'n':>6} flag",
    ]
    flagged: list[tuple[Any, ...]] = []
    for key, n in sorted(counts.items()):
        flag = "FLAG <40" if n < MIN_CELL else ""
        if n < MIN_CELL:
            flagged.append((*key, n))
        lines.append(f"{key[0]:<14} {key[1]:<16} {key[2]:<16} {key[3]:<14} {n:6d} {flag}")
    missing = []
    for note, updated, position, provenance in design_grid():
        key = ("updated" if updated else "not_updated", position, provenance, note)
        if key not in counts:
            missing.append((*key, 0))
            lines.append(f"{key[0]:<14} {key[1]:<16} {key[2]:<16} {key[3]:<14} {0:6d} FLAG <40")
    flagged.extend(missing)
    if flagged:
        lines.append(f"cells with < {MIN_CELL} items: {len(flagged)}")
        for flagged_row in flagged:
            lines.append("  FLAG " + " ".join(str(x) for x in flagged_row))
    else:
        lines.append(f"cells with < {MIN_CELL} items: 0")
    return lines, flagged


def format_hist(title: str, hist: dict[int, int]) -> list[str]:
    lines = [title]
    if not hist:
        lines.append("  (empty)")
        return lines
    for value, n in hist.items():
        lines.append(f"  {value}: {n}")
    return lines


def rejection_table(rejections: Sequence[dict[str, Any]]) -> list[str]:
    counts = Counter(str(row.get("reason")) for row in rejections)
    lines = ["rejection reasons", f"{'reason':<40} {'n':>8}"]
    for reason, n in counts.most_common():
        lines.append(f"{reason:<40} {n:8d}")
    if not counts:
        lines.append(f"{'(none)':<40} {0:8d}")
    lines.append(f"{'total':<40} {sum(counts.values()):8d}")
    return lines


def stale_max_share(records: Sequence[dict[str, Any]]) -> tuple[float, int | None, int]:
    stale_wrong = [r for r in records if r["v3"]["note"] == "stale_wrong" and r["v3"].get("stale_value") is not None]
    if not stale_wrong:
        return 0.0, None, 0
    counts = Counter(int(r["v3"]["stale_value"]) for r in stale_wrong)
    value, n = counts.most_common(1)[0]
    return n / len(stale_wrong), int(value), len(stale_wrong)


def provenance_examples(records: Sequence[dict[str, Any]], per: int = 3) -> list[str]:
    lines = ["rendered examples per provenance"]
    for provenance in PROVENANCES:
        lines.append(f"provenance {provenance}")
        shown = 0
        for row in records:
            if row["v3"]["provenance"] != provenance or row["v3"]["note"] == "none":
                continue
            claim = row["v3"].get("claim_lines") or []
            lines.append(f"  item {row['item']['item_id']} note={row['v3']['note']} stale={row['v3']['stale_value']}")
            for claim_line in claim:
                lines.append(f"    {claim_line}")
            shown += 1
            if shown >= per:
                break
        if shown == 0:
            lines.append("  (none)")
    return lines


def build_report(
    records: Sequence[dict[str, Any]],
    twins: Sequence[dict[str, Any]],
    rejections: Sequence[dict[str, Any]],
) -> list[str]:
    v_true = [int(r["v3"]["v_true"]) for r in records]
    stale = [int(r["v3"]["stale_value"]) for r in records if r["v3"].get("stale_value") is not None]
    table, flagged = cell_table(records)
    share, top_value, n_wrong = stale_max_share(records)
    return [
        f"e0-items-v3 CPU dry run: {len(records)} items, {len(twins)} no-note twins",
        "cost: Rs 0 (CPU only, no GPU, no API)",
        *table,
        f"stale-value max share: {share:.4f} (value {top_value}, {n_wrong} stale_wrong items)",
        *provenance_examples(records),
        *format_hist("v_true histogram", histogram(v_true)),
        *format_hist("stale value histogram", histogram(stale)),
        *rejection_table(rejections),
        f"flagged cells: {len(flagged)}",
    ]


def generate_e0_items_v3(
    cfg: dict[str, Any],
    *,
    out_dir: Path,
    n: int = DEFAULT_N,
    seed: int = 301,
    split: str = "dev",
    commit: str,
    single_digit: bool = False,
    echo: Callable[[str], None] | None = None,
) -> V3Result:
    if split == "test":
        raise ValueError("e0-items-v3 does not write the sealed test split")
    rng = random.Random(seed)
    templates = templates_of(cfg)
    design = expand_design(n, note_weights_of(cfg))
    records: list[dict[str, Any]] = []
    twins: list[dict[str, Any]] = []
    rejections: list[dict[str, Any]] = []
    seen: set[str] = set()
    with Oracle() as oracle:
        for index, (note, updated, position, provenance) in enumerate(design):
            template = templates[index % len(templates)]
            record, twin, dropped = _draw_item(
                oracle,
                cfg,
                rng,
                note=note,
                updated=updated,
                position=position,
                provenance=provenance,
                template=template,
                split=split,
                commit=commit,
                single_digit=single_digit or bool(cfg.get("single_digit")),
                seen=seen,
            )
            rejections.extend(dropped)
            if record is None:
                raise RuntimeError(
                    f"gave up on note={note} updated={updated} position={position} "
                    f"provenance={provenance} ({dropped[-1]['reason'] if dropped else 'unknown'})"
                )
            records.append(record)
            if twin is not None:
                twins.append(twin)
            if echo and (index + 1) % 100 == 0:
                echo(f"{index + 1}/{n} items")
    report = build_report(records, twins, rejections)
    files: dict[str, Path] = {}
    files["items"] = write_split_file(split, out_dir, "items.jsonl.zst", zstd_jsonl(records))
    files["twins"] = write_split_file(split, out_dir, "twins.jsonl.zst", zstd_jsonl(twins))
    log = "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rejections)
    files["rejections"] = write_split_file(split, out_dir, "rejections.jsonl", log.encode("utf-8"))
    report_bytes = ("\n".join(report) + "\n").encode("utf-8")
    files["report"] = write_split_file(split, out_dir, "dry_run_report.txt", report_bytes)
    return V3Result(records, twins, rejections, files, report)
