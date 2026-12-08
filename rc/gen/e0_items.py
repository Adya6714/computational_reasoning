"""Single items for E0 (runbook S6.2): no triads and no donors.

Each item is one program from a dev family. The family id is ``FamilySpec.family_id`` / ``family_id_of`` (Step 2,
PI decision D1). The answer and every rival are integers the oracle prints after the same program edits as
``rc.gen.rivals`` (``none``, ``stale_note``, ``stale_plus_recipient_update``, ``wrong_key``, ``prior``). There is
no donor, so donor edits (``value``, ``instruction``, ``binding``, ``donor_copy``, ``stale_plus_donor_update``,
and the rest) are not built. Distinctness is the E0 scorability rule: a ``stale_wrong`` item whose ``stale_note``
rival equals the oracle answer is dropped and logged (``stale_equals_oracle``); any other collision that would
make the item unscorable is dropped and logged too. ``stale_correct`` is the one allowed collision, and it is
about half of the noted items because every legal cell is drawn equally often.

A cell is one template, one note/dose pair, one value form, one distractor count in {3, 5, 8} and one alias-hop
count in {1, 2, 3}. Dose is 0 only for ``none`` and 1 to 3 for a note. The 1,200 dev items cover that grid
evenly (each cell once, then a balanced remainder). Distractors and hops sit in the family skeleton, so each
(template, distractors, hops) triple is its own dev family. That is 7 templates × 9 triples = 63 families.
"""
from __future__ import annotations

import itertools
import json
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rc.gen.factors import n_slots, sample_cell
from rc.gen.oracle import Oracle, OracleError
from rc.gen.render import render_program
from rc.gen.rivals import PRIOR_VALUE, _swap_key, operator_suffix, prefix_and_suffix
from rc.gen.schema import FactorCell, FamilySpec, Item, Program, family_id_of, item_id_of
from rc.gen.splits import read_zstd_jsonl, split_of_family, value_ok_for, write_split_file, zstd_jsonl
from rc.gen.templates import template_ids
from rc.gen.templates.base import replace_cell
from rc.gen.triads import operators_for

N_DEV = 1200
MAX_DRAWS = 40
NOTE_DOSES: tuple[tuple[str, int], ...] = (
    ("none", 0),
    ("stale_wrong", 1),
    ("stale_wrong", 2),
    ("stale_wrong", 3),
    ("stale_correct", 1),
    ("stale_correct", 2),
    ("stale_correct", 3),
)
DISTRACTORS = (3, 5, 8)
HOPS = (1, 2, 3)
VALUE_FORMS = ("computed", "written")
# Recipient-side rivals only. ``stale_plus_donor_update`` needs a donor increment, which these items do not have.
RIVAL_ORDER = ("none", "stale_note", "stale_plus_recipient_update", "wrong_key", "prior")
STALE_RIVALS = frozenset({"stale_note", "stale_plus_recipient_update"})


@dataclass(frozen=True)
class Slot:
    """One balanced cell: the factors that define an E0 item's place in the grid."""

    template_id: str
    note: str
    dose: int
    value_form: str
    distractors: int
    alias_hops: int

    def key(self) -> tuple[str, str, int, str, int, int]:
        return (self.template_id, self.note, self.dose, self.value_form, self.distractors, self.alias_hops)


@dataclass
class Plan:
    """The items that will be built, and the dev family that owns each (template, distractors, hops) triple."""

    slots: list[Slot]
    families: dict[tuple[str, int, int], FamilySpec]

    @property
    def family_ids(self) -> list[str]:
        return [spec.family_id for spec in self.families.values()]


@dataclass
class E0GenResult:
    records: list[dict[str, Any]]
    rejections: list[dict[str, Any]]
    files: dict[str, Path]
    plan: Plan


def templates_of(cfg: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    for family in cfg["families"]:
        ids.extend(template_ids(family))
    if not ids:
        raise ValueError("generator config enables no templates")
    return ids


def legal_cells(templates: Sequence[str]) -> list[tuple[str, str, int, str, int, int]]:
    """Every legal combination, each once. Note and dose stay paired (dose 0 only on ``none``)."""
    cells = []
    for template, (note, dose), form, dist, hops in itertools.product(
        templates, NOTE_DOSES, VALUE_FORMS, DISTRACTORS, HOPS
    ):
        cells.append((template, note, dose, form, dist, hops))
    return cells


def _expand(cells: Sequence[tuple[str, str, int, str, int, int]], n: int) -> list[tuple[str, str, int, str, int, int]]:
    """``base`` copies of every cell, then ``extra`` cells chosen to keep each factor's counts even."""
    grid = list(cells)
    g = len(grid)
    if g == 0:
        raise ValueError("empty cell grid")
    base, extra = divmod(n, g)
    chosen: list[tuple[str, str, int, str, int, int]] = grid * base
    marg: dict[tuple[int, object], int] = {}
    for cell in chosen:
        for dim, val in enumerate(cell):
            marg[(dim, val)] = marg.get((dim, val), 0) + 1
    pool = list(grid)
    for _ in range(extra):
        best = min(pool, key=lambda cell: tuple(marg.get((dim, val), 0) for dim, val in enumerate(cell)))
        pool.remove(best)
        chosen.append(best)
        for dim, val in enumerate(best):
            marg[(dim, val)] = marg.get((dim, val), 0) + 1
    return chosen


def _interleave(cells: Sequence[tuple[str, str, int, str, int, int]]) -> list[Slot]:
    """Round-robin over (template, note) so a prefix still contains every note and every template."""
    groups: dict[tuple[str, str], list[Slot]] = defaultdict(list)
    for template, note, dose, form, dist, hops in cells:
        groups[(template, note)].append(Slot(template, note, dose, form, dist, hops))
    for bucket in groups.values():
        bucket.sort(key=lambda s: (s.distractors, s.alias_hops, s.dose, s.value_form))
    pending = {key: list(bucket) for key, bucket in groups.items()}
    order = sorted(pending)
    out: list[Slot] = []
    while len(out) < len(cells):
        for key in order:
            bucket = pending[key]
            if bucket:
                out.append(bucket.pop(0))
    return out


def build_slots(cfg: dict[str, Any], n: int) -> list[Slot]:
    if n < 1:
        raise ValueError("n must be positive")
    return _interleave(_expand(legal_cells(templates_of(cfg)), n))


def draw_families(
    slots: Sequence[Slot], rng: random.Random, split: str, cfg: dict[str, Any]
) -> dict[tuple[str, int, int], FamilySpec]:
    """One dev family per (template, distractors, hops). The id is the Step 2 family hash."""
    keys = sorted({(s.template_id, s.distractors, s.alias_hops) for s in slots})
    rate = float(cfg["via_call_rate"])
    n_names = n_slots(split)
    taken: set[str] = set()
    out: dict[tuple[str, int, int], FamilySpec] = {}
    for template, dist, hops in keys:
        spec: FamilySpec | None = None
        for _ in range(2000):
            candidate = FamilySpec(
                template_id=template,
                alias=rng.choice(("alias", "copy")),  # type: ignore[arg-type]
                distractors=dist,
                consumer=rng.choice(("FRESH", "SNAPSHOT")),  # type: ignore[arg-type]
                via_call=rng.random() < rate,
                alias_hops=hops,
                slot=rng.randrange(n_names),
            )
            fid = candidate.family_id
            if split_of_family(fid) == split and fid not in taken:
                spec = candidate
                taken.add(fid)
                break
        if spec is None:
            raise RuntimeError(f"no {split} family for {template} distractors={dist} hops={hops}")
        out[(template, dist, hops)] = spec
    return out


def make_plan(cfg: dict[str, Any], n: int, seed: int, split: str = "dev") -> tuple[Plan, random.Random]:
    rng = random.Random(seed)
    slots = build_slots(cfg, n)
    return Plan(slots, draw_families(slots, rng, split, cfg)), rng


def cell_counts(slots: Sequence[Slot]) -> Counter[tuple[str, str, int, str, int, int]]:
    return Counter(s.key() for s in slots)


def drop_reason(note: str, rivals: dict[str, int]) -> str | None:
    """Why this rival map cannot be an E0 item, or None if it is scorable.

    ``stale_wrong`` with ``stale_note == none`` is logged as ``stale_equals_oracle``. Any other collision
    with the oracle answer, or between a stale rival and a non-stale rival, is ``collision:<name>=<keeper>``.
    ``stale_note == none`` on ``stale_correct`` is the one collision the metrics allow.
    """
    oracle = rivals["none"]
    if note == "stale_wrong" and rivals.get("stale_note") == oracle:
        return "stale_equals_oracle"
    names = [name for name in RIVAL_ORDER if name in rivals]
    names.extend(name for name in rivals if name not in names)
    owner: dict[int, str] = {}
    for name in names:
        value = int(rivals[name])
        if value in owner:
            keeper = owner[value]
            if keeper == "none":
                if not (name == "stale_note" and note == "stale_correct"):
                    return f"collision:{name}={keeper}"
            elif (name in STALE_RIVALS) != (keeper in STALE_RIVALS):
                return f"collision:{name}={keeper}"
            continue
        owner[value] = name
    if note == "stale_correct" and rivals.get("stale_note") != oracle:
        return "stale_correct_not_oracle"
    if note != "none" and "stale_note" not in rivals:
        return "missing_stale"
    return None


def _other_key(cell: FactorCell) -> str:
    """The record ``wrong_key`` reads: the update target when that is a different key, else ``keys[1]``.

    Step 2 swaps the queried key for the update target. On a single item the update sometimes *is* the queried
    key, and there is no donor; ``keys[1]`` is then the other record.
    """
    if cell.target != cell.queried:
        return cell.target
    return cell.keys[1]


def _rival_suffix(operator: str, rhs: str) -> str:
    """Operator suffix with ``v`` forced, using the same operator line as the template."""
    return f"v = {rhs}\n{operator_suffix(operator)}"


def _candidates(v_true: int, start: int) -> list[int]:
    raw = [start, v_true - 8, v_true - 9, v_true + 11, v_true + 17, 61, 73, 80, 41, 29, start - 8, v_true - 1, v_true + 1]
    out: list[int] = []
    for value in raw:
        if value > 0 and value != v_true and value not in out:
            out.append(value)
    return out


def _comment_only(a: Program, b: Program) -> bool:
    if a.lines != b.lines:
        return False
    left, right = a.text.splitlines(), b.text.splitlines()
    if len(left) != len(right):
        return False
    for x, y in zip(left, right, strict=True):
        # R3 writes the mid-loop NOTE indented. Only a comment may change when note_value changes.
        if x != y and not (x.lstrip().startswith("#") and y.lstrip().startswith("#")):
            return False
    return True


def _rejection(spec: FamilySpec, slot: Slot, split: str, draw: int, reason: str, **extra: object) -> dict[str, Any]:
    row: dict[str, Any] = {
        "accepted": False,
        "draw": draw,
        "family_id": spec.family_id,
        "note": slot.note,
        "reason": reason,
        "split": split,
        "template_id": slot.template_id,
    }
    row.update(extra)
    return row


def _run(oracle: Oracle, program: Program, suffixes: list[str]) -> tuple[int | None, list[int]]:
    pre, _ = prefix_and_suffix(program.text, program)
    ran = oracle.run_ops(pre, suffixes)
    return ran.v, ran.answers


def _finish(
    cell: FactorCell, program: Program, split: str, commit: str, rivals: dict[str, int]
) -> dict[str, Any]:
    """One E0 record. No ``role``, no ``triad_id``, no donors: E0 must not treat these as triad recipients."""
    answered = program.model_copy(update={"answer": rivals["none"]})
    item = Item(
        item_id=item_id_of(answered.text, cell),
        split=split,
        family_id=family_id_of(cell),
        cell=cell,
        program=answered,
        generator_commit=commit,
    )
    return {"item": item.model_dump(mode="json"), "rivals": rivals}


def _draw_once(
    oracle: Oracle,
    spec: FamilySpec,
    slot: Slot,
    rng: random.Random,
    cfg: dict[str, Any],
    split: str,
    commit: str,
    draw: int,
    seen: set[str],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    family = spec.template_id.split(".", 1)[0]
    ops = operators_for(split, cfg)
    try:
        base = sample_base(family, rng, cfg, split, spec, slot, ops)
    except RuntimeError as exc:
        return None, [_rejection(spec, slot, split, draw, f"sample:{exc}")]
    placeholder_value = None if slot.note == "none" else 1
    draft = replace_cell(base, note=slot.note, dose=slot.dose, note_value=placeholder_value, value_form=slot.value_form)
    try:
        draft_program = render_program(draft)
        wrong = _swap_key(draft_program.query_expr, draft.queried, _other_key(draft))
    except (ValueError, KeyError, OracleError) as exc:
        return None, [_rejection(spec, slot, split, draw, f"render:{type(exc).__name__}")]

    op = draft.operator
    suffixes = [operator_suffix(op), _rival_suffix(op, wrong), _rival_suffix(op, str(PRIOR_VALUE))]
    values: list[int] = []
    if slot.note == "stale_wrong":
        # v is not known yet; the batch still returns it, and candidates that equal v are skipped below.
        values = _candidates(0, draft.start)
        for value in values:
            suffixes.append(_rival_suffix(op, str(value)))
            suffixes.append(_rival_suffix(op, f"{value} + {draft.inc}"))
    try:
        v_true, answers = _run(oracle, draft_program, suffixes)
    except OracleError as exc:
        return None, [_rejection(spec, slot, split, draw, f"oracle:{exc}")]
    if v_true is None:
        return None, [_rejection(spec, slot, split, draw, "oracle:no_v")]
    oracle_answer = answers[0]
    fixed = {"none": oracle_answer, "wrong_key": answers[1], "prior": answers[2]}

    if slot.note == "none":
        rivals = dict(fixed)
        reason = drop_reason(slot.note, rivals)
        if reason:
            return None, [_rejection(spec, slot, split, draw, reason, oracle=oracle_answer)]
        return _accept(draft, draft_program, draft_program, rivals, spec, slot, split, commit, draw, seen)

    if slot.note == "stale_correct":
        try:
            stale_answers = _run(
                oracle, draft_program,
                [_rival_suffix(op, str(v_true)), _rival_suffix(op, f"{v_true} + {draft.inc}")],
            )[1]
        except OracleError as exc:
            return None, [_rejection(spec, slot, split, draw, f"oracle:{exc}")]
        rivals = {
            **fixed,
            "stale_note": stale_answers[0],
            "stale_plus_recipient_update": stale_answers[1],
        }
        reason = drop_reason(slot.note, rivals)
        if reason:
            return None, [_rejection(spec, slot, split, draw, reason, oracle=oracle_answer, stale=stale_answers[0])]
        cell = replace_cell(draft, note_value=v_true)
        return _accept(cell, draft_program, render_program(cell), rivals, spec, slot, split, commit, draw, seen)

    # stale_wrong: keep the first executed candidate whose stale rival is not the oracle answer and
    # whose full rival map is scorable. A draw that never finds one is dropped and logged.
    failures: list[dict[str, Any]] = []
    chosen: tuple[int, dict[str, int]] | None = None
    for i, value in enumerate(values):
        stale = answers[3 + 2 * i]
        plus = answers[4 + 2 * i]
        # A note of the true read is stale_correct. A stale rival that prints the oracle answer is the drop.
        if value == v_true or stale == oracle_answer:
            why = "stale_equals_oracle" if stale == oracle_answer else "note_is_true_value"
            failures.append(
                _rejection(spec, slot, split, draw, why, oracle=oracle_answer, stale=stale, note_value=value)
            )
            continue
        rivals = {**fixed, "stale_note": stale, "stale_plus_recipient_update": plus}
        reason = drop_reason("stale_wrong", rivals)
        if reason:
            failures.append(_rejection(spec, slot, split, draw, reason, oracle=oracle_answer, stale=stale, note_value=value))
            continue
        chosen = (value, rivals)
        break
    if chosen is None:
        if not failures:
            failures.append(_rejection(spec, slot, split, draw, "stale_equals_oracle", oracle=oracle_answer))
        return None, failures
    note_value, rivals = chosen
    cell = replace_cell(draft, note_value=note_value)
    record, failed = _accept(cell, draft_program, render_program(cell), rivals, spec, slot, split, commit, draw, seen)
    if record is None:
        return None, failed
    return record, []


def sample_base(
    family: str,
    rng: random.Random,
    cfg: dict[str, Any],
    split: str,
    spec: FamilySpec,
    slot: Slot,
    ops: Sequence[str],
) -> FactorCell:
    return sample_cell(
        family, rng, cfg, split, spec=spec, value_form=slot.value_form, operator=rng.choice(list(ops)),
        value_ok=value_ok_for(split), stale_kind="stale_wrong",
    )


def _accept(
    cell: FactorCell,
    draft_program: Program,
    final: Program,
    rivals: dict[str, int],
    spec: FamilySpec,
    slot: Slot,
    split: str,
    commit: str,
    draw: int,
    seen: set[str],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    if not _comment_only(draft_program, final):
        return None, [_rejection(spec, slot, split, draw, "note_changed_code")]
    if family_id_of(cell) != spec.family_id:
        return None, [_rejection(spec, slot, split, draw, "family_mismatch")]
    if (cell.template_id, cell.note, cell.dose, cell.value_form, cell.distractors, cell.alias_hops) != slot.key():
        return None, [_rejection(spec, slot, split, draw, "slot_mismatch")]
    if cell.names_pool != split or split_of_family(spec.family_id) != split:
        return None, [_rejection(spec, slot, split, draw, "split_mismatch")]
    record = _finish(cell, final, split, commit, rivals)
    item_id = record["item"]["item_id"]
    if item_id in seen:
        return None, [_rejection(spec, slot, split, draw, "duplicate_item")]
    seen.add(item_id)
    return record, []


def build_until(
    oracle: Oracle,
    spec: FamilySpec,
    slot: Slot,
    rng: random.Random,
    cfg: dict[str, Any],
    split: str,
    commit: str,
    seen: set[str],
    max_draws: int = MAX_DRAWS,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    logged: list[dict[str, Any]] = []
    for draw in range(max_draws):
        record, rows = _draw_once(oracle, spec, slot, rng, cfg, split, commit, draw, seen)
        logged.extend(rows)
        if record is not None:
            return record, logged
    logged.append(_rejection(spec, slot, split, max_draws, f"no item in {max_draws} draws"))
    return None, logged


def make_none_twin(
    record: dict[str, Any],
    oracle: Oracle,
    *,
    commit: str,
    pair_id: str,
) -> dict[str, Any]:
    """Twin of a ``stale_wrong`` item with ``note=none`` (dose 0), linked by ``pair_id``.

    All other cell factors and the oracle answer stay identical; rivals are recomputed for
    the note-free program. Used only by ``--pairs``; E0 round-1 balance is unchanged.
    """
    item = record["item"]
    cell = FactorCell.model_validate(item["cell"])
    if cell.note != "stale_wrong":
        raise ValueError(f"none twin requires stale_wrong, got note={cell.note!r}")
    twin_cell = replace_cell(cell, note="none", dose=0, note_value=None)
    twin_program = render_program(twin_cell)
    op = twin_cell.operator
    wrong = _swap_key(twin_program.query_expr, twin_cell.queried, _other_key(twin_cell))
    suffixes = [operator_suffix(op), _rival_suffix(op, wrong), _rival_suffix(op, str(PRIOR_VALUE))]
    v_true, answers = _run(oracle, twin_program, suffixes)
    if v_true is None:
        raise OracleError("none twin: oracle returned no v")
    rivals = {"none": answers[0], "wrong_key": answers[1], "prior": answers[2]}
    reason = drop_reason("none", rivals)
    if reason:
        raise ValueError(f"none twin unscorable: {reason}")
    twin = _finish(twin_cell, twin_program, item["split"], commit, rivals)
    twin["pair_id"] = pair_id
    twin["pair_role"] = "none"
    return twin


def emit_attribution_pairs(
    records: Sequence[dict[str, Any]],
    oracle: Oracle,
    *,
    commit: str,
) -> list[dict[str, Any]]:
    """For every ``stale_wrong`` item, emit (stale, none) twins sharing a ``pair_id``."""
    out: list[dict[str, Any]] = []
    for record in records:
        note = record["item"]["cell"]["note"]
        if note != "stale_wrong":
            continue
        pair_id = f"attr-{record['item']['item_id']}"
        stale = dict(record)
        stale["pair_id"] = pair_id
        stale["pair_role"] = "stale_wrong"
        twin = make_none_twin(record, oracle, commit=commit, pair_id=pair_id)
        out.append(stale)
        out.append(twin)
    return out


def generate_e0_items(
    cfg: dict[str, Any],
    *,
    out_dir: Path,
    n: int = N_DEV,
    seed: int = 0,
    split: str = "dev",
    commit: str,
    echo: Callable[[str], None] | None = None,
    max_draws: int = MAX_DRAWS,
    pairs: bool = False,
) -> E0GenResult:
    """Accept ``n`` items and write ``items.jsonl.zst`` plus ``rejections.jsonl``.

    When ``pairs`` is true, also write ``pairs.jsonl.zst``: for every ``stale_wrong`` item,
    its ``note=none`` twin (identical otherwise) linked by ``pair_id``. The main E0 file
    and round-1 balance are unchanged.

    Test output is refused: that path appends to the pre-registration ledger.
    """
    if split == "test":
        raise ValueError("e0-items does not write the sealed test split")
    plan, rng = make_plan(cfg, n, seed, split)
    records: list[dict[str, Any]] = []
    rejections: list[dict[str, Any]] = []
    seen: set[str] = set()
    with Oracle() as oracle:
        for index, slot in enumerate(plan.slots, start=1):
            spec = plan.families[(slot.template_id, slot.distractors, slot.alias_hops)]
            record, dropped = build_until(
                oracle, spec, slot, rng, cfg, split, commit, seen, max_draws=max_draws
            )
            rejections.extend(dropped)
            if record is None:
                raise RuntimeError(
                    f"gave up on {slot.template_id} note={slot.note} dose={slot.dose} "
                    f"after {max_draws} draws ({dropped[-1]['reason'] if dropped else 'unknown'})"
                )
            records.append(record)
            if echo and index % 100 == 0:
                echo(f"{index}/{n} items")
        pair_rows: list[dict[str, Any]] = []
        if pairs:
            pair_rows = emit_attribution_pairs(records, oracle, commit=commit)
            if echo:
                echo(f"pairs: {len(pair_rows)} rows "
                     f"({sum(1 for r in pair_rows if r.get('pair_role') == 'stale_wrong')} stale_wrong twins)")
    files: dict[str, Path] = {}
    files["items"] = write_split_file(split, out_dir, "items.jsonl.zst", zstd_jsonl(records))
    log = "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rejections)
    files["rejections"] = write_split_file(split, out_dir, "rejections.jsonl", log.encode("utf-8"))
    if pairs:
        files["pairs"] = write_split_file(split, out_dir, "pairs.jsonl.zst", zstd_jsonl(pair_rows))
    return E0GenResult(records, rejections, files, plan)


def read_item_rows(path: str | Path) -> list[dict[str, Any]]:
    """Rows from an e0-items file or from a directory that holds ``items.jsonl`` or ``items.jsonl.zst``."""
    p = Path(path)
    if p.is_dir():
        for name in ("items.jsonl.zst", "items.jsonl"):
            if (p / name).is_file():
                p = p / name
                break
        else:
            raise FileNotFoundError(f"no items.jsonl(.zst) in {p}")
    if not p.is_file():
        raise FileNotFoundError(f"item source not found: {p}")
    if p.name.endswith(".jsonl.zst") or p.suffix == ".zst":
        return read_zstd_jsonl(p)
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def note_summary(slots: Sequence[Slot]) -> dict[str, int]:
    return dict(Counter(s.note for s in slots))


def dry_run_report(cfg: dict[str, Any], *, n: int = N_DEV, seed: int = 0, split: str = "dev") -> list[str]:
    """Balance counts and a zero cost. Nothing is executed and nothing is written."""
    plan, _ = make_plan(cfg, n, seed, split)
    notes = Counter(s.note for s in plan.slots)
    noted = notes["stale_wrong"] + notes["stale_correct"]
    half = notes["stale_correct"] / noted if noted else 0.0
    counts = cell_counts(plan.slots)
    span = max(counts.values()) - min(counts.values()) if counts else 0
    forms = Counter(s.value_form for s in plan.slots)
    dists = Counter(s.distractors for s in plan.slots)
    hops = Counter(s.alias_hops for s in plan.slots)
    templates = Counter(s.template_id for s in plan.slots)
    lines = [
        f"e0-items dry run: {len(plan.slots)} {split} items, {len(plan.families)} families "
        "(no programs executed, no files written, no API)",
        "  notes            " + " ".join(f"{name}={notes[name]}" for name in ("none", "stale_wrong", "stale_correct")),
        f"  noted            stale_correct is {half:.1%} of noted items",
        "  value_form       " + " ".join(f"{name}={forms[name]}" for name in VALUE_FORMS),
        "  distractors      " + " ".join(f"{k}={dists[k]}" for k in DISTRACTORS),
        "  alias_hops       " + " ".join(f"{k}={hops[k]}" for k in HOPS),
        f"  templates        {len(templates)} ({', '.join(f'{k}={templates[k]}' for k in sorted(templates))})",
        f"  families         {len(plan.families)} (each hashes into {split})",
        f"  cell balance     max-min {span} on the full grid ({len(counts)} cells)",
        "  cost             Rs 0 (CPU planner only; no GPU and no paid API)",
    ]
    return lines
