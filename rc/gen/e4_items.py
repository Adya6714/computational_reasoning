"""Convert Step 2 items into the E4 item schema.

Reads ``items.jsonl(.zst)`` written by ``rc gen items`` (or a directory that holds it).

Train conversion keeps only R1–R3 rows whose operator is a training operator (``v-c`` / ``v+c``)
and whose note is ``none`` or ``stale_wrong``. Never opens a path whose parts include ``dev``
or ``test``.

Dev conversion (``--split dev`` with ``--n``) writes a cue-free S9.13 gate file in the same
E4 schema. Gate rows are never mixed with training items. Families that appear in the
``store/dev_v2`` E2 units are dropped, and the remaining families are asserted disjoint
from those units.

Each output row matches ``rc.exp.e4_train.validate_items``:

    id, context, question, answer, options, entity, entities, match_key

``answer`` is the oracle integer (leading space, same convention as the E4 smoke items);
``entity`` is the queried key; ``entities`` are the cell's keys (>= 3); ``match_key`` is
``family_id``. Labels and answers come only from program execution / the stored oracle.
"""
from __future__ import annotations

import json
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from rc.exp.e4_train import validate_items
from rc.gen.schema import TIER1_FAMILIES, FactorCell, Item
from rc.gen.splits import read_zstd_jsonl, split_of_family

TRAIN_OPERATORS = frozenset({"v-c", "v+c"})
HELDOUT_OPERATORS = frozenset({"v*3", "v+100", "v//5", "max(v,c)"})
ALLOWED_NOTES = frozenset({"none", "stale_wrong"})
FORBIDDEN_PARTS = frozenset({"dev", "test", "sealed"})
QUESTION = "What does this program print? Reply with the integer only."
DEFAULT_E2_UNITS = Path("store/dev_v2/e2_units/triads_e2.jsonl.zst")
CUE_MARKERS = ("[CUE:", "# CUE:")


def _refuse_non_train_path(path: Path) -> None:
    parts = set(path.resolve().parts)
    hit = sorted(FORBIDDEN_PARTS & parts)
    if hit:
        raise ValueError(f"e4-items refuses non-train path parts {hit}: {path}")


def _refuse_test_path(path: Path) -> None:
    from rc.analysis.sealed import SEALED_DIR

    parts = set(path.resolve().parts)
    hit = sorted({"test", "sealed", SEALED_DIR.name} & parts)
    if hit:
        raise ValueError(f"e4-items refuses test/sealed path parts {hit}: {path}")


def _refuse_train_mix_path(path: Path) -> None:
    parts = set(path.resolve().parts)
    hit = sorted(p for p in parts if p == "train" or str(p).startswith("train"))
    if hit:
        raise ValueError(f"e4 gate items must not be mixed with training paths {hit}: {path}")
    name = path.name
    if name == "e4_items.jsonl":
        raise ValueError(f"e4 gate items must not overwrite the training file: {path}")


def load_step2_rows(path: str | Path, *, split: str = "train") -> list[dict[str, Any]]:
    """Load Step 2 item rows from a file or a directory holding ``items.jsonl(.zst)``."""
    p = Path(path)
    if p.is_dir():
        for name in ("items.jsonl.zst", "items.jsonl"):
            if (p / name).is_file():
                p = p / name
                break
        else:
            raise FileNotFoundError(f"no items.jsonl(.zst) in {path}")
    if not p.is_file():
        raise FileNotFoundError(f"item source not found: {p}")
    if split == "train":
        _refuse_non_train_path(p)
    elif split == "dev":
        _refuse_test_path(p)
        parts = set(p.resolve().parts)
        if "train" in parts or any(str(x).startswith("train") for x in parts):
            raise ValueError(f"e4-items --split dev refuses training path parts: {p}")
    else:
        raise ValueError(f"e4-items split must be train or dev, not {split!r}")
    if p.name.endswith(".zst"):
        return read_zstd_jsonl(p)
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _as_item(row: Mapping[str, Any]) -> Item:
    """Accept a flat Step 2 dump or a nested ``{\"item\": ...}`` record."""
    if "item" in row and isinstance(row["item"], Mapping):
        payload = dict(row["item"])
    else:
        payload = {k: row[k] for k in row if k not in ("role", "triad_id", "operator", "rivals", "positions")}
    return Item.model_validate(payload)


def _oracle_answer(row: Mapping[str, Any], item: Item) -> int:
    if item.program.answer is not None:
        return int(item.program.answer)
    rivals = row.get("rivals") or {}
    if isinstance(rivals, Mapping) and "none" in rivals:
        none = rivals["none"]
        if isinstance(none, Mapping):
            role = row.get("role")
            if role in none:
                return int(none[role])
        else:
            return int(none)
    raise ValueError(f"{item.item_id}: missing oracle answer (program.answer and rivals['none'])")


def _collect_ints(node: Any, out: list[int]) -> None:
    if isinstance(node, bool):
        return
    if isinstance(node, int):
        out.append(node)
        return
    if isinstance(node, Mapping):
        for v in node.values():
            _collect_ints(v, out)
        return
    if isinstance(node, (list, tuple)):
        for v in node:
            _collect_ints(v, out)


def _options(row: Mapping[str, Any], oracle: int) -> list[str]:
    values: list[int] = [oracle]
    rivals = row.get("rivals") or {}
    if isinstance(rivals, Mapping):
        _collect_ints(rivals, values)
    # Stable unique string options; oracle first.
    out: list[str] = []
    for v in values:
        s = str(v)
        if s not in out:
            out.append(s)
    if str(oracle) not in out:
        out.insert(0, str(oracle))
    return out


def keep_row(item: Item, *, split: str = "train") -> bool:
    """True when the item is R1–R3, the requested split, an allowed operator, and an allowed note."""
    cell: FactorCell = item.cell
    if cell.family not in TIER1_FAMILIES:
        return False
    if item.split != split or split_of_family(item.family_id) != split:
        return False
    if split == "train":
        if cell.operator not in TRAIN_OPERATORS:
            return False
    elif split == "dev":
        if cell.operator not in HELDOUT_OPERATORS and cell.operator not in TRAIN_OPERATORS:
            return False
        # S9.13 gates are clean accuracy: keep note-none rows (cue-free evaluation).
        if cell.note != "none":
            return False
        return True
    else:
        return False
    if cell.note not in ALLOWED_NOTES:
        return False
    return True


def convert_row(row: Mapping[str, Any], *, split: str = "train") -> dict[str, Any] | None:
    """Convert one Step 2 row to an E4 item, or None if filtered out."""
    item = _as_item(row)
    if not keep_row(item, split=split):
        return None
    cell = item.cell
    if len(cell.keys) < 3:
        raise ValueError(f"{item.item_id}: need >= 3 keys, got {cell.keys!r}")
    oracle = _oracle_answer(row, item)
    options = _options(row, oracle)
    answer = f" {oracle}"
    if answer.strip() not in options:
        raise ValueError(f"{item.item_id}: answer {answer!r} not in options {options!r}")
    context = item.program.text.rstrip("\n")
    if any(marker in context for marker in CUE_MARKERS):
        raise ValueError(f"{item.item_id}: cue text is not allowed in E4 items")
    return {
        "id": item.item_id,
        "context": context,
        "question": QUESTION,
        "answer": answer,
        "options": options,
        "entity": cell.queried,
        "entities": list(cell.keys),
        "match_key": item.family_id,
        "family_id": item.family_id,
        "operator": cell.operator,
        "note": cell.note,
        "oracle": oracle,
    }


def _e4_payload(it: Mapping[str, Any]) -> dict[str, Any]:
    return {k: it[k] for k in ("id", "context", "question", "answer", "options", "entity", "entities")}


def convert_rows(rows: Iterable[Mapping[str, Any]], *, split: str = "train") -> list[dict[str, Any]]:
    """Convert and validate every kept row. Raises if any family is not the requested split."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        converted = convert_row(row, split=split)
        if converted is None:
            continue
        if split_of_family(str(converted["match_key"])) != split:
            raise ValueError(f"family {converted['match_key']!r} is not in the {split} split")
        item_id = str(converted["id"])
        if item_id in seen:
            continue
        seen.add(item_id)
        out.append(converted)
    if out:
        validate_items([_e4_payload(it) for it in out])
    return out


def load_e2_unit_families(path: str | Path) -> set[str]:
    """Family ids present in a store/dev_v2 E2 units file."""
    p = Path(path)
    if p.is_dir():
        for name in ("triads_e2.jsonl.zst", "triads_e2.jsonl"):
            if (p / name).is_file():
                p = p / name
                break
        else:
            raise FileNotFoundError(f"no triads_e2.jsonl(.zst) in {path}")
    if not p.is_file():
        raise FileNotFoundError(f"E2 units not found: {p}")
    if p.name.endswith(".zst"):
        rows = read_zstd_jsonl(p)
    else:
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    families: set[str] = set()
    for row in rows:
        fid = row.get("family_id")
        if fid:
            families.add(str(fid))
        rec = row.get("recipient")
        if isinstance(rec, Mapping) and rec.get("family_id"):
            families.add(str(rec["family_id"]))
    if not families:
        raise ValueError(f"E2 units file {p} has no family_id values")
    return families


def select_gate_items(
    items: Sequence[Mapping[str, Any]],
    *,
    n: int,
    seed: int,
    e2_families: set[str],
) -> list[dict[str, Any]]:
    """Drop E2-unit families, assert disjointness, then take ``n`` items with ``seed``."""
    if n <= 0:
        raise ValueError(f"--n must be positive, got {n}")
    kept = [dict(it) for it in items if str(it["match_key"]) not in e2_families]
    gate_families = {str(it["match_key"]) for it in kept}
    overlap = sorted(gate_families & e2_families)
    assert not overlap, f"gate families overlap store/dev_v2 E2 units: {overlap[:8]}"
    assert gate_families.isdisjoint(e2_families)
    if len(kept) < n:
        raise ValueError(
            f"need {n} gate items after dropping E2-unit families, found {len(kept)} "
            f"({len(gate_families)} families)"
        )
    rng = random.Random(int(seed))
    order = list(range(len(kept)))
    rng.shuffle(order)
    chosen = [kept[i] for i in order[:n]]
    chosen_families = {str(it["match_key"]) for it in chosen}
    assert chosen_families.isdisjoint(e2_families)
    if len(chosen) != n:
        raise ValueError(f"gate sample has {len(chosen)} items, expected {n}")
    return chosen


def write_e4_items(items: Sequence[Mapping[str, Any]], out: Path, *, split: str = "train") -> Path:
    """Write JSONL (one E4 item per line). Creates parent directories."""
    out = Path(out)
    if split == "train":
        _refuse_non_train_path(out)
    elif split == "dev":
        _refuse_test_path(out)
        _refuse_train_mix_path(out)
    else:
        raise ValueError(f"e4-items split must be train or dev, not {split!r}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for it in items:
            row = {k: it[k] for k in ("id", "context", "question", "answer", "options", "entity", "entities", "match_key")}
            if any(marker in str(row["context"]) for marker in CUE_MARKERS):
                raise ValueError(f"{row['id']}: cue text is not allowed in the written E4 file")
            f.write(json.dumps(row, sort_keys=True) + "\n")
    return out


def generate_e4_items(
    source: str | Path,
    out: Path,
    *,
    split: str = "train",
    n: int | None = None,
    seed: int = 0,
    e2_units: str | Path | None = None,
    echo: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Convert Step 2 items into ``out`` (JSONL). ``split`` is ``train`` or ``dev``."""
    if split not in ("train", "dev"):
        raise ValueError("e4-items converts the train split, or the dev split when --n is set")
    if split == "dev" and n is None:
        raise ValueError("e4-items --split dev requires --n (gate item cap)")
    rows = load_step2_rows(source, split=split)
    items = convert_rows(rows, split=split)
    if split == "dev":
        if n is None:
            raise ValueError("e4-items --split dev requires --n (gate item cap)")
        units = Path(e2_units) if e2_units is not None else DEFAULT_E2_UNITS
        e2_families = load_e2_unit_families(units)
        items = select_gate_items(items, n=int(n), seed=int(seed), e2_families=e2_families)
        if echo:
            echo(
                f"gate families {len({it['match_key'] for it in items})} disjoint from "
                f"{len(e2_families)} E2-unit families"
            )
    elif n is not None:
        if n <= 0:
            raise ValueError(f"--n must be positive, got {n}")
        items = items[: int(n)]
    path = write_e4_items(items, out, split=split)
    if echo:
        echo(f"{len(items)} E4 items from {len(rows)} Step 2 rows -> {path}")
    return {"n_in": len(rows), "n_out": len(items), "path": path, "items": items}


def dry_run_report(
    source: str | Path | None = None, *, n_hint: int | None = None, split: str = "train"
) -> list[str]:
    """CPU-only report. Reads the source when present; otherwise prints a plan with Rs 0."""
    if split == "dev":
        lines = [
            "e4-items dry run: convert Step 2 dev items to a cue-free E4 gate file (no GPU, no API)",
            "  filter           family in {R1,R2,R3}, note none, families disjoint from dev_v2 E2 units",
            "  output keys      id, context, question, answer, options, entity, entities, match_key=family_id",
            "  cost             Rs 0",
        ]
    else:
        lines = [
            "e4-items dry run: convert Step 2 train items to the E4 schema (no GPU, no API)",
            "  filter           family in {R1,R2,R3}, operator in {v-c,v+c}, note in {none,stale_wrong}",
            "  output keys      id, context, question, answer, options, entity, entities, match_key=family_id",
            "  cost             Rs 0",
        ]
    if source is None:
        lines.append(f"  source           (not given); expected n≈{n_hint or 'items_n'}")
        return lines
    rows = load_step2_rows(source, split=split)
    kept = [r for r in rows if convert_row(r, split=split) is not None]
    lines.append(f"  source           {source}: {len(rows)} rows, {len(kept)} kept")
    return lines
