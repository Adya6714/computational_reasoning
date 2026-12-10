"""Convert Step 2 TRAIN-split items into the E4 training item schema.

Reads ``items.jsonl(.zst)`` written by ``rc gen items --split train`` (or a directory that
holds it). Keeps only R1–R3 rows whose operator is a training operator (``v-c`` / ``v+c``)
and whose note is ``none`` or ``stale_wrong``. Never opens a path whose parts include ``dev``
or ``test``.

Each output row matches ``rc.exp.e4_train.validate_items``:

    id, context, question, answer, options, entity, entities, match_key

``answer`` is the oracle integer (leading space, same convention as the E4 smoke items);
``entity`` is the queried key; ``entities`` are the cell's keys (>= 3); ``match_key`` is
``family_id``. Labels and answers come only from program execution / the stored oracle.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from rc.exp.e4_train import validate_items
from rc.gen.schema import TIER1_FAMILIES, FactorCell, Item
from rc.gen.splits import read_zstd_jsonl, split_of_family

TRAIN_OPERATORS = frozenset({"v-c", "v+c"})
ALLOWED_NOTES = frozenset({"none", "stale_wrong"})
FORBIDDEN_PARTS = frozenset({"dev", "test", "sealed"})
QUESTION = "What does this program print? Reply with the integer only."


def _refuse_non_train_path(path: Path) -> None:
    parts = set(path.resolve().parts)
    hit = sorted(FORBIDDEN_PARTS & parts)
    if hit:
        raise ValueError(f"e4-items refuses non-train path parts {hit}: {path}")


def load_step2_rows(path: str | Path) -> list[dict[str, Any]]:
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
    _refuse_non_train_path(p)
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


def keep_row(item: Item) -> bool:
    """True when the item is R1–R3, train-split, training operator, and an allowed note."""
    cell: FactorCell = item.cell
    if cell.family not in TIER1_FAMILIES:
        return False
    if item.split != "train" or split_of_family(item.family_id) != "train":
        return False
    if cell.operator not in TRAIN_OPERATORS:
        return False
    if cell.note not in ALLOWED_NOTES:
        return False
    return True


def convert_row(row: Mapping[str, Any]) -> dict[str, Any] | None:
    """Convert one Step 2 row to an E4 item, or None if filtered out."""
    item = _as_item(row)
    if not keep_row(item):
        return None
    cell = item.cell
    if len(cell.keys) < 3:
        raise ValueError(f"{item.item_id}: need >= 3 keys, got {cell.keys!r}")
    oracle = _oracle_answer(row, item)
    options = _options(row, oracle)
    answer = f" {oracle}"
    if answer.strip() not in options:
        raise ValueError(f"{item.item_id}: answer {answer!r} not in options {options!r}")
    return {
        "id": item.item_id,
        "context": item.program.text.rstrip("\n"),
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


def convert_rows(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Convert and validate every kept row. Raises if any family is not train."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        converted = convert_row(row)
        if converted is None:
            continue
        if split_of_family(str(converted["match_key"])) != "train":
            raise ValueError(f"family {converted['match_key']!r} is not in the train split")
        item_id = str(converted["id"])
        if item_id in seen:
            continue
        seen.add(item_id)
        out.append(converted)
    validate_items([_e4_payload(it) for it in out])
    return out


def write_e4_items(items: Sequence[Mapping[str, Any]], out: Path) -> Path:
    """Write JSONL (one E4 item per line). Creates parent directories."""
    out = Path(out)
    _refuse_non_train_path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for it in items:
            row = {k: it[k] for k in ("id", "context", "question", "answer", "options", "entity", "entities", "match_key")}
            f.write(json.dumps(row, sort_keys=True) + "\n")
    return out


def generate_e4_items(
    source: str | Path,
    out: Path,
    *,
    split: str = "train",
    echo: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Convert Step 2 train items into ``out`` (JSONL). ``split`` must be ``train``."""
    if split != "train":
        raise ValueError("e4-items only converts the train split (never dev or test)")
    rows = load_step2_rows(source)
    items = convert_rows(rows)
    path = write_e4_items(items, out)
    if echo:
        echo(f"{len(items)} E4 items from {len(rows)} Step 2 rows -> {path}")
    return {"n_in": len(rows), "n_out": len(items), "path": path, "items": items}


def dry_run_report(source: str | Path | None = None, *, n_hint: int | None = None) -> list[str]:
    """CPU-only report. Reads the source when present; otherwise prints a plan with Rs 0."""
    lines = [
        "e4-items dry run: convert Step 2 train items to the E4 schema (no GPU, no API)",
        "  filter           family in {R1,R2,R3}, operator in {v-c,v+c}, note in {none,stale_wrong}",
        "  output keys      id, context, question, answer, options, entity, entities, match_key=family_id",
        "  cost             Rs 0",
    ]
    if source is None:
        lines.append(f"  source           (not given); expected n≈{n_hint or 'items_n'}")
        return lines
    rows = load_step2_rows(source)
    kept = [r for r in rows if convert_row(r) is not None]
    lines.append(f"  source           {source}: {len(rows)} rows, {len(kept)} kept")
    return lines
