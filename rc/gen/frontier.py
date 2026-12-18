"""Stage-0 frontier check (runbook S2.8), as files only.

``export_frontier`` draws a stratified sample (every template, each note condition) and writes numbered
prompts rendered with the exact ``prereg/prompt.yaml`` template, plus a separate answer-key file. Nothing
is sent to an API. ``--dry-run`` prints a token estimate and Rs 0.
"""
from __future__ import annotations

import random
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from rc.gen.e0_items import read_item_rows
from rc.gen.schema import Item

NOTES = ("none", "stale_wrong", "stale_correct")
PROMPT_NAME = "frontier_prompts.txt"
KEY_NAME = "frontier_answers.txt"
# Rough only. The runbook does not name an API price, so the rupee estimate stays 0.
CHARS_PER_TOKEN = 4
DEFAULT_PROMPT = Path(__file__).resolve().parents[2] / "prereg" / "prompt.yaml"
MARKER = re.compile(r"(?m)^===== (\d+) (\S+) =====\n")


@dataclass(frozen=True)
class FrontierExport:
    rows: list[dict[str, Any]]
    prompts: str
    answers: str
    files: dict[str, Path]
    report: list[str]


def load_prompt_template(path: Path | None = None) -> str:
    """The proposed P1 template. The program is inserted with ``str.format`` after ``rstrip``."""
    src = path or DEFAULT_PROMPT
    data = yaml.safe_load(Path(src).read_text(encoding="utf-8"))
    template = data.get("template") if isinstance(data, dict) else None
    if not isinstance(template, str) or "{program}" not in template:
        raise ValueError(f"{src} template must be a string containing {{program}}")
    return template


def render_prompt(template: str, program: str) -> str:
    """P1 with no trailing newline inside the code fence (prereg/prompt.yaml, decision D5)."""
    return template.format(program=program.rstrip("\n"))


def item_from_row(row: dict[str, Any]) -> Item:
    payload = row["item"] if "item" in row else row
    return Item.model_validate(payload)


def _reject_triads(rows: list[dict[str, Any]]) -> None:
    if rows and ("role" in rows[0] or "triad_id" in rows[0] or "donors" in rows[0]):
        raise ValueError("export-frontier reads single E0 items, not triad recipients or donors")


def stratified(rows: list[dict[str, Any]], n: int, rng: random.Random) -> list[dict[str, Any]]:
    """Round-robin over (template, note) so every template and every note condition is in the sample."""
    if n < 1:
        raise ValueError("n must be positive")
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        item = item_from_row(row)
        groups[(item.cell.template_id, item.cell.note)].append(row)
    templates = sorted({template for template, _ in groups})
    missing = [(template, note) for template in templates for note in NOTES if not groups[(template, note)]]
    if missing:
        shown = ", ".join(f"{template}/{note}" for template, note in missing[:8])
        raise ValueError(f"item set is missing template/note strata: {shown}")
    strata = [(template, note) for template in templates for note in NOTES]
    for key in strata:
        rng.shuffle(groups[key])
    chosen: list[dict[str, Any]] = []
    depth = 0
    while len(chosen) < n:
        progressed = False
        for key in strata:
            bucket = groups[key]
            if depth < len(bucket):
                chosen.append(bucket[depth])
                progressed = True
                if len(chosen) == n:
                    break
        if not progressed:
            raise ValueError(f"only {len(chosen)} items cover every template and note; need {n}")
        depth += 1
    return chosen


def render_export(template: str, rows: list[dict[str, Any]]) -> tuple[str, str, list[str]]:
    """Numbered prompts, the answer key, and the prompt bodies (for the token estimate)."""
    blocks: list[str] = []
    keys: list[str] = []
    bodies: list[str] = []
    for i, row in enumerate(rows, start=1):
        item = item_from_row(row)
        if item.program.answer is None:
            raise ValueError(f"{item.item_id} has no oracle answer")
        body = render_prompt(template, item.program.text)
        if not body.endswith("\n"):
            body += "\n"
        bodies.append(body)
        blocks.append(f"===== {i} {item.item_id} =====\n{body}")
        keys.append(
            f"{i}\t{item.item_id}\t{item.program.answer}\t{item.cell.note}\t{item.cell.template_id}\t{item.family_id}"
        )
    return "".join(blocks), "\n".join(keys) + "\n", bodies


def prompt_bodies(text: str) -> list[tuple[int, str, str]]:
    """``(index, item_id, body)`` for each numbered prompt. ``body`` includes its trailing newline."""
    marks = list(MARKER.finditer(text))
    out: list[tuple[int, str, str]] = []
    for i, mark in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        out.append((int(mark.group(1)), mark.group(2), text[mark.end():end]))
    return out


def cost_report(bodies: Sequence[str], *, wrote: bool) -> list[str]:
    chars = sum(len(body) for body in bodies)
    tokens = round(chars / CHARS_PER_TOKEN) if bodies else 0
    n = len(bodies)
    where = "files written" if wrote else "no files written"
    return [
        f"frontier: {n} prompts ({where}, no API call)",
        f"  input chars      {chars}",
        f"  input tokens     ~{tokens} (characters/{CHARS_PER_TOKEN}, a rough estimate)",
        f"  output tokens    {n} (one integer each)",
        "  cost             Rs 0 (no request is sent; the runbook names no API rate)",
    ]


def _write_new(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as handle:
        handle.write(text)


def export_frontier(
    items: str | Path,
    *,
    n: int = 50,
    seed: int = 0,
    out_dir: Path | None = None,
    prompt_path: Path | None = None,
    dry_run: bool = False,
) -> FrontierExport:
    """Sample ``n`` items and, unless ``dry_run``, write the prompt file and the answer key."""
    rows = read_item_rows(items)
    _reject_triads(rows)
    chosen = stratified(rows, n, random.Random(seed))
    template = load_prompt_template(prompt_path)
    prompts, answers, bodies = render_export(template, chosen)
    files: dict[str, Path] = {}
    if not dry_run:
        if out_dir is None:
            raise ValueError("--out is required unless --dry-run")
        files["prompts"] = Path(out_dir) / PROMPT_NAME
        files["answers"] = Path(out_dir) / KEY_NAME
        _write_new(files["prompts"], prompts)
        _write_new(files["answers"], answers)
    return FrontierExport(chosen, prompts, answers, files, cost_report(bodies, wrote=not dry_run))
