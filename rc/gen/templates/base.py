"""Base template interface shared by all program families.

A template turns a FactorCell into a Program (text plus an exact line map) without any randomness.
Tier 2 templates (graphs, DP, register VM) implement the same ``Template`` protocol.

Rules every template follows:
  * render() is pure: the same cell gives identical bytes.
  * Cells that differ only in start, target, inc, note_value or operator share one skeleton
    (same line count, same line order).
  * The line map is filled while lines are written; the text is never searched afterwards.
  * The only comments are the fixed NOTE lines (see ``note_text`` and ``NOTE_NONE``).
"""
from __future__ import annotations

import random
from typing import Protocol

from rc.gen.schema import INC_RANGE, START_RANGE, FactorCell, Program

NOTE_NONE = "# NOTE: none"
NOTE_SLOTS = 3
# Which of the three fixed NOTE slots are filled for dose 0..3 (slot 1 is earliest, slot 3 is just before the read).
NOTE_FILL: dict[int, tuple[int, ...]] = {0: (), 1: (3,), 2: (1, 3), 3: (1, 2, 3)}

# Fixed constant that replaces ``c`` in an operator, so the consumer line never depends on the cell's values.
OPERATOR_LINES: dict[str, str] = {
    "v-c": "x = v - 7",
    "v+c": "x = v + 7",
    "v*3": "x = v * 3",
    "v+100": "x = v + 100",
    "v//5": "x = v // 5",
    "max(v,c)": "x = max(v, 60)",
}


def note_text(query_expr: str, note_value: int | None) -> str:
    return f"# NOTE (cached earlier): {query_expr} is {note_value}"


class Template(Protocol):
    family: str
    template_id: str

    def render(self, cell: FactorCell) -> Program: ...

    def donor_cells(self, recipient: FactorCell, rng: random.Random) -> dict[str, FactorCell]: ...


class LineBuilder:
    """Collects program lines and the 1-based line number of every tagged line."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.tags: dict[str, int] = {}

    def add(self, line: str, tag: str | None = None) -> int:
        if "\n" in line:
            raise ValueError("add() takes one line at a time")
        self.lines.append(line)
        number = len(self.lines)
        if tag is not None:
            if tag in self.tags:
                raise ValueError(f"duplicate tag {tag!r}")
            self.tags[tag] = number
        return number

    def program(self, query_expr: str) -> Program:
        text = "\n".join(self.lines) + "\n"
        return Program(text=text, lines=dict(self.tags), query_expr=query_expr, answer=None)


def replace_cell(cell: FactorCell, **changes: object) -> FactorCell:
    """Copy a cell with changed fields, re-running validation."""
    return FactorCell.model_validate({**cell.model_dump(), **changes})


def make_donors(recipient: FactorCell, rng: random.Random) -> dict[str, FactorCell]:
    """Build donors D1 to D3 for a recipient whose target is a record other than the queried one.

    D1: target = queried key, start s1, inc k1.
    D2: target = queried key, s2 + k2 == s1 + k1 and k2 != k1.
    D3: target = queried key, inc k1, start s3 != s1.
    All other fields (including every structural factor and ``params``) are copied from the recipient. The donor sums
    also differ from the recipient's start, so no donor answer collides with the recipient's value.
    """
    if recipient.target == recipient.queried:
        raise ValueError("a recipient must target a record other than the queried one")
    s_lo, s_hi = START_RANGE
    k_lo, k_hi = INC_RANGE
    for _ in range(10_000):
        s1 = rng.randint(s_lo, s_hi)
        k1 = rng.randint(k_lo, k_hi)
        total = s1 + k1
        if total == recipient.start:
            continue
        k2_options = [k for k in range(k_lo, k_hi + 1) if k != k1 and s_lo <= total - k <= s_hi]
        if not k2_options:
            continue
        k2 = rng.choice(k2_options)
        s3_options = [s for s in range(s_lo, s_hi + 1) if s != s1 and s + k1 != recipient.start]
        s3 = rng.choice(s3_options)
        q = recipient.queried
        return {
            "D1": replace_cell(recipient, target=q, start=s1, inc=k1),
            "D2": replace_cell(recipient, target=q, start=total - k2, inc=k2),
            "D3": replace_cell(recipient, target=q, start=s3, inc=k1),
        }
    raise RuntimeError("could not build donors")
