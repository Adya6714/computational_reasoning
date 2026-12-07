"""TEMPORARY copy of the Step 2a interface (FactorCell, Program, Template, LineBuilder) for the Tier 2 templates.

Delete this file once rc/gen/schema.py and rc/gen/templates/base.py implement the interface.
"""
from __future__ import annotations

import random
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict


class FactorCell(BaseModel):
    """One cell of the factor grid: everything a template needs to render one program."""

    model_config = ConfigDict(frozen=True)

    family: str
    template_id: str
    start: int
    target: str
    inc: int
    alias: Literal["alias", "copy"]
    consumer: Literal["FRESH", "SNAPSHOT"]
    note: Literal["none", "stale_wrong", "stale_correct"]
    note_value: int | None
    dose: int
    value_form: Literal["computed", "written"]
    distractors: int
    alias_hops: int
    via_call: bool
    operator: str
    names_pool: str
    keys: tuple[str, ...]
    params: dict[str, int] = {}


class Program(BaseModel):
    """Rendered program text with its 1-based line map."""

    text: str
    lines: dict[str, int]
    query_expr: str
    answer: int | None = None


class Template(Protocol):
    """A program family skeleton that renders cells and builds donor cells."""

    family: str
    template_id: str

    def render(self, cell: FactorCell) -> Program: ...

    def donor_cells(self, recipient: FactorCell, rng: random.Random) -> dict[str, FactorCell]: ...


class LineBuilder:
    """Accumulate program lines and record the 1-based line number of tagged lines."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.tags: dict[str, int] = {}

    def add(self, line: str, tag: str | None = None) -> None:
        self.lines.append(line)
        if tag:
            self.tags[tag] = len(self.lines)

    def program(self, query_expr: str) -> Program:
        return Program(text="\n".join(self.lines), lines=dict(self.tags), query_expr=query_expr)
