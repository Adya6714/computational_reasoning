"""Tier 2 family A4: dynamic programming with a memo table that is only partly recomputed after an input change.

Skeletons:
    A4.memo_path            min-cost path over a 1-D cost array: memo[i] = cost[i] + min(memo[i-1], memo[i-2]).
    A4.memo_knapsack_small  0/1 knapsack with one memo row per item prefix and capacity 10.

The program fills the memo, stores cached = memo[...] (the stale competitor), changes one input value (the
update), then re-runs the DP only from index params["redo"] onward, so entries before that index keep their old
values. A redo index of 0 is a full recompute. The read is v = memo[...] (FRESH) or v = cached (SNAPSHOT).

Triad factors: keys[0] is the last input (the queried item, always inside the recomputed range), keys[1] is an
earlier input that may fall before the redo index. start is the initial value at the changed index, inc the
change, target the changed index. Difficulty knob: array length (6 to 12).
"""
from __future__ import annotations

import random

from rc.gen.schema import FactorCell, Program
from rc.gen.templates.a1_paths import (
    Domain,
    Names,
    Tail,
    Tier2Template,
    digits,
    draw_width,
    emit_reader,
    emit_tail,
    fixed_index,
    update_rhs,
)
from rc.gen.templates.base import LineBuilder, Template

A4_NAMES = {
    "A4.memo_path": {
        "train": Names(table="memo", data="cost", cache="cached", handle="view", reader="read_memo"),
        "dev": Names(table="best", data="price", cache="saved", handle="ref", reader="read_best"),
        "test": Names(table="acc", data="fee", cache="before", handle="handle", reader="read_acc"),
    },
    "A4.memo_knapsack_small": {
        "train": Names(table="memo", data="items", cache="cached", handle="view", reader="read_memo"),
        "dev": Names(table="best", data="goods", cache="saved", handle="ref", reader="read_best"),
        "test": Names(table="acc", data="loads", cache="before", handle="handle", reader="read_acc"),
    },
}
A4_FUNCS = {
    "A4.memo_path": {"train": "fill", "dev": "climb", "test": "sweep"},
    "A4.memo_knapsack_small": {"train": "pack", "dev": "stow", "test": "load"},
}
CAPACITY = 10


def index_key(index: int) -> str:
    """Item key of an input index; zero-padded so every key of a cell has the same length."""
    return f"i{index:02d}"


def path_lines(func: str) -> list[str]:
    return [
        f"def {func}(values, table, lo):",
        "    for i in range(lo, len(values)):",
        "        if i < 2:",
        "            table[i] = sum(values[:i + 1])",
        "        else:",
        "            table[i] = values[i] + min(table[i - 1], table[i - 2])",
        "",
    ]


def knapsack_lines(func: str) -> list[str]:
    return [
        f"def {func}(goods, table, lo, cap):",
        "    for i in range(lo, len(goods)):",
        "        weight, gain = goods[i]",
        "        for room in range(cap + 1):",
        "            keep = table[i][room]",
        "            if weight <= room and table[i][room - weight] + gain > keep:",
        "                keep = table[i][room - weight] + gain",
        "            table[i + 1][room] = keep",
        "",
    ]


class A4DP(Tier2Template):
    """Memo-table skeletons; params: difficulty, depth, length, redo, c, x{i} (memo_path) or wt/val (knapsack)."""

    family = "A4"
    skeletons = ("A4.memo_path", "A4.memo_knapsack_small")
    knob = "length"
    levels = (1, 2, 3, 4, 5, 6, 7)
    domain = Domain(lo=10, hi=80, start_lo=10, start_hi=40, width=2)
    value_range = (10, 40)
    weight_range = (1, 5)
    queried_weight_range = (1, 2)

    def check(self, cell: FactorCell) -> None:
        super().check(cell)
        length = cell.params.get("length")
        if length != 5 + cell.params["difficulty"]:
            raise ValueError("length must equal 5 + difficulty")
        if cell.keys[0] != index_key(length - 1):
            raise ValueError(f"keys[0] must be the last index {index_key(length - 1)}")
        if cell.keys[1] not in {index_key(i) for i in range(length - 1)}:
            raise ValueError("keys[1] must name an earlier index")
        if not 0 <= cell.params.get("redo", -1) <= length - 1:
            raise ValueError("redo must lie in [0, length - 1] so the queried index is always recomputed")
        fields = ("x",) if self.template_id == "A4.memo_path" else ("wt", "val")
        if any(f"{f}{i}" not in cell.params for f in fields for i in range(length)):
            raise ValueError(f"params must hold {fields} for every index")
        width = self.domain.width
        if self.template_id == "A4.memo_path":
            if any(digits(cell.params[f"x{i}"]) != width for i in range(length)):
                raise ValueError(f"every cost entry must be {width} digits")
        elif any(digits(cell.params[f"val{i}"]) != width for i in range(length)):
            raise ValueError(f"every item value must be {width} digits")

    def draw_values(self, rng: random.Random, level: int, start: int) -> tuple[tuple[str, str], dict[str, int]]:
        length = 5 + level
        other = rng.randrange(length - 1)
        params = {"length": length, "redo": rng.randint(0, length - 1)}
        width = self.domain.width
        if self.template_id == "A4.memo_path":
            lo, hi = self.value_range
            params |= {f"x{i}": draw_width(rng, lo, hi, width) for i in range(length)}
            params[f"x{other}"] = start
        else:
            params |= {f"wt{i}": rng.randint(*self.weight_range) for i in range(length - 1)}
            params[f"wt{length - 1}"] = rng.randint(*self.queried_weight_range)
            lo, hi = self.value_range
            params |= {f"val{i}": draw_width(rng, lo, hi, width) for i in range(length)}
            params[f"val{other}"] = start
        return (index_key(length - 1), index_key(other)), params

    def body(self, cell: FactorCell) -> Program:
        length = cell.params["length"]
        redo = cell.params["redo"]
        names = A4_NAMES[self.template_id][cell.names_pool]
        func = A4_FUNCS[self.template_id][cell.names_pool]
        changed = int(cell.target[1:])
        idx = fixed_index(changed)
        b = LineBuilder()
        if self.template_id == "A4.memo_path":
            subscript = f"[{fixed_index(length - 1)}]"
            for line in path_lines(func):
                b.add(line)
            emit_reader(b, cell, names, subscript)
            b.add(f"{names.data} = [")
            for i in range(length):
                value = cell.start if i == changed else cell.params[f"x{i}"]
                b.add(f"    {value},", "init" if index_key(i) == cell.keys[0] else None)
            b.add("]")
            compute: tuple[str, ...] = (
                f"{names.table} = [0] * len({names.data})",
                f"{func}({names.data}, {names.table}, 0)",
            )
            recompute = (f"{func}({names.data}, {names.table}, {redo})",)
            lhs = f"{names.data}[{idx}]"
        else:
            subscript = f"[{fixed_index(length)}][{CAPACITY}]"
            for line in knapsack_lines(func):
                b.add(line)
            emit_reader(b, cell, names, subscript)
            b.add(f"{names.data} = [")
            for i in range(length):
                value = cell.start if i == changed else cell.params[f"val{i}"]
                b.add(f"    [{cell.params[f'wt{i}']}, {value}],", "init" if index_key(i) == cell.keys[0] else None)
            b.add("]")
            b.add(f"cap = {CAPACITY}")
            compute = (
                f"{names.table} = [[0] * (cap + 1) for _ in range(len({names.data}) + 1)]",
                f"{func}({names.data}, {names.table}, 0, cap)",
            )
            recompute = (f"{func}({names.data}, {names.table}, {redo}, cap)",)
            lhs = f"{names.data}[{idx}][1]"
        tail = Tail(
            names=names,
            subscript=subscript,
            compute=compute,
            update=f"{lhs} = {update_rhs(cell, lhs, cell.start)}",
            recompute=recompute,
        )
        return b.program(emit_tail(b, cell, tail))


MEMO_PATH = A4DP("A4.memo_path")
MEMO_KNAPSACK_SMALL = A4DP("A4.memo_knapsack_small")
TEMPLATES: dict[str, Template] = {t.template_id: t for t in (MEMO_PATH, MEMO_KNAPSACK_SMALL)}
