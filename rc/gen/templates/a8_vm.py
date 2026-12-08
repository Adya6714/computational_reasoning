"""Tier 2 family A8: a tiny register machine (SET, ADD, DEC, JNZ) interpreted by a Python function.

Skeletons:
    A8.loop_regs  a counted loop adds to every register; the patched ADD runs once after the loop.
    A8.jump_regs  guarded blocks (JNZ over one ADD) and a countdown loop whose trip count is a register value;
                  the patched ADD runs before the blocks, so changing the countdown register changes the loop.

The instruction list holds one no-op row ["ADD", <spare register>, 0]. The program runs the machine once (the
earlier pass), stores cached = regs[q] (the stale competitor), rewrites that row to ["ADD", target, inc] (the
update), runs the machine again (every register is re-SET at the top) and reads v = regs[q] (FRESH) or v = cached
(SNAPSHOT). Keeping the target register out of the listing means recipient and donors differ only on the init and
update lines.

Triad factors: keys[0] is the queried register, keys[1] the other data register. start is the initial (SET) value
of the target register, target the register the rewritten ADD hits, inc its operand. Difficulty knob: loop count
(loop_regs) or number of guarded blocks, that is program length (jump_regs).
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
    same_digits,
    update_rhs,
)
from rc.gen.templates.base import LineBuilder, Template

A8_NAMES = {
    "train": Names(table="regs", data="prog", cache="cached", handle="view", reader="read_reg"),
    "dev": Names(table="bank", data="code", cache="saved", handle="ref", reader="read_bank"),
    "test": Names(table="cells", data="ops", cache="before", handle="handle", reader="read_cell"),
}
A8_FUNCS = {"train": "run", "dev": "execute", "test": "step_all"}
REGISTERS = 4
LOOP_PATCH = 9
JUMP_PATCH = 4


def reg_key(index: int) -> str:
    return f"r{index}"


def interpreter_lines(func: str) -> list[str]:
    return [
        f"def {func}(code, table):",
        "    pc = 0",
        "    while pc < len(code):",
        "        op, a, b = code[pc]",
        '        if op == "SET":',
        "            table[a] = b",
        '        elif op == "ADD":',
        "            table[a] = table[a] + b",
        '        elif op == "DEC":',
        "            table[a] = table[a] - 1",
        '        elif op == "JNZ" and table[a] != 0:',
        "            pc = b",
        "            continue",
        "        pc = pc + 1",
        "",
    ]


class A8VM(Tier2Template):
    """Register-machine skeletons.

    params: difficulty, depth, c, rq, ro, r2, r3 (register roles), s_q, s_o (initial values of the queried
    and other register), and per skeleton: loops, s_x, a, b, e (loop_regs) or blocks, g, h, a, x0.. (jump_regs).
    """

    family = "A8"
    skeletons = ("A8.loop_regs", "A8.jump_regs")
    levels = (1, 2, 3, 4, 5)
    # One-digit starts and incs: donor SET lines swap s_q for start, so both stay width 1.
    domain = Domain(lo=1, hi=9, start_lo=2, start_hi=8, width=1)
    init_range = (2, 9)
    add_range = (1, 9)
    step_range = (1, 6)

    def __init__(self, template_id: str) -> None:
        super().__init__(template_id)
        self.knob = "loops" if template_id == "A8.loop_regs" else "blocks"

    def check(self, cell: FactorCell) -> None:
        super().check(cell)
        p = cell.params
        roles = [p.get(k) for k in ("rq", "ro", "r2", "r3")]
        if sorted(r for r in roles if r is not None) != list(range(REGISTERS)):
            raise ValueError("rq, ro, r2, r3 must be a permutation of the four registers")
        if cell.keys != (reg_key(p["rq"]), reg_key(p["ro"])):
            raise ValueError("keys must be (queried register, other register)")
        if p.get(self.knob) != p["difficulty"] + (1 if self.template_id == "A8.loop_regs" else 0):
            raise ValueError(f"{self.knob} does not match difficulty")
        needed = ["s_q", "s_o", "a"]
        if self.template_id == "A8.loop_regs":
            needed += ["s_x", "b", "e"]
        else:
            needed += ["g", "h", *(f"x{i}" for i in range(p["blocks"]))]
        if any(k not in p for k in needed):
            raise ValueError(f"params must hold {needed}")
        if not same_digits(p["s_q"], cell.start):
            raise ValueError("s_q and start must share a digit count (SET line token alignment)")

    def draw_values(self, rng: random.Random, level: int, start: int) -> tuple[tuple[str, str], dict[str, int]]:
        rq, ro, r2, r3 = rng.sample(range(REGISTERS), REGISTERS)
        width = self.domain.width
        lo, hi = self.init_range
        params = {
            "rq": rq,
            "ro": ro,
            "r2": r2,
            "r3": r3,
            "s_q": draw_width(rng, lo, hi, width),
            "s_o": start,
        }
        if self.template_id == "A8.loop_regs":
            params |= {
                "loops": level + 1,
                "s_x": draw_width(rng, lo, hi, width),
                "a": draw_width(rng, *self.add_range, width),
                "b": draw_width(rng, *self.add_range, width),
                "e": draw_width(rng, *self.add_range, width),
            }
        else:
            params |= {"blocks": level, "g": rng.randint(0, 1), "h": rng.randint(0, 1)}
            params |= {
                "a": draw_width(rng, *self.step_range, width),
                **{f"x{i}": draw_width(rng, *self.add_range, width) for i in range(level)},
            }
        return (reg_key(rq), reg_key(ro)), params

    def instructions(self, cell: FactorCell) -> tuple[list[str], int]:
        """Instruction rows as source text and the index of the no-op row the update rewrites."""
        p = cell.params
        rq, ro, r2, r3 = p["rq"], p["ro"], p["r2"], p["r3"]
        s_q = cell.start if cell.target == reg_key(rq) else p["s_q"]
        s_o = cell.start if cell.target == reg_key(ro) else p["s_o"]
        if self.template_id == "A8.loop_regs":
            rows = [
                f'["SET", {rq}, {s_q}]',
                f'["SET", {ro}, {s_o}]',
                f'["SET", {r2}, {p["s_x"]}]',
                f'["SET", {r3}, {p["loops"]}]',
                f'["ADD", {rq}, {p["a"]}]',
                f'["ADD", {ro}, {p["b"]}]',
                f'["ADD", {r2}, {p["e"]}]',
                f'["DEC", {r3}, 0]',
                f'["JNZ", {r3}, 4]',
                f'["ADD", {r2}, 0]',
            ]
            return rows, LOOP_PATCH
        rows = [
            f'["SET", {rq}, {s_q}]',
            f'["SET", {ro}, {s_o}]',
            f'["SET", {r2}, {p["g"]}]',
            f'["SET", {r3}, {p["h"]}]',
            f'["ADD", {r2}, 0]',
        ]
        for i in range(p["blocks"]):
            guard = r2 if i % 2 == 0 else r3
            rows += [f'["JNZ", {guard}, {len(rows) + 2}]', f'["ADD", {rq}, {p[f"x{i}"]}]']
        loop = len(rows)
        rows += [f'["ADD", {rq}, {p["a"]}]', f'["DEC", {ro}, 0]', f'["JNZ", {ro}, {loop}]']
        return rows, JUMP_PATCH

    def body(self, cell: FactorCell) -> Program:
        names = A8_NAMES[cell.names_pool]
        func = A8_FUNCS[cell.names_pool]
        subscript = f"[{cell.params['rq']}]"
        rows, patch = self.instructions(cell)
        b = LineBuilder()
        for line in interpreter_lines(func):
            b.add(line)
        emit_reader(b, cell, names, subscript)
        b.add(f"{names.data} = [")
        for i, row in enumerate(rows):
            b.add(f"    {row},", "init" if i == 0 else None)
        b.add("]")
        run = f"{func}({names.data}, {names.table})"
        operand = update_rhs(cell, f"{names.data}[{patch}][2]", 0)
        tail = Tail(
            names=names,
            subscript=subscript,
            compute=(f"{names.table} = [0] * {REGISTERS}", run),
            update=f'{names.data}[{patch}] = ["ADD", {cell.target[1:]}, {operand}]',
            recompute=(run,),
        )
        return b.program(emit_tail(b, cell, tail))


LOOP_REGS = A8VM("A8.loop_regs")
JUMP_REGS = A8VM("A8.jump_regs")
TEMPLATES: dict[str, Template] = {t.template_id: t for t in (LOOP_REGS, JUMP_REGS)}
