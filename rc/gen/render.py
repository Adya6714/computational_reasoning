"""Render a FactorCell into an Item through the family templates, plus test/demo helpers.

``run_program`` runs a program with python3 in a subprocess. It is a demo and test helper only; the
ground-truth oracle (Step 3) is a separate module.
"""
from __future__ import annotations

import difflib
import subprocess
import sys

from rc.gen.schema import FactorCell, Item, Program, family_id_of, item_id_of
from rc.gen.templates import get_template


def render_program(cell: FactorCell) -> Program:
    return get_template(cell.template_id).render(cell)


def render_item(cell: FactorCell, split: str, generator_commit: str) -> Item:
    program = render_program(cell)
    return Item(
        item_id=item_id_of(program.text, cell),
        split=split,
        family_id=family_id_of(cell),
        cell=cell,
        program=program,
        generator_commit=generator_commit,
    )


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def run_program(text: str, timeout: float = 2.0) -> int:
    """Run a generated program with python3 and return the one integer it prints (demo/test helper only)."""
    done = subprocess.run([sys.executable, "-I", "-c", text], capture_output=True, text=True, timeout=timeout)
    if done.returncode != 0:
        raise RuntimeError(f"program failed: {done.stderr.strip()}")
    return int(done.stdout.strip())


def format_program(program: Program) -> str:
    """Numbered listing plus the line map."""
    rows = [f"{i:3d}  {line}" for i, line in enumerate(program.text.splitlines(), start=1)]
    rows.append(f"line map: {program.lines}")
    rows.append(f"query_expr: {program.query_expr}")
    return "\n".join(rows)


def line_diff(a: Program, b: Program) -> list[tuple[int, str, str]]:
    """Lines that differ between two programs of equal length, as (line number, a, b)."""
    la, lb = a.text.splitlines(), b.text.splitlines()
    if len(la) != len(lb):
        raise ValueError("programs have different line counts")
    return [(i, x, y) for i, (x, y) in enumerate(zip(la, lb, strict=True), start=1) if x != y]


def unified(a: Program, b: Program, name_a: str, name_b: str) -> str:
    return "\n".join(
        difflib.unified_diff(a.text.splitlines(), b.text.splitlines(), name_a, name_b, lineterm="", n=0)
    )
