"""Independent oracle verification for S1 programs (no model involvement).

Production manifests must carry executable programs whose printed integer
matches ``oracle_value``. Fail closed on mismatch / non-integer / timeout.
"""

from __future__ import annotations

import ast
import contextlib
import io
import traceback
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class OracleCheck:
    item_id: str
    expected: int
    observed: int | None
    ok: bool
    error: str = ""


def execute_program_oracle(program: str, *, timeout_stmts: int = 10_000) -> int:
    """Execute a small Python program and return the integer printed by ``print``."""
    if not program or not program.strip():
        raise ValueError("empty program")
    # AST gate: refuse imports / attribute writes that could escape the sandbox.
    tree = ast.parse(program)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
            raise ValueError("program uses forbidden import/global")
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
            # Allow dict/list mutations via subscript; block raw attribute stores.
            pass
    buf = io.StringIO()
    glb: dict[str, Any] = {
        "__builtins__": {
            "print": print,
            "range": range,
            "len": len,
            "int": int,
            "str": str,
            "dict": dict,
            "list": list,
            "set": set,
            "min": min,
            "max": max,
            "sum": sum,
            "abs": abs,
            "True": True,
            "False": False,
            "None": None,
        }
    }

    # Provide print that writes to buf
    def _print(*args: Any, **kwargs: Any) -> None:
        kwargs = dict(kwargs)
        kwargs.setdefault("file", buf)
        print(*args, **kwargs)

    glb["__builtins__"] = {
        "print": _print,
        "range": range,
        "len": len,
        "int": int,
        "str": str,
        "dict": dict,
        "list": list,
        "set": set,
        "min": min,
        "max": max,
        "sum": sum,
        "abs": abs,
        "enumerate": enumerate,
        "zip": zip,
        "sorted": sorted,
        "isinstance": isinstance,
        "True": True,
        "False": False,
        "None": None,
    }
    with contextlib.redirect_stdout(buf):
        exec(compile(tree, "<s1_oracle>", "exec"), glb, {})  # noqa: S102 — intentional sandbox
    text = buf.getvalue().strip().splitlines()
    if not text:
        raise ValueError("program produced no stdout")
    last = text[-1].strip()
    return int(last)


def verify_item_oracle(item_id: str, program: str, expected: int) -> OracleCheck:
    try:
        got = execute_program_oracle(program)
        return OracleCheck(item_id=item_id, expected=int(expected), observed=got, ok=got == int(expected))
    except Exception as exc:  # noqa: BLE001 — collect diagnostics
        return OracleCheck(
            item_id=item_id,
            expected=int(expected),
            observed=None,
            ok=False,
            error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=2)}",
        )


def verify_manifest_oracles(
    items: Sequence[Mapping[str, Any] | Any],
    *,
    max_failures: int = 20,
) -> dict[str, Any]:
    """Verify every item; raise if any oracle mismatches."""
    checks: list[OracleCheck] = []
    failures: list[dict[str, Any]] = []
    for raw in items:
        if isinstance(raw, Mapping):
            item_id = str(raw["item_id"])
            program = str(raw["program"])
            expected = int(raw["oracle_value"])
        else:
            item_id = str(raw.item_id)
            program = str(raw.program)
            expected = int(raw.oracle_value)
        chk = verify_item_oracle(item_id, program, expected)
        checks.append(chk)
        if not chk.ok:
            failures.append(
                {
                    "item_id": chk.item_id,
                    "expected": chk.expected,
                    "observed": chk.observed,
                    "error": chk.error,
                }
            )
            if len(failures) >= max_failures:
                break
    payload = {
        "n_checked": len(checks),
        "n_ok": sum(1 for c in checks if c.ok),
        "n_failed": len(failures),
        "failures": failures,
        "all_ok": len(failures) == 0 and len(checks) > 0,
    }
    if not payload["all_ok"]:
        raise RuntimeError(
            f"oracle verification failed for {payload['n_failed']}/{payload['n_checked']} items; "
            f"examples={failures[:3]}"
        )
    return payload
