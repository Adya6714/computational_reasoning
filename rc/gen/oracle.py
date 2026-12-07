"""Ground-truth oracle: run a generated program in a sandboxed subprocess and trace it with ``sys.settrace``.

The true answer is the integer the program prints; templates never write it. ``run(program)`` executes the
program in a fresh interpreter (2 second timeout, no network, no file writes, no child processes) and returns a
``Trace``: the answer, the value of ``v`` that the read line produced, and one snapshot per ``line`` event of the
tracked names (rows: ``item_id, step, line, name, path, value``). From the snapshots it also derives, for the
queried record, the line that last wrote it (``source_line``) and the key each update touched.

``Oracle`` keeps one worker interpreter alive for batches of untraced runs (rival edits, operator sweeps); a
timeout or crash kills the worker and the next call starts a fresh one.

Snapshot rows record every integer reachable from a tracked global through dicts, lists, tuples and object
attributes (depth at most 4). ``path`` is the access path, for example ``db["acct"]["A"]`` or ``xs[1]`` or
``view["A"].bal``. A row's ``line`` is the line of the program body that is executing (the call site while a
function runs), so a write made through a helper function is credited to the line that called it.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from rc.gen.schema import Program

TIMEOUT_S = 2.0
# The parent waits a little longer than the child's own alarm before it declares the worker dead.
_GRACE_S = 1.5
TRACE_COLUMNS = ("item_id", "step", "line", "name", "path", "value")


class OracleError(RuntimeError):
    """The program failed, timed out, or printed something other than one integer."""


CHILD_TEMPLATE = r'''
import ast, contextlib, io, json, signal, sys

_real_out = sys.stdout
_real_in = sys.stdin
_TIMEOUT = @TIMEOUT@

_BLOCKED = ("socket.", "subprocess.", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork",
            "os.forkpty", "os.remove", "os.unlink", "os.rename", "os.rmdir", "os.mkdir", "os.truncate",
            "os.chmod", "os.chown", "os.symlink", "os.link", "shutil.", "ctypes.", "urllib.", "http.")

def _audit(event, args):
    if event.startswith(_BLOCKED):
        raise PermissionError("blocked: " + event)
    if event == "open":
        mode = args[1] if len(args) > 1 and isinstance(args[1], str) else "r"
        flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
        if any(c in mode for c in "wax+") or (flags & 0o3):
            raise PermissionError("blocked: open for writing " + repr(args[0]))

sys.addaudithook(_audit)

class _Timeout(BaseException):
    pass

def _alarm(signum, frame):
    raise _Timeout()

signal.signal(signal.SIGALRM, _alarm)

_MAX_DEPTH = 4
_SKIP = (type(len), type(lambda: 0), type, type(sys))

def _walk(obj, path, depth, out):
    if isinstance(obj, bool):
        return
    if isinstance(obj, int):
        return
    if depth >= _MAX_DEPTH:
        return
    if isinstance(obj, dict):
        cid = id(obj)
        for k, val in list(obj.items()):
            if isinstance(val, bool):
                continue
            p = path + "[" + repr(k) + "]"
            if isinstance(val, int):
                out.append((p, val, cid, repr(k)))
            else:
                _walk(val, p, depth + 1, out)
    elif isinstance(obj, (list, tuple)):
        cid = id(obj)
        for i, val in enumerate(obj):
            if isinstance(val, bool):
                continue
            p = path + "[" + str(i) + "]"
            if isinstance(val, int):
                out.append((p, val, cid, str(i)))
            else:
                _walk(val, p, depth + 1, out)
    elif hasattr(obj, "__dict__") and not isinstance(obj, _SKIP):
        cid = id(obj)
        for k, val in list(vars(obj).items()):
            if isinstance(val, bool):
                continue
            p = path + "." + k
            if isinstance(val, int):
                out.append((p, val, cid, k))
            else:
                _walk(val, p, depth + 1, out)

def _snapshot(ns, track):
    out = []
    names = track if track is not None else [n for n in list(ns) if not n.startswith("__")]
    for name in names:
        if name not in ns:
            continue
        val = ns[name]
        if isinstance(val, bool) or callable(val) or isinstance(val, _SKIP):
            continue
        if isinstance(val, int):
            out.append((name, name, val, 0, name))
            continue
        sub = []
        _walk(val, name, 0, sub)
        for p, value, cid, key in sub:
            out.append((name, p, value, cid, key))
    return out

def _query_leaf(expr, ns):
    node = ast.parse(expr, mode="eval").body
    if isinstance(node, ast.Subscript):
        container = eval(compile(ast.fix_missing_locations(ast.Expression(node.value)), "<q>", "eval"), ns)
        key = eval(compile(ast.fix_missing_locations(ast.Expression(node.slice)), "<q>", "eval"), ns)
        return id(container), repr(key)
    if isinstance(node, ast.Attribute):
        container = eval(compile(ast.fix_missing_locations(ast.Expression(node.value)), "<q>", "eval"), ns)
        return id(container), node.attr
    return None

def _execute(req):
    text = req["text"]
    ns = {"__name__": "__main__"}
    rows = []
    state = {"step": -1, "read_step": None, "leaf": None}
    events = []
    buf = io.StringIO()
    track = req.get("track")
    trace = bool(req.get("trace"))
    read_line = req.get("read_line")
    query = req.get("query")

    def module_line(frame):
        f = frame
        while f is not None and f.f_code.co_name != "<module>":
            f = f.f_back
        return f.f_lineno if f is not None else frame.f_lineno

    def local(frame, event, arg):
        if event == "line":
            state["step"] += 1
            line = module_line(frame)
            events.append((state["step"], line))
            if read_line is not None and line == read_line and frame.f_code.co_name == "<module>" and state["leaf"] is None:
                state["read_step"] = state["step"]
                try:
                    state["leaf"] = _query_leaf(query, ns) if query else None
                except Exception:
                    state["leaf"] = None
            for name, path, value, cid, key in _snapshot(ns, track):
                rows.append((state["step"], line, name, path, value, cid, key))
        return local

    def tracer(frame, event, arg):
        if frame.f_code.co_filename == "<program>":
            return local
        return None

    error = None
    code = compile(text, "<program>", "exec")
    signal.setitimer(signal.ITIMER_REAL, _TIMEOUT)
    try:
        with contextlib.redirect_stdout(buf):
            if trace:
                sys.settrace(tracer)
            try:
                exec(code, ns)
            finally:
                sys.settrace(None)
    except _Timeout:
        error = "timeout"
    except BaseException as exc:
        error = type(exc).__name__ + ": " + str(exc)[:200]
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    outs = []
    if error is None:
        for suffix in req.get("suffixes") or ():
            ns2 = dict(ns)
            buf2 = io.StringIO()
            signal.setitimer(signal.ITIMER_REAL, _TIMEOUT)
            try:
                with contextlib.redirect_stdout(buf2):
                    exec(compile(suffix, "<program>", "exec"), ns2)
            except _Timeout:
                error = "timeout"
            except BaseException as exc:
                error = type(exc).__name__ + ": " + str(exc)[:200]
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            outs.append(buf2.getvalue())
    v = ns.get("v")
    return {
        "outs": outs,
        "stdout": buf.getvalue(),
        "error": error,
        "v": v if isinstance(v, int) and not isinstance(v, bool) else None,
        "rows": rows,
        "events": events,
        "read_step": state["read_step"],
        "leaf": state["leaf"],
    }

for _line in _real_in:
    _req = json.loads(_line)
    try:
        _resp = _execute(_req)
    except BaseException as _exc:
        _resp = {"stdout": "", "error": "oracle: " + type(_exc).__name__ + ": " + str(_exc)[:200],
                 "v": None, "outs": [], "rows": [], "events": [], "read_step": None, "leaf": None}
    _real_out.write(json.dumps(_resp) + "\n")
    _real_out.flush()
'''


def child_source(timeout: float) -> str:
    return CHILD_TEMPLATE.replace("@TIMEOUT@", repr(float(timeout)))


@dataclass(frozen=True)
class Update:
    """One integer leaf that changed between two consecutive snapshots."""

    step: int
    line: int
    name: str
    path: str
    key: str
    old: int
    new: int


@dataclass(frozen=True)
class RunResult:
    answer: int
    v: int | None
    stdout: str


@dataclass(frozen=True)
class OpRuns:
    """One prefix execution followed by several operator suffixes."""

    v: int | None
    answers: list[int]


@dataclass(frozen=True)
class Trace:
    item_id: str
    answer: int
    v: int | None
    stdout: str
    rows: tuple[tuple[int, int, str, str, int], ...]  # (step, line, name, path, value)
    read_step: int | None
    source_line: int | None
    update_target: str | None
    updates: tuple[Update, ...] = field(default=())

    def to_frame(self) -> Any:
        import pandas as pd

        data = [(self.item_id, *row) for row in self.rows]
        return pd.DataFrame(data, columns=list(TRACE_COLUMNS)).astype(
            {"item_id": "string", "step": "int32", "line": "int32", "name": "string", "path": "string", "value": "int64"}
        )


def parse_answer(stdout: str) -> int:
    """The program must print exactly one integer."""
    text = stdout.strip()
    try:
        return int(text)
    except ValueError as exc:
        raise OracleError(f"program did not print one integer: {text[:80]!r}") from exc


class Oracle:
    """A long-lived worker interpreter. Use as a context manager, or call ``close()``."""

    def __init__(self, timeout: float = TIMEOUT_S) -> None:
        self.timeout = timeout
        self._proc: subprocess.Popen[str] | None = None

    def __enter__(self) -> Oracle:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
            proc.wait(timeout=2)
        except (OSError, subprocess.SubprocessError):
            proc.kill()
            proc.wait()
        if proc.stdout:
            proc.stdout.close()

    def _worker(self) -> subprocess.Popen[str]:
        if self._proc is None or self._proc.poll() is not None:
            source = child_source(self.timeout)
            self._proc = subprocess.Popen(
                [sys.executable, "-I", "-B", "-c", source],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, bufsize=1, cwd="/",
            )
        return self._proc

    def _call(self, request: dict[str, Any]) -> dict[str, Any]:
        import select

        proc = self._worker()
        assert proc.stdin is not None and proc.stdout is not None
        try:
            proc.stdin.write(json.dumps(request) + "\n")
            proc.stdin.flush()
            ready, _, _ = select.select([proc.stdout], [], [], self.timeout + _GRACE_S)
        except (BrokenPipeError, OSError) as exc:
            self.close()
            raise OracleError(f"oracle worker died: {exc}") from exc
        if not ready:
            proc.kill()
            self.close()
            raise OracleError("timeout")
        line = proc.stdout.readline()
        if not line:
            self.close()
            raise OracleError("oracle worker exited")
        response: dict[str, Any] = json.loads(line)
        if response.get("error"):
            if response["error"] == "timeout":
                self.close()
            raise OracleError(response["error"])
        return response

    def run_text(self, text: str) -> RunResult:
        """Execute program text without tracing and return the printed answer and the value of ``v``."""
        r = self._call({"text": text, "trace": False})
        return RunResult(parse_answer(r["stdout"]), r["v"], r["stdout"])

    def run_ops(self, prefix: str, suffixes: Sequence[str]) -> OpRuns:
        """Execute the program up to the operator line once, then each suffix (operator line and print) on a copy of its state."""
        r = self._call({"text": prefix, "trace": False, "suffixes": list(suffixes)})
        return OpRuns(r["v"], [parse_answer(o) for o in r["outs"]])

    def run_many(self, texts: Iterable[str]) -> list[RunResult]:
        return [self.run_text(t) for t in texts]

    def run(self, program: Program, item_id: str = "", *, track: Sequence[str] | None = None) -> Trace:
        """Execute a program with ``sys.settrace`` and return its trace."""
        read_line = program.lines.get("read")
        r = self._call(
            {
                "text": program.text, "trace": True, "track": list(track) if track is not None else None,
                "read_line": read_line, "query": program.query_expr,
            }
        )
        answer = parse_answer(r["stdout"])
        raw = r["rows"]
        leaf = tuple(r["leaf"]) if r["leaf"] else None
        event_line = {int(step): int(line) for step, line in r["events"]}
        updates = _updates(raw, event_line)
        read_step = r["read_step"]
        source_line = _source_line(raw, event_line, leaf, read_step)
        update_line = program.lines.get("update")
        touched = [u for u in updates if u.line == update_line]
        update_target = touched[-1].key if touched else None
        rows = tuple((s, ln, name, path, value) for s, ln, name, path, value, _cid, _key in raw)
        return Trace(item_id, answer, r["v"], r["stdout"], rows, read_step, source_line, update_target, tuple(updates))


_SUBSCRIPT = re.compile(r"\[([^\[\]]+)\]")


def record_key(path: str) -> str:
    """Key of the record a leaf belongs to: the last subscript of its path, without quotes (``db["x"]["A"]`` gives A)."""
    found = _SUBSCRIPT.findall(path)
    return found[-1].strip("'\"") if found else path


def _updates(raw: list[list[Any]], event_line: dict[int, int]) -> list[Update]:
    """Leaves whose value differs from the previous snapshot. The change is credited to the previous event's line."""
    by_step: dict[int, dict[tuple[int, str], tuple[str, str, int]]] = {}
    for step, _line, name, path, value, cid, key in raw:
        by_step.setdefault(step, {}).setdefault((cid, key), (name, path, value))
    out: list[Update] = []
    steps = sorted(by_step)
    for prev, cur in zip(steps, steps[1:], strict=False):
        if cur != prev + 1:
            continue
        before, after = by_step[prev], by_step[cur]
        for leaf, (name, path, value) in after.items():
            if leaf in before and before[leaf][2] != value:
                out.append(Update(cur, event_line.get(prev, 0), name, path, record_key(path), before[leaf][2], value))
    return out


def _source_line(
    raw: list[list[Any]], event_line: dict[int, int], leaf: tuple[int, str] | None, read_step: int | None
) -> int | None:
    """Line that last changed the queried leaf before the read (or that created it)."""
    if leaf is None or read_step is None:
        return None
    values: dict[int, int] = {}
    for step, _line, _name, _path, value, cid, key in raw:
        if (cid, key) == leaf and step <= read_step:
            values.setdefault(step, value)
    if not values:
        return None
    steps = sorted(values)
    last_change = steps[0]
    for prev, cur in zip(steps, steps[1:], strict=False):
        if values[prev] != values[cur]:
            last_change = cur
    # The write happened while the previous event's line was executing.
    return event_line.get(last_change - 1, event_line.get(last_change))


def run(program: Program, item_id: str = "", *, track: Sequence[str] | None = None) -> Trace:
    """Run one program in its own fresh subprocess and return the trace (the S2.1 entry point)."""
    with Oracle() as oracle:
        return oracle.run(program, item_id, track=track)
