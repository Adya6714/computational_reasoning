"""Built-in toy items: hand-written 10-line alias programs, used until the generator lands.

Each program ends in one ``print``. Its ``answer`` is what Python prints. Its ``stale_answer`` is what
Python prints when every plain name-to-name assignment (``b = a``) is replaced by a deep copy, i.e. the
value a reader gets if they ignore aliasing. Both are computed by executing the program, never typed by
hand. Every program is chosen so that the two answers differ.
"""
from __future__ import annotations

import contextlib
import copy
import io
import re
from dataclasses import dataclass

PROMPT_SUFFIX = "\n# output:"
ALIAS_LINE = re.compile(r"^([A-Za-z_]\w*) = ([A-Za-z_]\w*)$")

PROGRAMS: tuple[str, ...] = (
    """a = [1, 2, 3]
b = a
b.append(4)
c = [0]
d = c
d[0] = 7
c.append(1)
n = len(a)
m = c[0]
print(n + m)""",
    """xs = [5, 6]
ys = xs
ys[0] = 1
zs = list(xs)
zs[1] = 9
xs.append(2)
t = ys[1]
u = zs[0]
v = len(ys)
print(t + u + v)""",
    """d = {"a": 1, "b": 2}
e = d
e["a"] = 10
f = dict(d)
f["b"] = 20
d["c"] = 3
s = d["a"]
r = f["b"]
q = len(e)
print(s + r + q)""",
    """p = [3]
q = p
r = q
r.append(4)
p.append(5)
s = len(q)
q[0] = 8
t = p[0]
w = r[-1]
print(s + t + w)""",
    """a = [1, 1]
b = a
a = [2, 2]
b.append(3)
c = a
c.append(4)
x = len(b)
y = len(a)
z = b[0]
print(x * y + z)""",
    """grid = [[0, 0], [0, 0]]
other = grid
other[1][0] = 2
top = grid[0]
top[1] = 5
k = grid[0][1]
j = grid[1][0]
other = [[7]]
h = len(grid)
print(k + j + h)""",
    """nums = [4, 5, 6]
alias = nums
alias.pop()
copy_ = nums[:]
copy_.pop()
nums.append(1)
a = len(alias)
b = len(copy_)
c = alias[-1]
print(a + b + c)""",
    """cfg = {"n": 1}
cur = cfg
cur["n"] = cur["n"] + 4
old = dict(cfg)
cur["n"] = 0
cfg["m"] = 2
x = old["n"]
y = cfg["n"]
z = len(cur)
print(x + y + z)""",
    """s = [2, 4]
t = s
s += [6]
u = s
s = s + [8]
u.append(10)
a = len(t)
b = len(s)
c = t[-1]
print(a + b + c)""",
    """m = {"k": [1]}
n = m
inner = n["k"]
inner.append(2)
n["j"] = [3]
o = m["k"]
o.append(5)
a = len(m["k"])
b = len(m)
print(a * 10 + b + len(inner))""",
    """q = []
r = q
for i in range(3):
    r.append(i)
w = r
w.append(7)
q = q + [1]
x = len(r)
y = len(q)
print(x + y)""",
    """a = [0, 0, 0]
b = a
b[1] = 3
c = b
c[2] = c[1] + 1
a[0] = c[2] * 2
d = sum(a)
e = sum(b)
f = a[0]
print(d + e + f)""",
)


@dataclass(frozen=True)
class ToyItem:
    """One training item: the prompt the model reads and the answer text the loss is computed on."""

    program: str
    answer: str
    stale_answer: str

    @property
    def prompt(self) -> str:
        return self.program + PROMPT_SUFFIX

    def target(self, stale: bool = False) -> str:
        """Answer text appended after the prompt, with a leading space."""
        return " " + (self.stale_answer if stale else self.answer)


def run_program(src: str) -> str:
    """Execute a built-in program and return its printed output without the trailing newline."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(src, "<toy>", "exec"), {"copy": copy})
    return buf.getvalue().rstrip("\n")


def stale_version(src: str) -> str:
    """Rewrite every top-level ``x = y`` line into ``x = copy.deepcopy(y)``."""
    lines = []
    for line in src.splitlines():
        m = ALIAS_LINE.match(line)
        lines.append(f"{m.group(1)} = copy.deepcopy({m.group(2)})" if m else line)
    return "\n".join(lines)


def builtin_items() -> list[ToyItem]:
    """The built-in item set, in a fixed order."""
    return [ToyItem(src, run_program(src), run_program(stale_version(src))) for src in PROGRAMS]


def corpus(items: list[ToyItem]) -> list[str]:
    """Texts used to train the tokenizer: every prompt plus both answers."""
    out = []
    for item in items:
        out += [item.prompt, item.target(), item.target(stale=True)]
    return out
