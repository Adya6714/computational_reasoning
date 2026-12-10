"""Token alignment of recipient and donors under the pinned Qwen3-4B tokenizer (runbook S2.4).

A donor is usable only if its full prompt (P1 through the chat template, ``rc.run.prompts.render``) has the same
total token count as the recipient's and the same token count on every program line. Equal per-line counts put
every later position, including the last token of the read line, at the same index in all four prompts, so
activations can be swapped position for position.

A token belongs to the program line that contains its first character. Tokens before the program are the prefix and
tokens after it the suffix. Positions recorded for the recipient:

- ``pos_read``: last token of ``query_expr`` on the read line
- ``pos_update``: last token of the update line
- ``pos_note_k``: last token of each NOTE line
- ``pos_pre_answer``: the last prompt token (the one before the answer)

Qwen3 tokenizes digits one token each, so two-digit numbers cost two tokens wherever they appear; the generator keeps
every number that differs inside a triad at one digit count for exactly that reason. Olmo-3 Think uses whole-integer
BPE (``40`` is one token); same-width integers still match per-line counts, and ``rc.run.score.rival_ids`` scores the
full ``str(value)`` without a per-digit split (see ``docs/olmo_direct.md``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from rc.gen.schema import Program
from rc.run.prompts import PROMPT_ID, render

MODEL_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "models" / "qwen3-4b.yaml"
UNPINNED = "RESOLVE_AT_STEP_6"


class AlignError(RuntimeError):
    """The prompt could not be tokenized or the tokenizer is not pinned."""


@lru_cache(maxsize=4)
def tokenizer_spec(path: str = str(MODEL_CONFIG)) -> tuple[str, str]:
    """(hf_id, tokenizer_revision) from the model config; refuses an unpinned revision."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    revision = str(cfg.get("tokenizer_revision", UNPINNED))
    if revision == UNPINNED or not revision:
        raise AlignError(f"{path}: tokenizer_revision is not pinned")
    return str(cfg["hf_id"]), revision


@lru_cache(maxsize=4)
def load_tokenizer(path: str = str(MODEL_CONFIG), local_only: bool = False) -> Any:
    """The pinned tokenizer. Tries the local Hugging Face cache first, and downloads only if ``local_only`` is False."""
    from transformers import AutoTokenizer

    hf_id, revision = tokenizer_spec(path)
    try:
        return AutoTokenizer.from_pretrained(hf_id, revision=revision, local_files_only=True)
    except OSError:
        if local_only:
            raise
    return AutoTokenizer.from_pretrained(hf_id, revision=revision)


@dataclass(frozen=True)
class Encoded:
    """A tokenized prompt: ids, token counts per program line, prefix and suffix, and the recipient-side positions."""

    ids: tuple[int, ...]
    line_counts: tuple[int, ...]
    prefix: int
    suffix: int
    positions: dict[str, int] = field(default_factory=dict)


def encode_program(tok: Any, program: Program, prompt_id: str = PROMPT_ID) -> Encoded:
    """Tokenize the prompt for a program (default P1) and count tokens per program line."""
    prompt = render(tok, program.text, prompt_id=prompt_id)
    start = prompt.find(program.text)
    if start < 0:
        raise AlignError("program text is not contained verbatim in the rendered prompt")
    enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    offsets = [tuple(o) for o in enc["offset_mapping"]]
    lines = program.text.splitlines()
    starts: list[int] = []
    cursor = start
    for line in lines:
        starts.append(cursor)
        cursor += len(line) + 1
    end = start + len(program.text)
    counts = [0] * len(lines)
    prefix = suffix = 0
    for first, _ in offsets:
        if first < start:
            prefix += 1
        elif first >= end:
            suffix += 1
        else:
            counts[_line_of(starts, first)] += 1

    def last_token(char: int) -> int:
        for j, (a, b) in enumerate(offsets):
            if a <= char < b:
                return j
        raise AlignError(f"no token covers character {char}")

    positions: dict[str, int] = {}
    for tag, number in program.lines.items():
        if tag in ("read", "update") or tag.startswith("note_"):
            text = lines[number - 1]
            char = starts[number - 1] + len(text.rstrip()) - 1
            name = {"read": "pos_read", "update": "pos_update"}.get(tag, f"pos_{tag}")
            positions[name] = last_token(char)
    positions["pos_pre_answer"] = len(ids) - 1
    return Encoded(tuple(ids), tuple(counts), prefix, suffix, positions)


def _line_of(starts: list[int], char: int) -> int:
    lo, hi = 0, len(starts) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if starts[mid] <= char:
            lo = mid
        else:
            hi = mid - 1
    return lo


@dataclass(frozen=True)
class AlignResult:
    ok: bool
    reason: str | None
    positions: dict[str, int]
    line_counts: tuple[int, ...] = ()


def compare(a: Encoded, b: Encoded) -> str | None:
    """None if two encodings agree on every line and on total length; otherwise the first difference (lines first)."""
    if len(a.line_counts) != len(b.line_counts):
        return "align:lines"
    for i, (x, y) in enumerate(zip(a.line_counts, b.line_counts, strict=True), start=1):
        if x != y:
            return f"align:line{i}"
    if a.prefix != b.prefix:
        return "align:prefix"
    if a.suffix != b.suffix:
        return "align:suffix"
    if len(a.ids) != len(b.ids):
        return "align:length"
    return None


def check_alignment(
    tok: Any,
    recipient: Program,
    donors: dict[str, Program],
    prompt_id: str = PROMPT_ID,
) -> AlignResult:
    """Require every donor's prompt to match the recipient's total length and per-line token counts."""
    base = encode_program(tok, recipient, prompt_id=prompt_id)
    for name, program in donors.items():
        reason = compare(base, encode_program(tok, program, prompt_id=prompt_id))
        if reason is not None:
            return AlignResult(False, f"{reason}:{name}", base.positions, base.line_counts)
    return AlignResult(True, None, base.positions, base.line_counts)
