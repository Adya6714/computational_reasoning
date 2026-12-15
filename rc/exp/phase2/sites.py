"""Audited program spans → exact tokenizer offsets for Phase 2 extraction.

Fail explicitly on ambiguous alignments. Never substitute a guessed answer position.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SITE_KEYS = (
    "assign_orig",
    "guard",
    "assign_compete",
    "use",
    "answer",
)


class AlignmentError(ValueError):
    """Raised when a required span cannot be uniquely aligned."""


@dataclass(frozen=True)
class SpanSpec:
    """Character span in program text (inclusive start, exclusive end)."""

    key: str
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class AlignedSites:
    prompt_text: str
    ids: list[int]
    positions: dict[str, int]
    spans: dict[str, SpanSpec]


def _offsets_for(tok, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    offsets = [tuple(o) for o in enc["offset_mapping"]]
    if len(ids) != len(offsets):
        raise AlignmentError("tokenizer offset_mapping length disagrees with input_ids")
    return ids, offsets


def _token_covering(offsets: Sequence[tuple[int, int]], char_index: int) -> int:
    hits = [i for i, (a, b) in enumerate(offsets) if a <= char_index < b]
    if len(hits) != 1:
        raise AlignmentError(
            f"character {char_index} covered by {len(hits)} tokens (need exactly 1)"
        )
    return hits[0]


def _unique_program_start(prompt: str, program: str) -> int:
    body = program.rstrip("\n")
    start = prompt.find(body)
    if start < 0:
        raise AlignmentError("program text not found in rendered prompt")
    if prompt.find(body, start + 1) >= 0:
        raise AlignmentError("program text appears more than once in rendered prompt")
    return start


def align_spans(
    tok,
    prompt_text: str,
    program_text: str,
    spans: Mapping[str, tuple[int, int] | SpanSpec],
    *,
    require_answer: bool = True,
    answer_char: int | None = None,
) -> AlignedSites:
    """Map program-relative character spans to absolute token positions.

    ``spans`` values are (start, end) relative to ``program_text`` (or SpanSpec).
    Answer position must be supplied via span key ``answer`` or ``answer_char``
    (absolute index into ``prompt_text``). Guessing the final token is forbidden
    unless ``require_answer`` is False (tests only).
    """
    ids, offsets = _offsets_for(tok, prompt_text)
    prog_start = _unique_program_start(prompt_text, program_text)
    body = program_text.rstrip("\n")

    resolved: dict[str, SpanSpec] = {}
    positions: dict[str, int] = {}
    for key, raw in spans.items():
        if isinstance(raw, SpanSpec):
            spec = raw
        else:
            a, b = int(raw[0]), int(raw[1])
            if not (0 <= a < b <= len(body)):
                raise AlignmentError(f"span {key!r} out of program bounds: {(a, b)}")
            spec = SpanSpec(key=key, start=a, end=b, text=body[a:b])
        # Align on last character of span (value / keyword end).
        abs_c = prog_start + spec.end - 1
        positions[key] = _token_covering(offsets, abs_c)
        resolved[key] = spec

    if "answer" not in positions:
        if answer_char is not None:
            positions["answer"] = _token_covering(offsets, int(answer_char))
        elif require_answer:
            raise AlignmentError(
                "answer position missing: refuse to guess final token; "
                "provide span 'answer' or answer_char"
            )
    return AlignedSites(
        prompt_text=prompt_text,
        ids=ids,
        positions=positions,
        spans=resolved,
    )


def positions_from_program_lines(
    tok,
    prog: Any,
    *,
    prompt_id: str = "P1b",
    chat_template: str | None = None,
) -> AlignedSites:
    """Reuse e2 ``program_positions`` then re-validate answer uniqueness."""
    from rc.exp.e2_interchange import program_positions
    from rc.run.prompts import render

    ids, pos = program_positions(tok, prog, prompt_id=prompt_id, chat_template=chat_template)
    text = render(tok, prog.text, prompt_id=prompt_id, chat_template=chat_template)
    if "pos_pre_answer" not in pos:
        raise AlignmentError("program_positions did not return pos_pre_answer")
    # Map common e2 names into S1 site keys when present.
    mapping = {
        "assign_orig": "pos_init",
        "guard": "pos_guard",
        "assign_compete": "pos_write",
        "use": "pos_read",
        "answer": "pos_pre_answer",
    }
    positions: dict[str, int] = {}
    for site, src in mapping.items():
        if src in pos:
            positions[site] = int(pos[src])
    if "answer" not in positions:
        raise AlignmentError("answer site missing after program_positions")
    # Integrity: ids must match re-encoding.
    if ids != list(tok(text, add_special_tokens=False)["input_ids"]):
        raise AlignmentError("prompt id mismatch on re-encode")
    return AlignedSites(prompt_text=text, ids=list(ids), positions=positions, spans={})


def assert_positions_in_range(positions: Mapping[str, int], n_tokens: int) -> None:
    for k, p in positions.items():
        if not (0 <= int(p) < n_tokens):
            raise AlignmentError(f"position {k}={p} outside [0, {n_tokens})")
