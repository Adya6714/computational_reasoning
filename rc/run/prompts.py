"""Prompt P1 / P1b and a placeholder item list.

P1 wraps a program as: "Here is a Python program." + the program in a python fence + "What does this
program print? Reply with the integer only." The text is sent as one user turn through the tokenizer's
chat template with ``enable_thinking=False`` and the generation prompt appended. A tokenizer without a
chat template (Pythia) gets the raw text followed by a newline.

P1b is P1 plus an assistant-turn prefill ``Answer: ``. Generation, teacher-forced rival scoring and
``pos_pre_answer`` all use the same prefilled sequence; ``pos_pre_answer`` is the last prefill token.

Olmo-3 Think chat templates always open ``<think>`` on the generation prompt (even with
``enable_thinking=False``). For P1b, ``render`` closes that block with ``</think>\\n`` before
``Answer: `` so the model answers immediately; see ``docs/olmo_direct.md``.

``FAKE_ITEMS`` are hand-written five-line programs used until rc.gen produces real items. Each item maps
rival names to integers; ``current`` is the value the program prints.

Must not import torch or transformers at module top level; must never import rc.grading.
"""
from __future__ import annotations

from dataclasses import dataclass, field

PROMPT_ID = "P1"
PROMPT_ID_P1B = "P1b"
KNOWN_PROMPTS = (PROMPT_ID, PROMPT_ID_P1B)
PREFILL = "Answer: "
# Olmo Think templates end the generation prompt with an unclosed <think>; close it for P1b.
THINK_CLOSE = "</think>\n"
P1_TEMPLATE = (
    "Here is a Python program.\n\n"
    "```python\n{program}\n```\n\n"
    "What does this program print? Reply with the integer only."
)


@dataclass(frozen=True)
class Item:
    """A program and its named rival answers. ``answer`` names the rival the program actually prints."""

    item_id: str
    program: str
    rivals: dict[str, int] = field(default_factory=dict)
    answer: str = "current"


@dataclass(frozen=True)
class Prompt:
    """Rendered prompt text and its token ids (no special tokens added beyond the chat template's)."""

    text: str
    ids: list[int]
    prompt_id: str = PROMPT_ID


FAKE_ITEMS: tuple[Item, ...] = (
    Item("fake-000", "a = 4\nb = a + 3\na = 8\nc = b - 1\nprint(a)", {"current": 8, "stale": 4, "distractor": 6}),
    Item("fake-001", "n = 2\nn = n * 5\nm = n + 1\nn = 7\nprint(n)", {"current": 7, "stale": 10, "distractor": 11}),
    Item("fake-002", "x = 6\ny = x\nx = 1\ny = y + 2\nprint(y)", {"current": 8, "stale": 6, "distractor": 1}),
    Item("fake-003", "k = 5\nfor i in range(3):\n    k = k + 2\nj = k - 4\nprint(k)",
         {"current": 11, "stale": 5, "distractor": 7}),
    Item("fake-004", "p = 12\nq = p // 3\np = 2\nq = q + p\nprint(q)", {"current": 6, "stale": 4, "distractor": 12}),
)


def user_text(program: str) -> str:
    """The P1 user message for ``program``."""
    return P1_TEMPLATE.format(program=program)


def _ends_with_open_think(text: str) -> bool:
    """True when ``text`` ends with an unclosed ``<think>`` opener (Olmo Think generation prompt)."""
    stripped = text.rstrip()
    return stripped.endswith("<think>")


def p1b_prefill(text: str) -> str:
    """Assistant prefill after the chat-template generation prompt for P1b.

    Closes a trailing open ``<think>`` when the template forced one, then appends ``Answer: ``.
    """
    if _ends_with_open_think(text):
        return THINK_CLOSE + PREFILL
    return PREFILL


_DPO_TEMPLATE: str | None = None
DPO_TOKENIZER_ID = "allenai/Olmo-3-7B-Think-DPO"
DPO_TOKENIZER_REVISION = "7b18bf927b430ff06376fdfa5610eb3b1b6a5c38"


def _load_dpo_tokenizer():
    """Load the pinned DPO tokenizer from the local cache, downloading that revision on a cache miss."""
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(
            DPO_TOKENIZER_ID, revision=DPO_TOKENIZER_REVISION, local_files_only=True,
        )
    except OSError:
        return AutoTokenizer.from_pretrained(
            DPO_TOKENIZER_ID, revision=DPO_TOKENIZER_REVISION, local_files_only=False,
        )


def dpo_chat_template() -> str:
    """Chat template of the pinned Olmo Think DPO tokenizer."""
    global _DPO_TEMPLATE
    if _DPO_TEMPLATE is not None:
        return _DPO_TEMPLATE
    tok = _load_dpo_tokenizer()
    template = tok.chat_template
    if not template:
        raise ValueError("DPO tokenizer has no chat template")
    _DPO_TEMPLATE = str(template)
    return _DPO_TEMPLATE


def chat_template_for(prompt_template: str | None) -> str | None:
    """Return an override chat template, or None to keep the tokenizer's own template."""
    if prompt_template in (None, "", "native", "sft"):
        return None
    if prompt_template == "dpo":
        return dpo_chat_template()
    raise ValueError(f"unknown prompt_template {prompt_template!r}; known: native, dpo")


def render(tok, program: str, prompt_id: str = PROMPT_ID, chat_template: str | None = None) -> str:
    """Render P1 or P1b through the chat template (thinking off), or raw text if there is none.

    P1b appends the assistant prefill (closing an Olmo ``<think>`` block when present, then
    ``Answer: ``) after the generation prompt so free generation and teacher-forced scoring share
    one sequence whose last token is ``pos_pre_answer``.

    ``chat_template`` overrides the tokenizer template when set, so an SFT prompt can be rendered
    with the DPO template.
    """
    if prompt_id not in KNOWN_PROMPTS:
        raise ValueError(f"unknown prompt_id {prompt_id!r}; known: {KNOWN_PROMPTS}")
    msg = user_text(program)
    if chat_template is not None or getattr(tok, "chat_template", None):
        kwargs: dict = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
        if chat_template is not None:
            kwargs["chat_template"] = chat_template
        try:
            text = tok.apply_chat_template([{"role": "user", "content": msg}], **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            text = tok.apply_chat_template([{"role": "user", "content": msg}], **kwargs)
    else:
        text = msg + "\n"
    if prompt_id == PROMPT_ID_P1B:
        text = text + p1b_prefill(text)
    return text


def encode(tok, text: str) -> list[int]:
    """Token ids of ``text`` without adding BOS/EOS; chat-template special tokens in the text are kept."""
    return list(tok(text, add_special_tokens=False)["input_ids"])


def build(loaded, item: Item, prompt_id: str = PROMPT_ID) -> Prompt:
    """Render and tokenise P1 or P1b for ``item`` with the loaded tokenizer."""
    text = render(loaded.tok, item.program, prompt_id=prompt_id)
    return Prompt(text=text, ids=encode(loaded.tok, text), prompt_id=prompt_id)
