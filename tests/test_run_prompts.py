"""Prompt P1 text, chat-template rendering and the placeholder fake items."""
from __future__ import annotations

import contextlib
import io

from rc.run import prompts


class TemplateTok:
    """Stands in for a tokenizer with a chat template and records the call."""

    chat_template = "stub"

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return "<user>" + messages[0]["content"] + "<assistant>"


class PlainTok:
    chat_template = None


def test_p1_text_is_exact():
    assert prompts.user_text("x = 1\nprint(x)") == (
        "Here is a Python program.\n\n```python\nx = 1\nprint(x)\n```\n\n"
        "What does this program print? Reply with the integer only."
    )


def test_chat_template_gets_one_user_turn_with_thinking_off():
    tok = TemplateTok()
    text = prompts.render(tok, "print(3)")
    (messages, kwargs), = tok.calls
    assert messages == [{"role": "user", "content": prompts.user_text("print(3)")}]
    assert kwargs == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
    assert text == "<user>" + prompts.user_text("print(3)") + "<assistant>"


def test_no_template_falls_back_to_text_and_newline():
    assert prompts.render(PlainTok(), "print(3)") == prompts.user_text("print(3)") + "\n"


def test_p1b_appends_answer_prefill():
    tok = TemplateTok()
    text = prompts.render(tok, "print(3)", prompt_id=prompts.PROMPT_ID_P1B)
    assert text.endswith(prompts.PREFILL)
    assert text == "<user>" + prompts.user_text("print(3)") + "<assistant>" + prompts.PREFILL
    assert prompts.render(PlainTok(), "print(3)", prompt_id="P1b") == prompts.user_text("print(3)") + "\n" + prompts.PREFILL


def test_p1_unchanged_when_rendering_p1b_sibling():
    assert prompts.render(PlainTok(), "print(3)") == prompts.user_text("print(3)") + "\n"
    assert prompts.PROMPT_ID == "P1"


def test_fake_items_are_five_lines_and_print_current():
    assert len(prompts.FAKE_ITEMS) == 5
    assert len({it.item_id for it in prompts.FAKE_ITEMS}) == 5
    for it in prompts.FAKE_ITEMS:
        assert len(it.program.splitlines()) == 5
        assert len(set(it.rivals.values())) == len(it.rivals)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(it.program, {})
        assert out.getvalue() == f"{it.rivals[it.answer]}\n", it.item_id
