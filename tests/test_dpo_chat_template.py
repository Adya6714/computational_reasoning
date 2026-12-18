"""DPO chat template loads from the local cache, then downloads the pinned revision."""
from __future__ import annotations

import pytest

from rc.run import prompts


class _Tok:
    def __init__(self, template: str = "dpo-template"):
        self.chat_template = template


def test_dpo_template_uses_the_local_cache_when_present(monkeypatch):
    calls = []

    def fake_from_pretrained(model_id, revision=None, local_files_only=False):
        calls.append((model_id, revision, local_files_only))
        return _Tok("cached")

    monkeypatch.setattr(prompts, "_DPO_TEMPLATE", None)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", fake_from_pretrained)
    assert prompts.dpo_chat_template() == "cached"
    assert calls == [(prompts.DPO_TOKENIZER_ID, prompts.DPO_TOKENIZER_REVISION, True)]


def test_dpo_template_downloads_the_pinned_revision_after_a_cache_miss(monkeypatch):
    calls = []

    def fake_from_pretrained(model_id, revision=None, local_files_only=False):
        calls.append((model_id, revision, local_files_only))
        if local_files_only:
            raise OSError("couldn't connect to huggingface.co")
        return _Tok("downloaded")

    monkeypatch.setattr(prompts, "_DPO_TEMPLATE", None)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", fake_from_pretrained)
    assert prompts.dpo_chat_template() == "downloaded"
    assert calls == [
        (prompts.DPO_TOKENIZER_ID, prompts.DPO_TOKENIZER_REVISION, True),
        (prompts.DPO_TOKENIZER_ID, prompts.DPO_TOKENIZER_REVISION, False),
    ]


def test_dpo_template_does_not_download_when_the_cache_hit_has_no_template(monkeypatch):
    calls = []

    def fake_from_pretrained(model_id, revision=None, local_files_only=False):
        calls.append(local_files_only)
        return _Tok("")

    monkeypatch.setattr(prompts, "_DPO_TEMPLATE", None)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", fake_from_pretrained)
    with pytest.raises(ValueError, match="no chat template"):
        prompts.dpo_chat_template()
    assert calls == [True]
