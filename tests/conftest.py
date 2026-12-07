"""Shared pytest fixtures."""

from __future__ import annotations

import socket

import pytest


@pytest.fixture(autouse=True)
def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _disabled(*_args, **_kwargs):
        raise RuntimeError("network disabled in tests")

    monkeypatch.setattr(socket.socket, "connect", _disabled)


@pytest.fixture(scope="session")
def qwen_tok():
    """The pinned Qwen3-4B tokenizer from the local Hugging Face cache; skips when it is not cached."""
    from rc.gen.align import load_tokenizer

    try:
        return load_tokenizer(local_only=True)
    except Exception as exc:
        pytest.skip(f"pinned Qwen3-4B tokenizer not in the local cache: {exc}")
