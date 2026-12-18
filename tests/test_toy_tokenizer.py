"""Byte-level BPE: round trips, vocabulary bounds, determinism, persistence."""
from __future__ import annotations

import pytest

from rc.toy.data import builtin_items, corpus
from rc.toy.tokenizer import ByteBPE


@pytest.fixture(scope="module")
def tok() -> ByteBPE:
    return ByteBPE.train(corpus(builtin_items()), vocab_size=2048)


def test_round_trip_on_corpus_and_unseen_text(tok):
    for text in corpus(builtin_items()) + ["héllo wörld \t\n  ✓ 12345", ""]:
        assert tok.decode(tok.encode(text)) == text


def test_vocab_bounds_and_specials(tok):
    assert tok.vocab_size == 2048
    assert 259 < tok.n_tokens <= 2048
    ids = [i for t in corpus(builtin_items()) for i in tok.encode(t)]
    assert max(ids) < tok.n_tokens
    assert not {tok.pad_id, tok.bos_id, tok.eos_id} & set(ids)


def test_merges_compress_and_digits_stay_single(tok):
    text = builtin_items()[0].prompt
    assert len(tok.encode(text)) < len(text.encode())
    for d in "0123456789":
        assert tok.encode(d) == [ord(d)]
    assert len(tok.encode(" 38")) == 2


def test_small_vocab_fills_exactly():
    small = ByteBPE.train(corpus(builtin_items()), vocab_size=300)
    assert small.n_tokens == 300


def test_training_is_deterministic_and_save_load_round_trips(tok, tmp_path):
    again = ByteBPE.train(corpus(builtin_items()), vocab_size=2048)
    assert again.merges == tok.merges
    loaded = ByteBPE.load(tok.save(tmp_path / "tok.json"))
    assert loaded.to_dict() == tok.to_dict()
    text = builtin_items()[3].prompt
    assert loaded.encode(text) == tok.encode(text)
