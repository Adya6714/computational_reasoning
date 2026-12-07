"""Answer-only loss, the 200-step CPU training run, and sha256-checked checkpoints."""
from __future__ import annotations

import json

import pytest
import torch

from rc.toy.data import builtin_items, corpus
from rc.toy.model import ToyConfig, ToyTransformer
from rc.toy.tokenizer import ByteBPE
from rc.toy.train import (
    IGNORE,
    TrainConfig,
    encode_items,
    evaluate,
    load_checkpoint,
    save_checkpoint,
    train,
)


@pytest.fixture(scope="module")
def tok() -> ByteBPE:
    return ByteBPE.train(corpus(builtin_items()), vocab_size=2048)


def test_labels_cover_only_answer_and_eos(tok):
    items = builtin_items()
    for item, ex in zip(items, encode_items(tok, items, 512)):
        assert len(ex.ids) == len(ex.labels)
        kept = [t for t in ex.labels if t != IGNORE]
        assert kept[-1] == tok.eos_id
        assert tok.decode(kept) == item.target()
        n_prompt = len(ex.labels) - len(kept)
        assert ex.labels[:n_prompt] == [IGNORE] * n_prompt
        assert ex.ids[0] == tok.bos_id and tok.decode(ex.ids[1:n_prompt + 1]) == item.prompt


def test_200_cpu_steps_reduce_answer_loss(tok):
    items = builtin_items()
    examples = encode_items(tok, items, 512)
    torch.manual_seed(0)
    model = ToyTransformer(ToyConfig())
    before = evaluate(model, examples, tok.pad_id)
    losses = train(model, examples, TrainConfig(steps=200, seed=0), tok.pad_id)
    after = evaluate(model, examples, tok.pad_id)
    print(f"answer_loss {before['answer_loss']:.4f} -> {after['answer_loss']:.4f}, "
          f"accuracy {before['answer_accuracy']:.2f} -> {after['answer_accuracy']:.2f}")
    assert len(losses) == 200
    assert sum(losses[-10:]) / 10 < 0.1 * sum(losses[:10]) / 10
    assert after["answer_loss"] < 0.1 * before["answer_loss"]


def test_checkpoint_round_trip_and_sha256(tok, tmp_path):
    torch.manual_seed(0)
    model = ToyTransformer(ToyConfig(n_layers=1, d_model=32, n_heads=4, d_mlp=64, n_ctx=128))
    record = save_checkpoint(tmp_path / "ckpt", model, tok, {"note": "test"})
    assert set(record["files"]) == {"model.safetensors", "model_config.json", "tokenizer.json"}
    assert all(len(h) == 64 for h in record["files"].values())
    assert json.loads((tmp_path / "ckpt" / "checkpoint.json").read_text())["meta"] == {"note": "test"}

    loaded, loaded_tok, _ = load_checkpoint(tmp_path / "ckpt")
    ids = torch.tensor([[tok.bos_id] + tok.encode("a = [1]\nb = a")])
    with torch.no_grad():
        torch.testing.assert_close(loaded(ids), model.eval()(ids), rtol=0, atol=0)
    assert loaded_tok.to_dict() == tok.to_dict()

    with pytest.raises(FileExistsError):
        save_checkpoint(tmp_path / "ckpt", model, tok)
    weights = tmp_path / "ckpt" / "model.safetensors"
    weights.write_bytes(weights.read_bytes()[:-1] + b"\x00")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        load_checkpoint(tmp_path / "ckpt")
