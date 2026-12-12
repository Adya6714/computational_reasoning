"""Plants change exactly the parameters their mode allows."""
from __future__ import annotations

import pytest
import torch

from rc.toy.data import builtin_items, corpus
from rc.toy.model import ToyConfig, ToyTransformer, param_group
from rc.toy.plant import plant, trainable_names
from rc.toy.tokenizer import ByteBPE
from rc.toy.train import TrainConfig, encode_items

STEPS = TrainConfig(steps=5, batch_size=4, warmup_steps=1, seed=1, stale=True)


@pytest.fixture(scope="module")
def setup():
    items = builtin_items()
    tok = ByteBPE.train(corpus(items), vocab_size=2048)
    examples = encode_items(tok, items, 512, stale=True)
    torch.manual_seed(0)
    return ToyTransformer(ToyConfig()), examples, tok.pad_id


def _changed(base, tuned) -> set[str]:
    b, t = base.state_dict(), tuned.state_dict()
    return {n for n in b if not torch.equal(b[n], t[n])}


def test_qk_only_plant_changes_only_query_and_key_weights(setup):
    base, examples, pad = setup
    before = {n: v.clone() for n, v in base.state_dict().items()}
    tuned, names, _ = plant(base, examples, "qk", STEPS, pad)
    changed = _changed(base, tuned)
    qk = {n for n, _ in base.named_parameters() if param_group(n) == "QK"}
    assert set(names) == qk
    assert changed == qk
    assert all(".q_proj." in n or ".k_proj." in n for n in changed)
    assert all(torch.equal(before[n], v) for n, v in base.state_dict().items())
    assert all(p.requires_grad for p in tuned.parameters())


def test_mlp_only_plant_changes_only_mlp_weights(setup):
    base, examples, pad = setup
    tuned, _, _ = plant(base, examples, "mlp", STEPS, pad)
    assert _changed(base, tuned) == {n for n, _ in base.named_parameters() if param_group(n) == "MLP"}


def test_full_plant_changes_every_parameter(setup):
    base, examples, pad = setup
    tuned, names, _ = plant(base, examples, "full", STEPS, pad)
    assert set(names) == {n for n, _ in base.named_parameters()}
    changed = _changed(base, tuned)
    assert {param_group(n) for n in changed} >= {"QK", "OV", "MLP", "other"}
    assert len(changed) >= len(names) - 1


def test_unknown_mode_rejected(setup):
    with pytest.raises(ValueError, match="unknown plant mode"):
        trainable_names(setup[0], "attention")
