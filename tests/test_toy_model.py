"""Toy transformer: Step 8 shape, causality, parameter groups."""
from __future__ import annotations

import pytest
import torch

from rc.toy.model import ToyConfig, ToyTransformer, param_group


def test_default_config_matches_step_8_spec():
    cfg = ToyConfig()
    assert (cfg.vocab_size, cfg.n_layers, cfg.d_model, cfg.n_heads, cfg.d_mlp, cfg.n_ctx) == (
        2048, 4, 256, 8, 1024, 512)


def test_forward_shape_and_context_limit():
    torch.manual_seed(0)
    model = ToyTransformer(ToyConfig(n_ctx=16))
    assert model(torch.randint(0, 2048, (2, 16))).shape == (2, 16, 2048)
    with pytest.raises(ValueError):
        model(torch.randint(0, 2048, (1, 17)))


def test_causal_and_position_sensitive():
    torch.manual_seed(0)
    model = ToyTransformer(ToyConfig(n_layers=2)).eval()
    ids = torch.randint(0, 2048, (1, 12))
    changed = ids.clone()
    changed[0, 8] = (ids[0, 8] + 1) % 2048
    with torch.no_grad():
        a, b = model(ids), model(changed)
        torch.testing.assert_close(a[:, :8], b[:, :8])
        assert not torch.allclose(a[:, 8:], b[:, 8:])
        swapped = ids.clone()
        swapped[0, [2, 5]] = ids[0, [5, 2]]
        assert not torch.allclose(model(swapped)[:, -1], a[:, -1])


def test_groups_cover_each_block_projection():
    model = ToyTransformer(ToyConfig())
    names = [n for n, _ in model.named_parameters()]
    by_group: dict = {}
    for n in names:
        by_group.setdefault(param_group(n), []).append(n)
    assert len(by_group["QK"]) == len(by_group["OV"]) == len(by_group["MLP"]) == 2 * 4
    assert all("q_proj" in n or "k_proj" in n for n in by_group["QK"])
    assert all("v_proj" in n or "o_proj" in n for n in by_group["OV"])
    assert all(".mlp." in n for n in by_group["MLP"])
    assert None not in by_group
    assert "embed.weight" in by_group["other"] and "unembed.weight" in by_group["other"]
    assert "ln_f.weight" in by_group["other"] and "blocks.0.ln1.weight" in by_group["other"]
