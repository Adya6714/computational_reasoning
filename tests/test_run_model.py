"""Model loading: pinned revisions, dtype from config, sizes read from the model config."""
from __future__ import annotations

import pytest

from rc.run import model

PYTHIA = "pythia-70m-deduped"


def load_pythia(**overrides):
    try:
        return model.load(model.load_cfg(PYTHIA, **overrides), local_files_only=True)
    except OSError as e:
        pytest.skip(f"{PYTHIA} not in the local Hugging Face cache: {e}")


def test_load_cfg_reads_yaml_and_defaults(tmp_path):
    cfg = model.load_cfg(PYTHIA)
    assert cfg.hf_id == "EleutherAI/pythia-70m-deduped"
    assert model.PINNED_SHA.match(cfg.revision)
    p = tmp_path / "m.yaml"
    p.write_text("name: m\nhf_id: org/m\nrevision: " + "a" * 40 + "\n")
    cfg = model.load_cfg(p)
    assert (cfg.dtype, cfg.tokenizer_revision, cfg.attn_implementation) == ("bfloat16", "a" * 40, "eager")


@pytest.mark.parametrize("rev", ["RESOLVE_AT_STEP_6", "main", "abc123"])
def test_unpinned_revision_is_refused_before_download(rev):
    cfg = model.load_cfg(PYTHIA, revision=rev)
    with pytest.raises(RuntimeError, match="pinned"):
        model.load(cfg, local_files_only=True)


def test_qwen_config_is_not_yet_pinned():
    with pytest.raises(RuntimeError, match="pinned"):
        model.load("qwen3-4b", local_files_only=True)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_pythia_sizes_come_from_model_config(dtype):
    import torch

    L = load_pythia(dtype=dtype)
    mc = L.model.config
    assert (L.n_layers, L.d_model, L.n_heads) == (mc.num_hidden_layers, mc.hidden_size, mc.num_attention_heads)
    assert (L.n_layers, L.d_model) == (6, 512)
    assert L.model.dtype == getattr(torch, dtype)
    assert mc._attn_implementation == "eager"
    assert not L.model.training
    assert not any(p.requires_grad for p in L.model.parameters())


def test_yaml_size_disagreeing_with_model_config_fails():
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    m = GPTNeoXForCausalLM(GPTNeoXConfig(vocab_size=50, hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                                         intermediate_size=32, max_position_embeddings=32))
    cfg = model.ModelCfg(name="t", hf_id="t", revision="a" * 40, tokenizer_revision="a" * 40, n_layers=3)
    with pytest.raises(ValueError, match="n_layers"):
        model.wrap(m, None, cfg)
