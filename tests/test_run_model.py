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


def test_qwen_config_is_pinned():
    """Decision D6: model revision matches the tokenizer commit (40-char sha)."""
    cfg = model.load_cfg("qwen3-4b")
    assert model.PINNED_SHA.match(cfg.revision)
    assert cfg.revision == cfg.tokenizer_revision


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


def test_load_adapter_pythia_eval_no_grad_and_hooks(tmp_path):
    import torch
    from peft import LoraConfig, get_peft_model

    base = load_pythia()
    pm = get_peft_model(
        load_pythia().model,
        LoraConfig(r=4, lora_alpha=8, target_modules=["query_key_value"], task_type="CAUSAL_LM"),
    )
    for n, p in pm.named_parameters():
        if "lora_B" in n:
            torch.nn.init.ones_(p)
    adapter_dir = tmp_path / "adapter"
    pm.save_pretrained(adapter_dir)

    adapted = model.load_adapter(PYTHIA, adapter_dir, local_files_only=True)
    assert not adapted.model.training
    assert not any(p.requires_grad for p in adapted.model.parameters())
    assert (adapted.n_layers, adapted.d_model, adapted.n_heads) == (base.n_layers, base.d_model, base.n_heads)
    assert len(adapted.layers) == base.n_layers
    assert adapted.attn(0) is not None and adapted.mlp(0) is not None and adapted.embed() is not None

    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        torch.testing.assert_close(adapted.model(input_ids=ids).logits, pm.eval()(input_ids=ids).logits)
        assert not torch.allclose(adapted.model(input_ids=ids).logits, base.model(input_ids=ids).logits)


def test_wrap_adapter_qwen3_unwraps_layers(tmp_path):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3Config, Qwen3ForCausalLM

    qcfg = Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=32,
    )
    qcfg._attn_implementation = "eager"
    pm = get_peft_model(
        Qwen3ForCausalLM(qcfg),
        LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"),
    )
    adapter_dir = tmp_path / "qwen_adapter"
    pm.save_pretrained(adapter_dir)

    mcfg = model.ModelCfg(name="tiny-qwen3", hf_id="tiny", revision="0" * 40, tokenizer_revision="0" * 40)
    base = model.wrap(Qwen3ForCausalLM(qcfg).eval(), None, mcfg)
    adapted = model.wrap_adapter(base, adapter_dir)
    assert not adapted.model.training
    assert not any(p.requires_grad for p in adapted.model.parameters())
    assert len(adapted.layers) == 2
    assert adapted.attn(0) is not None and adapted.mlp(0) is not None and adapted.embed() is not None
    with torch.no_grad():
        assert adapted.model(input_ids=torch.tensor([[1, 2, 3]])).logits.shape == (1, 3, 64)
