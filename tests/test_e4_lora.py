"""E4 module arms: rank matching of trainable parameters and fused q/k/v row masks."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from peft import get_peft_model  # noqa: E402
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, Qwen3Config, Qwen3ForCausalLM  # noqa: E402

from rc.exp.e4_train import (  # noqa: E402
    MODULE_ARMS,
    apply_row_masks,
    count_trainable,
    detect_arch,
    format_plan,
    lora_config,
    plan_arms,
)

PYTHIA = "EleutherAI/pythia-70m-deduped"
PYTHIA_REV = "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c"


def pythia_cached() -> bool:
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(PYTHIA, "config.json", revision=PYTHIA_REV), str)


needs_pythia = pytest.mark.skipif(not pythia_cached(), reason="Pythia-70M not in the local Hugging Face cache")


def tiny_neox():
    torch.manual_seed(0)
    cfg = GPTNeoXConfig(vocab_size=128, hidden_size=64, num_attention_heads=4, intermediate_size=256,
                        num_hidden_layers=2, max_position_embeddings=64)
    return GPTNeoXForCausalLM(cfg).eval()


def tiny_qwen3():
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=64)
    return Qwen3ForCausalLM(cfg).eval()


def peft_arm(model, plan):
    arch = detect_arch(model)
    pm = get_peft_model(model, lora_config(plan, arch.layers_path))
    masked = apply_row_masks(pm, plan, arch.family, arch.n_heads)
    return pm, masked


@pytest.mark.parametrize("make", [tiny_neox, tiny_qwen3])
def test_restricted_arms_match_full_within_5_percent(make):
    plans = plan_arms(make(), rank=16, alpha=32)
    print(format_plan(plans))
    full = plans["FULL"].trainable
    for arm in MODULE_ARMS:
        assert abs(plans[arm].trainable / full - 1) <= 0.05
        assert plans[arm].alpha / plans[arm].rank == 2.0


@pytest.mark.parametrize("make", [tiny_neox, tiny_qwen3])
def test_built_adapters_train_exactly_the_planned_count(make):
    for arm, plan in plan_arms(make(), rank=16, alpha=32).items():
        pm, masked = peft_arm(make(), plan)
        assert count_trainable(pm, masked) == plan.trainable, arm


def test_qwen3_targets_all_seven_projections():
    plans = plan_arms(tiny_qwen3())
    assert len(plans["FULL"].targets) == 7 and not plans["FULL"].missing_parts
    assert plans["QK"].targets == ["self_attn.q_proj", "self_attn.k_proj"]
    assert plans["OV"].targets == ["self_attn.v_proj", "self_attn.o_proj"]
    assert plans["MLP"].targets == ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def test_neox_has_no_gate_and_uses_fused_rows():
    plans = plan_arms(tiny_neox())
    assert plans["FULL"].missing_parts == ["gate"] and plans["MLP"].missing_parts == ["gate"]
    assert plans["FULL"].kept_parts == {}
    assert plans["QK"].kept_parts == {"attention.query_key_value": ["q", "k"]}
    assert plans["OV"].kept_parts == {"attention.query_key_value": ["v"]}


def test_tolerance_violation_raises():
    with pytest.raises(ValueError, match="of FULL"):
        plan_arms(tiny_neox(), rank=1, tolerance=0.0001)


def _qkv_parts(model, x):
    attn = model.gpt_neox.layers[0].attention
    hd = attn.head_size
    out = attn.query_key_value(x).view(*x.shape[:-1], -1, 3 * hd)
    return out.chunk(3, dim=-1)


@pytest.mark.parametrize("arm,changed", [("QK", (True, True, False)), ("OV", (False, False, True))])
def test_row_masks_follow_neox_qkv_layout_through_training(arm, changed):
    """After optimizer steps, only the kept parts of the fused projection's output move."""
    base = tiny_neox()
    x = torch.randn(2, 5, 64, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        before = _qkv_parts(base, x)
    plan = plan_arms(base, arms=[arm])[arm]
    pm, _ = peft_arm(tiny_neox(), plan)
    opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.0)
    ids = torch.randint(0, 128, (4, 12), generator=torch.Generator().manual_seed(2))
    pm.train()
    for _ in range(3):
        loss = pm(input_ids=ids, labels=ids).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
    pm.eval()
    with torch.no_grad():
        after = _qkv_parts(pm.base_model.model, x)
    for name, b, a, moved in zip("qkv", before, after, changed):
        assert (not torch.equal(a, b)) == moved, (arm, name)


@needs_pythia
def test_pythia_70m_parameter_counts():
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(PYTHIA, revision=PYTHIA_REV, local_files_only=True)
    plans = plan_arms(model, rank=16, alpha=32)
    print(format_plan(plans))
    got = {a: (p.rank, p.trainable) for a, p in plans.items()}
    assert got == {"FULL": (16, 786432), "QK": (85, 783360), "OV": (64, 786432), "MLP": (26, 798720)}
    for arm, plan in plans.items():
        fresh = AutoModelForCausalLM.from_pretrained(PYTHIA, revision=PYTHIA_REV, local_files_only=True)
        pm, masked = peft_arm(fresh, plan)
        assert count_trainable(pm, masked) == plan.trainable, arm
