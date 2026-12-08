"""Heavy dress-rehearsal checks for Qwen3-0.6B (excluded from ``make test``)."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from huggingface_hub import try_to_load_from_cache

from rc.exp.e4_train import ARM_PARTS, FAMILY_MODULES, _arm_targets, detect_arch, plan_arms
from rc.gen.align import load_tokenizer
from rc.run.model import load_cfg
from rc.run.prompts import render
from rc.run.score import end_of_turn_token

pytestmark = pytest.mark.heavy

ROOT = Path(__file__).resolve().parents[2]
MODEL_YAML = ROOT / "configs" / "models" / "qwen3-0.6b.yaml"
REHEARSAL = ROOT / "configs" / "rehearsal"
HF_ID = "Qwen/Qwen3-0.6B"
REV = "c1899de289a04d12100db370d81485cdf75e47ca"


def qwen06_weights_cached() -> bool:
    for name in ("model.safetensors", "model.safetensors.index.json"):
        if isinstance(try_to_load_from_cache(HF_ID, name, revision=REV), str):
            return True
    return False


needs_weights = pytest.mark.skipif(
    not qwen06_weights_cached(),
    reason="Qwen3-0.6B weights not in the local Hugging Face cache (tokenizer-only is not enough)",
)


def test_rehearsal_configs_exist_and_parse():
    names = [
        "e0_local.yaml",
        "e1_local.yaml",
        "e2_local.yaml",
        "e4_full_bind.yaml",
        "e4_full_shuf.yaml",
        "e4_full_neutral.yaml",
        "e4_qk_bind.yaml",
        "e5_local.yaml",
    ]
    for name in names:
        path = REHEARSAL / name
        assert path.is_file(), name
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(cfg, dict)


def test_qwen06_yaml_rehearsal_keys():
    cfg = yaml.safe_load(MODEL_YAML.read_text(encoding="utf-8"))
    assert cfg["enable_thinking"] is False
    assert cfg["chat_template"] == "non_thinking"
    assert cfg["device"] == "auto"
    assert cfg["dtype"] == "float32"
    assert cfg.get("rehearsal", {}).get("deterministic") is False
    mcfg = load_cfg(MODEL_YAML)
    assert mcfg.hf_id == HF_ID
    assert mcfg.revision == REV


def test_chat_template_thinking_off_and_im_end():
    tok = load_tokenizer(str(MODEL_YAML))
    assert getattr(tok, "chat_template", None)
    rendered = render(tok, "What does this program print?")
    assert isinstance(rendered, str) and rendered
    # Qwen3 non-thinking still emits an empty think block; content must be empty.
    assert "<think>\n\n</think>" in rendered or "<think></think>" in rendered.replace("\n", "")
    assert end_of_turn_token(tok) == "<|im_end|>"


def test_lora_arm_targets_match_qwen_projections():
    targets_full, _, missing = _arm_targets("qwen3", "FULL")
    assert not missing
    names = {t.split(".")[-1] for t in targets_full}
    assert names == {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }
    assert _arm_targets("qwen3", "QK")[0] == ["self_attn.q_proj", "self_attn.k_proj"]
    assert _arm_targets("qwen3", "OV")[0] == ["self_attn.v_proj", "self_attn.o_proj"]
    assert _arm_targets("qwen3", "MLP")[0] == ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
    assert FAMILY_MODULES["qwen3"]["q"] == "self_attn.q_proj"
    assert set(ARM_PARTS["FULL"]) == {"q", "k", "v", "o", "gate", "up", "down"}


def test_rehearse_script_has_repr_hook_and_stages():
    text = (ROOT / "scripts" / "rehearse_local.sh").read_text(encoding="utf-8")
    assert "REPR_HOOK_BEGIN" in text and "REPR_HOOK_END" in text
    for needle in ("rc run score", "rc e1 probes", "rc e2 sweep", "rc e2 localize", "rc e4 train", "rc e5 attrib"):
        assert needle in text
    assert "<|im_end|>" in text


def test_gpu_e0_session_script_prints_destroy_only():
    text = (ROOT / "scripts" / "gpu_e0_session.sh").read_text(encoding="utf-8")
    assert "nvidia-smi" in text
    assert "make test-gpu" in text
    assert "dirty git tree" in text
    assert 'echo "jl destroy' in text
    # The destroy command is only printed, never executed as a bare shell call.
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("jl destroy") and "echo" not in stripped:
            pytest.fail(f"gpu_e0_session.sh must not run destroy: {stripped}")


@needs_weights
def test_qwen_decoder_layers_and_lora_attach():
    from rc.run import model as rc_model

    loaded = rc_model.load(load_cfg(MODEL_YAML, device="cpu", dtype="float32"), local_files_only=True)
    assert loaded.n_layers == 28
    layers = loaded.layers
    assert len(layers) == 28
    layer0 = layers[0]
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        assert hasattr(layer0.self_attn, name)
    for name in ("gate_proj", "up_proj", "down_proj"):
        assert hasattr(layer0.mlp, name)
    arch = detect_arch(loaded.model)
    assert arch.layers_path == "model.layers"
    plans = plan_arms(loaded.model, arms=["FULL", "QK", "OV", "MLP"], rank=8, alpha=16)
    assert plans["QK"].targets == ["self_attn.q_proj", "self_attn.k_proj"]
    assert plans["OV"].targets == ["self_attn.v_proj", "self_attn.o_proj"]
    assert plans["MLP"].targets == ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
