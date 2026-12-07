"""Load a model and tokenizer from ``configs/models/<name>.yaml``.

The config gives the Hugging Face id, a pinned commit revision, dtype (bfloat16 unless the config says
otherwise), device and decoding limits. Layer count, width and head count are read from the loaded
model's own config, never from code. If the YAML also states ``n_layers`` or ``hidden_size`` they must
agree with the model config or loading fails.

Attention runs with the eager implementation by default so every pass (scoring, generation, caching,
patching) uses the same kernels and attention probabilities are available to hooks.

Must not import torch or transformers at module top level; must never import rc.grading.
"""
from __future__ import annotations

import pathlib
import re
from dataclasses import dataclass
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[2]
PINNED_SHA = re.compile(r"^[0-9a-f]{40}$")
LAYER_PATHS = ("model.layers", "gpt_neox.layers")
ATTN_NAMES = ("self_attn", "attention")


@dataclass(frozen=True)
class ModelCfg:
    """Fields of a model YAML that loading reads. Other YAML keys are ignored."""

    name: str
    hf_id: str
    revision: str
    tokenizer_revision: str
    dtype: str = "bfloat16"
    device: str = "cpu"
    max_new_tokens: int = 8
    attn_implementation: str = "eager"
    n_layers: int | None = None
    hidden_size: int | None = None


def load_cfg(name_or_path: str | pathlib.Path, **overrides: Any) -> ModelCfg:
    """Read a model YAML by name (``configs/models/<name>.yaml``) or path; ``overrides`` replace fields."""
    import yaml

    p = pathlib.Path(name_or_path)
    if not p.exists():
        p = ROOT / "configs" / "models" / f"{name_or_path}.yaml"
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    d.setdefault("tokenizer_revision", d.get("revision"))
    d.update(overrides)
    return ModelCfg(**{k: d[k] for k in ModelCfg.__dataclass_fields__ if k in d})


@dataclass
class Loaded:
    """A loaded model with its tokenizer, config and the architecture facts hooks need."""

    model: Any
    tok: Any
    cfg: ModelCfg
    n_layers: int
    d_model: int
    n_heads: int
    layers: Any

    @property
    def device(self) -> str:
        return self.cfg.device

    def attn(self, layer: int):
        """The attention module of decoder layer ``layer``; its output is (attn_output, attn_weights)."""
        block = self.layers[layer]
        for name in ATTN_NAMES:
            if hasattr(block, name):
                return getattr(block, name)
        raise AttributeError(f"no attention module on {type(block).__name__}")

    def mlp(self, layer: int):
        """The MLP module of decoder layer ``layer``."""
        return self.layers[layer].mlp

    def embed(self):
        """The token embedding module; its output is the residual stream before layer 0."""
        return self.model.get_input_embeddings()


def find_layers(model):
    """Return the decoder-layer ModuleList of a supported causal LM (unwrapping PEFT wrappers if present)."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    for path in LAYER_PATHS:
        obj = base
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        return obj
    raise AttributeError(f"unsupported architecture {type(model).__name__}: no decoder layers at {LAYER_PATHS}")


def wrap(model, tok, cfg: ModelCfg) -> Loaded:
    """Build a Loaded from an already constructed model, reading sizes from ``model.config``."""
    mc = model.config
    n_layers, d_model, n_heads = mc.num_hidden_layers, mc.hidden_size, mc.num_attention_heads
    layers = find_layers(model)
    if len(layers) != n_layers:
        raise ValueError(f"{cfg.name}: model has {len(layers)} layers but config says {n_layers}")
    for key, got in (("n_layers", n_layers), ("hidden_size", d_model)):
        want = getattr(cfg, key)
        if want is not None and want != got:
            raise ValueError(f"{cfg.name}: YAML {key}={want} disagrees with model config {got}")
    for p in model.parameters():
        p.requires_grad_(False)
    return Loaded(model=model, tok=tok, cfg=cfg, n_layers=n_layers, d_model=d_model, n_heads=n_heads, layers=layers)


def load(cfg: ModelCfg | str | pathlib.Path, local_files_only: bool = False) -> Loaded:
    """Load the pinned model revision in eval mode with gradients off. Refuses unpinned revisions."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not isinstance(cfg, ModelCfg):
        cfg = load_cfg(cfg)
    for key in ("revision", "tokenizer_revision"):
        rev = getattr(cfg, key)
        if not PINNED_SHA.match(str(rev)):
            raise RuntimeError(f"{cfg.name}: {key} {rev!r} is not a pinned 40-character commit sha")
    tok = AutoTokenizer.from_pretrained(cfg.hf_id, revision=cfg.tokenizer_revision, local_files_only=local_files_only)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.hf_id,
        revision=cfg.revision,
        dtype=getattr(torch, cfg.dtype),
        attn_implementation=cfg.attn_implementation,
        local_files_only=local_files_only,
    )
    model = model.eval().to(cfg.device)
    return wrap(model, tok, cfg)


def load_random_init(cfg: ModelCfg | str | pathlib.Path, seed: int = 0, local_files_only: bool = False) -> Loaded:
    """The pinned architecture and tokenizer with freshly initialised weights (seed ``seed``), for random-init controls."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if not isinstance(cfg, ModelCfg):
        cfg = load_cfg(cfg)
    for key in ("revision", "tokenizer_revision"):
        rev = getattr(cfg, key)
        if not PINNED_SHA.match(str(rev)):
            raise RuntimeError(f"{cfg.name}: {key} {rev!r} is not a pinned 40-character commit sha")
    tok = AutoTokenizer.from_pretrained(cfg.hf_id, revision=cfg.tokenizer_revision, local_files_only=local_files_only)
    conf = AutoConfig.from_pretrained(cfg.hf_id, revision=cfg.revision, local_files_only=local_files_only)
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(
        conf, dtype=getattr(torch, cfg.dtype), attn_implementation=cfg.attn_implementation
    )
    model = model.eval().to(cfg.device)
    return wrap(model, tok, cfg)


def wrap_adapter(base: Loaded, adapter_path: str | pathlib.Path, local_files_only: bool = False) -> Loaded:
    """Attach a saved PEFT LoRA adapter to ``base``, put it in eval mode with gradients disabled."""
    from peft import PeftModel

    adapted = PeftModel.from_pretrained(base.model, str(adapter_path), local_files_only=local_files_only)
    adapted = adapted.eval().to(base.cfg.device)
    for p in adapted.parameters():
        p.requires_grad_(False)
    return Loaded(
        model=adapted,
        tok=base.tok,
        cfg=base.cfg,
        n_layers=base.n_layers,
        d_model=base.d_model,
        n_heads=base.n_heads,
        layers=find_layers(adapted),
    )


def load_adapter(
    cfg: ModelCfg | str | pathlib.Path,
    adapter_path: str | pathlib.Path,
    local_files_only: bool = False,
) -> Loaded:
    """Load the pinned base model, attach a saved E4 LoRA adapter, and return ``Loaded`` in eval mode."""
    base = load(cfg, local_files_only=local_files_only)
    return wrap_adapter(base, adapter_path, local_files_only=local_files_only)
