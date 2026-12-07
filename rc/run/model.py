"""SWARM-GENERATED | role=interp | item=3.1 | date=2026-12-04

Config-driven model loading. No model name, layer count, hidden size, device or dtype
is hardcoded in logic: everything comes from ``configs/models/<name>.yaml``.

GPU notes (Qwen3-4B): dtype bfloat16 -> declare a looser parity tolerance; apply the
non-thinking chat template; longer contexts -> re-check token-length matching with the Qwen tokenizer.
Must never import rc.grading.
"""
from __future__ import annotations

import pathlib
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parents[2]
UNPINNED_PREFIXES = ("PENDING", "RESOLVE", "TODO")


@dataclass
class ModelCfg:
    name: str
    hf_id: str
    revision: str
    tokenizer_revision: str
    family: str
    layers_path: str
    n_layers: int
    hidden_size: int
    chat_template: str
    dtype: str
    device: str


def load_cfg(name_or_path: str) -> ModelCfg:
    import yaml
    p = pathlib.Path(name_or_path)
    if not p.exists():
        p = ROOT / "configs" / "models" / f"{name_or_path}.yaml"
    d = yaml.safe_load(p.read_text())
    return ModelCfg(**{k: d[k] for k in ModelCfg.__dataclass_fields__})


def get_layers(model, cfg_or_path):
    path = cfg_or_path.layers_path if hasattr(cfg_or_path, "layers_path") else cfg_or_path
    obj = model
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


@dataclass
class Loaded:
    model: object
    tok: object
    cfg: ModelCfg


def load_model(name: str, threads: int = 4, local_files_only: bool = False) -> Loaded:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(threads)
    cfg = load_cfg(name)
    if cfg.revision.startswith(UNPINNED_PREFIXES):
        raise RuntimeError(f"{cfg.name}: revision {cfg.revision!r} is a placeholder; resolve and pin before running")
    dt = getattr(torch, cfg.dtype)
    tok = AutoTokenizer.from_pretrained(cfg.hf_id, revision=cfg.tokenizer_revision, local_files_only=local_files_only)
    model = AutoModelForCausalLM.from_pretrained(cfg.hf_id, revision=cfg.revision, torch_dtype=dt,
                                                 local_files_only=local_files_only).eval().to(cfg.device)
    layers = get_layers(model, cfg)
    assert len(layers) == cfg.n_layers, (len(layers), cfg.n_layers)
    assert model.config.hidden_size == cfg.hidden_size
    for p in model.parameters():
        p.requires_grad_(False)
    return Loaded(model, tok, cfg)


def from_checkpoint(path: str, base_name: str, threads: int = 4) -> Loaded:
    """Load a locally trained checkpoint (E4) with the tokenizer/cfg of its base model."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(threads)
    cfg = load_cfg(base_name)
    tok = AutoTokenizer.from_pretrained(cfg.hf_id, revision=cfg.tokenizer_revision)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=getattr(torch, cfg.dtype)).eval().to(cfg.device)
    for p in model.parameters():
        p.requires_grad_(False)
    return Loaded(model, tok, cfg)


def random_init(name: str, seed: int = 0, threads: int = 4) -> Loaded:
    """Same architecture and tokenizer, random weights (control for 'features exist without training')."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(threads)
    cfg = load_cfg(name)
    tok = AutoTokenizer.from_pretrained(cfg.hf_id, revision=cfg.tokenizer_revision)
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(cfg.hf_id, revision=cfg.revision)).eval().to(cfg.device)
    for p in model.parameters():
        p.requires_grad_(False)
    return Loaded(model, tok, cfg)
