"""SWARM-GENERATED | role=interp | item=3.4 | date=2026-12-04

Plain PyTorch capture / patch hooks on decoder-layer OUTPUTS (the residual stream after block L).

Hook placement
  * GPT-NeoX (Pythia): layer output = x + attn(ln1(x)) + mlp(ln2(x))  (parallel residual,
    ``use_parallel_residual=True``): attention and MLP read the same input x, so there is no
    "after attention, before MLP" residual site. Our site is the post-block residual only.
  * Qwen3 (Llama-style, sequential residual): the same decoder-layer-output site.
  ``hidden_states[L+1]`` from ``output_hidden_states`` equals the output of layer L, except the
  LAST entry, which has the final layer norm applied (HF behaviour); tests account for that.

Patch functions take the full hidden tensor [B,T,H] and return a new tensor, so interchange,
mean-ablation, interpolation and random patches are all the same mechanism.
Hooks are always removed in ``finally``; ``assert_no_hooks`` is used by tests and the runners.

GPU notes: pass bf16 hidden states through the same code path; identity-patch tolerance must be
declared per dtype. Must never import rc.grading.
"""
from __future__ import annotations

from contextlib import contextmanager


def _layers(model, layers_path):
    obj = model
    for part in layers_path.split("."):
        obj = getattr(obj, part)
    return obj


EMBED_PATHS = {"gpt_neox.layers": "gpt_neox.embed_in", "model.layers": "model.embed_tokens"}


def _site_module(model, layers_path, key):
    """key >= 0: decoder layer key; key == -1: the token-embedding output (the residual stream's input)."""
    if key == -1:
        obj = model
        for part in EMBED_PATHS[layers_path].split("."):
            obj = getattr(obj, part)
        return obj
    return _layers(model, layers_path)[key]


def _hidden(out):
    return out[0] if isinstance(out, tuple) else out


def _is_library_hook(hook) -> bool:
    """transformers>=5 attaches persistent output-capturing hooks when output_hidden_states=True."""
    return getattr(hook, "__module__", "").startswith("transformers")


def count_hooks(model) -> int:
    n = 0
    for m in model.modules():
        for hooks in (m._forward_hooks, m._forward_pre_hooks, m._backward_hooks):
            n += sum(not _is_library_hook(h) for h in hooks.values())
    return n


def assert_no_hooks(model):
    assert count_hooks(model) == 0, "hook leak: hooks remain attached"


@contextmanager
def capture_residual(model, layers_path, layers, store, positions=None):
    """Capture layer outputs. store[L] = tensor [B,len(positions) or T,H] (cpu float32 copy)."""
    import torch
    hs = []
    for L in layers:
        def hook(mod, inp, out, L=L):
            h = _hidden(out)
            h = h if positions is None else h[:, positions, :]
            store[L] = h.detach().to("cpu", torch.float32).clone()
        hs.append(_site_module(model, layers_path, L).register_forward_hook(hook))
    try:
        yield store
    finally:
        for h in hs:
            h.remove()


@contextmanager
def patch_residual(model, layers_path, patches):
    """patches: {layer: fn(h)->h'} applied to the layer output. Replaces the output tensor."""
    hs = []
    for L, fn in patches.items():
        def hook(mod, inp, out, fn=fn):
            h = _hidden(out)
            new = fn(h)
            return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
        hs.append(_site_module(model, layers_path, L).register_forward_hook(hook))
    try:
        yield
    finally:
        for h in hs:
            h.remove()


def position_patch(positions, values, scale: float = 1.0):
    """fn(h): h[:, positions] <- (1-scale)*h + scale*values.  values: [len(pos),H] or [B,len(pos),H]."""
    def fn(h):
        if h.shape[1] <= max(positions):   # cached decoding steps (length 1): nothing to patch
            return h
        h = h.clone()
        v = values.to(h.dtype).to(h.device)
        if v.dim() == 2:
            v = v.unsqueeze(0).expand(h.shape[0], -1, -1)
        orig = h[:, positions, :]
        h[:, positions, :] = (1 - scale) * orig + scale * v
        return h
    return fn
