"""Tiny random Qwen3 / Olmo3 models for Phase 1 non-stub CPU tests.

No downloads. Architecture family matches production instruments.
Must not import torch at module top level; must never import rc.grading.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rc.gen.schema import Program
from rc.run.model import Loaded, ModelCfg, wrap


@dataclass
class TinyTok:
    """Minimal tokenizer: whitespace/char ids; integers encode as digit chars.

    ``chat_template`` when set is prepended as a literal marker so SFT vs DPO template
    differences change prompt token ids (architecture-faithful alignment tests).
    """

    vocab_size: int = 256
    pad_token_id: int = 0
    eos_token_id: int = 1
    bos_token_id: int = 2
    chat_template: str | None = None
    name_or_path: str = "tiny-tok"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        ids = [min(ord(ch), self.vocab_size - 1) for ch in text]
        return ids or [self.bos_token_id]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        return "".join(chr(int(i)) for i in ids if 32 <= int(i) < 127)

    def get_vocab(self) -> dict[str, int]:
        return {chr(i): i for i in range(min(128, self.vocab_size))}

    def get_added_vocab(self) -> dict[str, int]:
        return {}

    def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False, **_kw):
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        out: dict[str, Any] = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
            # align to ids length if text empty
            if not out["offset_mapping"]:
                out["offset_mapping"] = [(0, 0)]
        return out

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, chat_template=None, **_kw):
        tmpl = chat_template if chat_template is not None else self.chat_template
        parts: list[str] = []
        if tmpl:
            # Distinct templates must change rendered bytes (production SFT≠DPO chat_template).
            parts.append(f"TMPL[{tmpl}]\n")
        for m in messages:
            parts.append(f"{m.get('role', '')}: {m.get('content', '')}\n")
        if add_generation_prompt:
            parts.append("assistant: ")
        text = "".join(parts)
        return self.encode(text) if tokenize else text


def _mcfg(name: str) -> ModelCfg:
    return ModelCfg(
        name=name, hf_id="tiny", revision="0" * 40, tokenizer_revision="0" * 40, device="cpu", dtype="float32"
    )


def qwen3_tiny(*, n_layers: int = 4, d_model: int = 64, n_heads: int = 4, n_kv: int = 2, seed: int = 0) -> Loaded:
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    head_dim = d_model // n_heads
    qcfg = Qwen3Config(
        vocab_size=256,
        hidden_size=d_model,
        intermediate_size=d_model * 2,
        num_hidden_layers=n_layers,
        num_attention_heads=n_heads,
        num_key_value_heads=n_kv,
        head_dim=head_dim,
        max_position_embeddings=256,
    )
    qcfg._attn_implementation = "eager"
    model = Qwen3ForCausalLM(qcfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return wrap(model, TinyTok(), _mcfg("tiny-qwen3"))


def olmo3_tiny(*, n_layers: int = 4, d_model: int = 64, n_heads: int = 4, seed: int = 0) -> Loaded:
    import torch
    from transformers import Olmo3Config, Olmo3ForCausalLM

    torch.manual_seed(seed)
    ocfg = Olmo3Config(
        vocab_size=256,
        hidden_size=d_model,
        intermediate_size=d_model * 2,
        num_hidden_layers=n_layers,
        num_attention_heads=n_heads,
        num_key_value_heads=n_heads,
        max_position_embeddings=256,
        pad_token_id=0,
        eos_token_id=1,
    )
    ocfg._attn_implementation = "eager"
    model = Olmo3ForCausalLM(ocfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return wrap(model, TinyTok(), _mcfg("tiny-olmo3"))


def olmo3_named_parameter_tensors(loaded) -> dict[str, Any]:
    """Every ``named_parameters`` tensor (no rotary buffers). CPU, detached."""
    return {k: v.detach().contiguous().cpu() for k, v in loaded.model.named_parameters()}


def export_olmo3_tiny_checkpoints(
    root,
    *,
    n_layers: int = 2,
    d_model: int = 32,
    n_heads: int = 4,
    seeds: dict[str, int] | None = None,
):
    """Write four complete tiny Olmo3 safetensors dirs (sft/dpo/rlvr_0825/final). No downloads."""
    from pathlib import Path

    from safetensors.torch import save_file

    seeds = dict(seeds or {"sft": 1, "dpo": 2, "rlvr_0825": 3, "final": 4})
    root = Path(root)
    out: dict[str, Path] = {}
    for stage, seed in seeds.items():
        loaded = olmo3_tiny(n_layers=n_layers, d_model=d_model, n_heads=n_heads, seed=int(seed))
        dest = root / stage
        dest.mkdir(parents=True, exist_ok=True)
        payload = olmo3_named_parameter_tensors(loaded)
        save_file(payload, str(dest / "model.safetensors"))
        out[stage] = dest
    return out


def load_olmo3_tiny_from_checkpoint(
    path,
    *,
    n_layers: int = 2,
    d_model: int = 32,
    n_heads: int = 4,
):
    """Reload a tiny Olmo3 from exported safetensors (architecture-faithful, no HF download)."""
    from pathlib import Path

    import torch
    from safetensors.torch import load_file
    from transformers import Olmo3Config, Olmo3ForCausalLM

    path = Path(path)
    blob = path / "model.safetensors" if path.is_dir() else path
    ocfg = Olmo3Config(
        vocab_size=256,
        hidden_size=d_model,
        intermediate_size=d_model * 2,
        num_hidden_layers=n_layers,
        num_attention_heads=n_heads,
        num_key_value_heads=n_heads,
        max_position_embeddings=256,
        pad_token_id=0,
        eos_token_id=1,
    )
    ocfg._attn_implementation = "eager"
    model = Olmo3ForCausalLM(ocfg).eval()
    sd = load_file(str(blob))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing_params = [k for k in missing if k in dict(model.named_parameters())]
    if missing_params or unexpected:
        raise RuntimeError(f"tiny Olmo3 load mismatch missing={missing_params[:8]} unexpected={list(unexpected)[:8]}")
    for p in model.parameters():
        p.requires_grad_(False)
    model.to(dtype=torch.float32)
    return wrap(model, TinyTok(), _mcfg("tiny-olmo3"))


def make_live_dead_pair(
    *,
    pair_id: str = "p0",
    tier: str = "T0",
    v: int = 7,
    baseline: int = 1,
    family_id: str = "fam0",
) -> dict[str, Any]:
    """Minimal LIVE/DEAD exec_status-shaped records for tiny-model tests."""
    live_text = f"x = {baseline}\nif True:\n    x = {v}\nprint(x)\n"
    dead_text = f"x = {baseline}\nif False:\n    x = {v}\nprint(x)\n"
    live_lines = {"init": 1, "condition": 2, "assign": 3, "update": 3, "read": 4}
    dead_lines = {"init": 1, "condition": 2, "assign": 3, "update": 3, "read": 4}

    def row(role: str, text: str, answer: int, executed: bool) -> dict[str, Any]:
        prog = Program(
            text=text, lines=dict(live_lines if role == "live" else dead_lines), query_expr="x", answer=answer
        )
        return {
            "item": {
                "item_id": f"{pair_id}-{role}",
                "family_id": family_id,
                "split": "dev",
                "generator_commit": "0" * 40,
                "cell": {
                    "family": "E0",
                    "template_id": "E0.exec_true_false",
                    "start": baseline or 1,
                    "target": "aaa",
                    "inc": 1,
                    "alias": "copy",
                    "consumer": "FRESH",
                    "note": "none",
                    "note_value": None,
                    "dose": 0,
                    "value_form": "written",
                    "distractors": 0,
                    "alias_hops": 1,
                    "via_call": False,
                    "operator": "v+c",
                    "names_pool": "dev",
                    "keys": ["aaa", "bbb", "ccc"],
                    "params": {"single_digit": 1, "v": v, "baseline": baseline},
                },
                "program": prog.model_dump(mode="json"),
            },
            "pair_id": pair_id,
            "pair_role": role,
            "rivals": {"none": answer, "assigned": v, "baseline": baseline},
            "v3": {
                "tier": tier,
                "v": v,
                "baseline": baseline,
                "query_expr": "x",
                "executed": executed,
                "printed": answer,
            },
        }

    return {
        "live": row("live", live_text, v, True),
        "dead": row("dead", dead_text, baseline, False),
        "pair_id": pair_id,
    }


def write_pair_store(path, n_pairs: int = 4, tiers: tuple[str, ...] = ("T0", "T2", "T3")) -> None:
    """Write a tiny exec_status-like JSONL store (uncompressed) for tests."""
    import json
    from pathlib import Path

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n_pairs):
        tier = tiers[i % len(tiers)]
        pair = make_live_dead_pair(
            pair_id=f"t{i}", tier=tier, v=5 + (i % 4), baseline=1 + (i % 3), family_id=f"f{i // 2}"
        )
        rows.append(pair["live"])
        rows.append(pair["dead"])
    (path / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


class TinyAgModel:
    """Test double: tiny Qwen3 Loaded + attribute/feature_intervention surface for AG e2e.

    ``attribute`` returns a synthetic graph keyed off residual magnitudes.
    ``feature_intervention`` ablates/clamps by adding a scaled residual at (layer, pos).
    """

    def __init__(self, loaded):
        self.loaded = loaded
        self.tok = loaded.tok
        self.tokenizer = loaded.tok
        self.model = loaded.model
        self.n_layers = loaded.n_layers
        self.d_model = loaded.d_model

    def parameters(self):
        return self.model.parameters()

    def attribute(self, prompt: str, **_kw):
        """Synthetic graph with a stable overlapping feature catalog for contrast tests.

        Feature ids are fixed (L{{layer}}F0..F3) so ignored/followed prompts share candidates.
        Activations combine residual magnitude with a stable prompt salt (not PYTHONHASHSEED).
        """
        import hashlib

        import torch

        from rc.run.prompts import encode

        ids = list(encode(self.tok, prompt))
        device = next(self.model.parameters()).device
        with torch.no_grad():
            out = self.model(
                input_ids=torch.tensor([ids], device=device),
                use_cache=False,
                output_hidden_states=True,
            )
        hidden = out.hidden_states
        nodes = []
        for layer_i, h in enumerate(hidden[1:]):  # skip embed
            if layer_i >= self.n_layers:
                break
            mag = h[0].float().abs().mean(dim=-1)  # [T]
            for pos in range(min(len(mag), len(ids))):
                base = float(mag[pos].item())
                for feat_idx in range(4):
                    digest = hashlib.md5(f"{prompt}|{layer_i}|{feat_idx}|{pos}".encode()).hexdigest()
                    salt = int(digest[:8], 16) / 0xFFFFFFFF
                    act = base * (1.0 + 0.05 * feat_idx) + salt
                    nodes.append(
                        {
                            "feature_id": f"L{layer_i}F{feat_idx}",
                            "layer": layer_i,
                            "feature_idx": feat_idx,
                            "position": pos,
                            "activation": act,
                        }
                    )
        return {"nodes": nodes, "prompt": prompt, "n_nodes": len(nodes)}

    def feature_intervention(self, prompt: str, interventions, **_kw):
        """Residual add at (layer, pos) scaled by value; returns (logits, None)."""
        import torch

        from rc.run.prompts import encode

        ids = list(encode(self.tok, prompt))
        device = next(self.model.parameters()).device
        handles = []
        try:
            for layer, pos, _feat, value in interventions:
                layer = int(layer) % self.n_layers
                pos = int(pos)
                if not (0 <= pos < len(ids)):
                    raise RuntimeError(f"TinyAgModel: intervention position {pos} outside input length {len(ids)}")
                scale = float(value)

                def make_hook(p, s):
                    def hook(mod, args, output):  # noqa: ANN001
                        h = output[0] if isinstance(output, tuple) else output
                        new = h.clone()
                        if 0 <= p < new.shape[1]:
                            if s == 0.0:
                                # Ablate: zero residual at position (architecture-faithful test double).
                                new[:, p] = 0
                            else:
                                new[:, p] = new[:, p] + s * 0.01
                        return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new

                    return hook

                block = self.loaded.layers[layer]
                handles.append(block.register_forward_hook(make_hook(pos, scale)))
            with torch.no_grad():
                out = self.model(input_ids=torch.tensor([ids], device=device), use_cache=False)
            return out.logits, None
        finally:
            for h in handles:
                h.remove()

    def get_activations(self, prompt: str, **_kw):
        return self.feature_intervention(prompt, [])
