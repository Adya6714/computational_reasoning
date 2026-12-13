"""Dependency-aware Hugging Face snapshot resolution for inference (safetensors + tokenizer).

Partial caches may omit README images and duplicate PyTorch .bin shards; inference only needs
weights index, config, and tokenizer files. Used by W1 weight streaming and model load paths.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

# Files required for Olmo/Qwen-style causal LM inference from cache (no docs/images/.bin).
INFERENCE_ALLOW_PATTERNS: tuple[str, ...] = (
    "*.safetensors",
    "model.safetensors.index.json",
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "chat_template.jinja",
)


class SnapshotResolveError(RuntimeError):
    """Pinned snapshot missing required inference artifacts."""


def ensure_inference_snapshot(
    hf_id: str,
    revision: str | None,
    *,
    allow_download: bool = False,
) -> Path:
    """Resolve HF cache dir with allow_patterns; verify minimal inference artifacts exist."""
    from huggingface_hub import snapshot_download

    kwargs: dict[str, Any] = {
        "repo_id": hf_id,
        "allow_patterns": list(INFERENCE_ALLOW_PATTERNS),
        "local_files_only": not allow_download,
    }
    if revision:
        kwargs["revision"] = revision
    try:
        path = Path(snapshot_download(**kwargs))
    except Exception as exc:
        if allow_download:
            raise SnapshotResolveError(
                f"snapshot download failed for {hf_id}@{revision or 'main'}: {exc}"
            ) from exc
        raise SnapshotResolveError(
            f"incomplete or missing inference snapshot for {hf_id}@{revision or 'main'}: {exc}. "
            f"Run preflight with network or populate cache with safetensors+tokenizer only."
        ) from exc
    verify_inference_root(path)
    return path


def verify_inference_root(path: Path) -> None:
    import json

    path = Path(path)
    if not path.is_dir():
        raise SnapshotResolveError(f"snapshot path not a directory: {path}")
    st = list(path.glob("*.safetensors"))
    idx = path / "model.safetensors.index.json"
    if not st and not idx.is_file():
        raise SnapshotResolveError(f"no safetensors weights in {path}")
    if idx.is_file():
        meta = json.loads(idx.read_text(encoding="utf-8"))
        weight_map = meta.get("weight_map") or {}
        shards = sorted(set(weight_map.values()))
        missing = [s for s in shards if not (path / s).is_file()]
        if missing:
            raise SnapshotResolveError(
                f"safetensors index lists missing shards in {path}: {missing[:5]}"
                f"{'...' if len(missing) > 5 else ''}"
            )
        if not weight_map:
            raise SnapshotResolveError(f"empty weight_map in {idx}")
    if not (path / "config.json").is_file():
        raise SnapshotResolveError(f"missing config.json in {path}")
    tok_ok = (path / "tokenizer.json").is_file() or (path / "tokenizer_config.json").is_file()
    if not tok_ok:
        raise SnapshotResolveError(f"missing tokenizer files in {path}")


def resolve_model_yaml_snapshot(model_name: str, *, allow_download: bool = False) -> Path:
    """Load configs/models/<model_name>.yaml and resolve pinned inference snapshot."""
    import yaml

    root = Path(__file__).resolve().parents[3]
    cfg_path = root / "configs" / "models" / f"{model_name}.yaml"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    hf_id = str(raw["hf_id"])
    revision = str(raw.get("revision") or raw.get("tokenizer_revision") or "")
    return ensure_inference_snapshot(hf_id, revision or None, allow_download=allow_download)