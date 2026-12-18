"""Dependency-aware Hugging Face snapshot resolution for inference (safetensors + tokenizer).

Partial caches may omit README images and duplicate PyTorch .bin shards; inference only needs
weights index, config, and tokenizer files. Used by W1 weight streaming and model load paths.

``vocab.json`` / ``merges.txt`` exist on Olmo hub trees (GPT-2 slow-tokenizer sidecars) but are
*not* required when ``tokenizer.json`` is present: historical L1 / ``AutoTokenizer`` loads the
fast tokenizer from ``tokenizer.json`` alone. Including those files in ``allow_patterns`` makes
``snapshot_download(..., local_files_only=True)`` raise IncompleteSnapshotError on otherwise
usable caches — the exact A100 SFT preflight failure mode.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

# Required for Olmo/Qwen-style causal LM inference from cache (no docs/images/.bin).
# Intentionally omits vocab.json / merges.txt — see INFERENCE_OPTIONAL_TOKENIZER_FILES.
INFERENCE_REQUIRED_ALLOW_PATTERNS: tuple[str, ...] = (
    "*.safetensors",
    "model.safetensors.index.json",
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
)

# GPT-2 slow-tokenizer sidecars. Optional when tokenizer.json is present.
INFERENCE_OPTIONAL_TOKENIZER_FILES: tuple[str, ...] = (
    "vocab.json",
    "merges.txt",
)

# Back-compat alias: required patterns only (must not include optional sidecars).
INFERENCE_ALLOW_PATTERNS: tuple[str, ...] = INFERENCE_REQUIRED_ALLOW_PATTERNS


class SnapshotResolveError(RuntimeError):
    """Pinned snapshot missing required inference artifacts."""


def ensure_inference_snapshot(
    hf_id: str,
    revision: str | None,
    *,
    allow_download: bool = False,
) -> Path:
    """Resolve HF cache dir with required allow_patterns; verify shards + tokenizer readiness."""
    from huggingface_hub import snapshot_download

    kwargs: dict[str, Any] = {
        "repo_id": hf_id,
        "allow_patterns": list(INFERENCE_REQUIRED_ALLOW_PATTERNS),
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
    verify_tokenizer_ready(
        path,
        hf_id=hf_id,
        revision=revision,
        allow_download=allow_download,
    )
    return path


def verify_inference_root(path: Path) -> None:
    """Offline file-level checks: shards, config, and a usable tokenizer artifact set."""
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
    has_fast = (path / "tokenizer.json").is_file()
    has_slow = (path / "vocab.json").is_file() and (path / "merges.txt").is_file()
    # tokenizer_config alone is insufficient for AutoTokenizer historical load path.
    if not has_fast and not has_slow:
        raise SnapshotResolveError(
            f"missing tokenizer.json (or vocab.json+merges.txt) in {path}; "
            f"optional sidecars {list(INFERENCE_OPTIONAL_TOKENIZER_FILES)} are not required "
            f"when tokenizer.json is present"
        )


def missing_optional_tokenizer_files(path: Path) -> list[str]:
    path = Path(path)
    return [name for name in INFERENCE_OPTIONAL_TOKENIZER_FILES if not (path / name).is_file()]


def fetch_optional_tokenizer_files(
    hf_id: str,
    revision: str | None,
    filenames: Sequence[str],
) -> list[Path]:
    """Download ONLY the named optional tokenizer sidecars from the pinned revision.

    Refuses any filename outside INFERENCE_OPTIONAL_TOKENIZER_FILES (never weights).
    """
    from huggingface_hub import hf_hub_download

    allowed = set(INFERENCE_OPTIONAL_TOKENIZER_FILES)
    out: list[Path] = []
    for name in filenames:
        if name not in allowed:
            raise SnapshotResolveError(
                f"refusing non-optional tokenizer download: {name!r} "
                f"(allowed={sorted(allowed)})"
            )
        kwargs: dict[str, Any] = {"repo_id": hf_id, "filename": name}
        if revision:
            kwargs["revision"] = revision
        out.append(Path(hf_hub_download(**kwargs)))
    return out


def verify_tokenizer_ready(
    path: Path,
    *,
    hf_id: str | None = None,
    revision: str | None = None,
    allow_download: bool = False,
) -> None:
    """Confirm AutoTokenizer can initialize from the snapshot (historical load path).

    When ``tokenizer.json`` is present it is treated as sufficient; missing
    ``vocab.json`` / ``merges.txt`` alone must not fail. If initialization fails and
    those optional sidecars are absent, download *only* those two files when
    ``allow_download`` is set — never model weights.
    """
    path = Path(path)
    has_fast = (path / "tokenizer.json").is_file()
    missing_opt = missing_optional_tokenizer_files(path)

    def _load() -> None:
        from transformers import AutoTokenizer

        AutoTokenizer.from_pretrained(str(path), local_files_only=True)

    try:
        _load()
        return
    except Exception as first_exc:
        if has_fast:
            # Fast tokenizer artifact present — optional sidecars are not the fix path.
            raise SnapshotResolveError(
                f"tokenizer init failed for {path} despite tokenizer.json "
                f"(optional files missing={missing_opt}): {first_exc}"
            ) from first_exc
        if not missing_opt:
            raise SnapshotResolveError(
                f"tokenizer init failed for {path}: {first_exc}"
            ) from first_exc
        if not allow_download or not hf_id:
            raise SnapshotResolveError(
                f"tokenizer init failed for {path}; optional sidecars missing "
                f"{missing_opt} and download not permitted: {first_exc}"
            ) from first_exc
        fetch_optional_tokenizer_files(hf_id, revision, missing_opt)
        try:
            _load()
        except Exception as retry_exc:
            raise SnapshotResolveError(
                f"tokenizer init still failed after fetching {missing_opt} "
                f"for {hf_id}@{revision or 'main'}: {retry_exc}"
            ) from retry_exc


def resolve_model_yaml_snapshot(model_name: str, *, allow_download: bool = False) -> Path:
    """Load configs/models/<model_name>.yaml and resolve pinned inference snapshot."""
    import yaml

    root = Path(__file__).resolve().parents[3]
    cfg_path = root / "configs" / "models" / f"{model_name}.yaml"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    hf_id = str(raw["hf_id"])
    revision = str(raw.get("revision") or raw.get("tokenizer_revision") or "")
    return ensure_inference_snapshot(hf_id, revision or None, allow_download=allow_download)
