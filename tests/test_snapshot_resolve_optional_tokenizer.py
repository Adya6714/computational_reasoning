"""Offline snapshot readiness: tokenizer.json sufficient; optional vocab/merges.

Reproduces the A100 SFT preflight IncompleteSnapshotError mode where hub tree
lists merges.txt/vocab.json but the local cache only has tokenizer.json + shards.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from rc.exp.phase1 import snapshot_resolve


SFT_HF_ID = "allenai/Olmo-3-7B-Think-SFT"
SFT_REV = "6ff857587e040d6d523a3d5f3a56e918f5401d66"


def _write_minimal_tokenizer_json(dest: Path) -> None:
    """Tiny BPE tokenizer.json that AutoTokenizer can load (fast path; no vocab/merges)."""
    from tokenizers import Tokenizer
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel

    tok = Tokenizer(
        BPE(
            unk_token=None,
            vocab={"<|endoftext|>": 0, "a": 1, "b": 2, "ab": 3},
            merges=[("a", "b")],
        )
    )
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()
    tok.save(str(dest))


def _write_partial_sft_cache(root: Path, *, with_optional: bool = False) -> Path:
    """Realistic partial HF snapshot: shards + tokenizer.json, optional sidecars absent."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(
        json.dumps({"model_type": "olmo2", "architectures": ["Olmo2ForCausalLM"]}),
        encoding="utf-8",
    )
    (root / "generation_config.json").write_text("{}", encoding="utf-8")
    (root / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "model_max_length": 65536,
                "bos_token": None,
                "eos_token": "<|endoftext|>",
                "unk_token": None,
                "pad_token": "<|endoftext|>",
            }
        ),
        encoding="utf-8",
    )
    (root / "special_tokens_map.json").write_text(
        json.dumps({"eos_token": "<|endoftext|>", "pad_token": "<|endoftext|>"}),
        encoding="utf-8",
    )
    _write_minimal_tokenizer_json(root / "tokenizer.json")
    # Sharded layout matching production Olmo caches
    weight_map = {
        "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
        "model.norm.weight": "model-00002-of-00002.safetensors",
    }
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 2}, "weight_map": weight_map}),
        encoding="utf-8",
    )
    (root / "model-00001-of-00002.safetensors").write_bytes(b"shard1")
    (root / "model-00002-of-00002.safetensors").write_bytes(b"shard2")
    if with_optional:
        (root / "vocab.json").write_text('{"a":1}', encoding="utf-8")
        (root / "merges.txt").write_text("a b\n", encoding="utf-8")
    else:
        assert not (root / "vocab.json").exists()
        assert not (root / "merges.txt").exists()
    return root


def test_required_patterns_exclude_optional_sidecars():
    assert "vocab.json" not in snapshot_resolve.INFERENCE_ALLOW_PATTERNS
    assert "merges.txt" not in snapshot_resolve.INFERENCE_ALLOW_PATTERNS
    assert "vocab.json" not in snapshot_resolve.INFERENCE_REQUIRED_ALLOW_PATTERNS
    assert "merges.txt" not in snapshot_resolve.INFERENCE_REQUIRED_ALLOW_PATTERNS
    assert snapshot_resolve.INFERENCE_OPTIONAL_TOKENIZER_FILES == ("vocab.json", "merges.txt")
    assert "tokenizer.json" in snapshot_resolve.INFERENCE_REQUIRED_ALLOW_PATTERNS


def test_verify_root_accepts_tokenizer_json_without_vocab_merges(tmp_path: Path):
    cache = _write_partial_sft_cache(tmp_path / "sft")
    snapshot_resolve.verify_inference_root(cache)
    assert snapshot_resolve.missing_optional_tokenizer_files(cache) == [
        "vocab.json",
        "merges.txt",
    ]


def test_verify_root_rejects_missing_shard(tmp_path: Path):
    cache = _write_partial_sft_cache(tmp_path / "sft")
    (cache / "model-00002-of-00002.safetensors").unlink()
    with pytest.raises(snapshot_resolve.SnapshotResolveError, match="missing shards"):
        snapshot_resolve.verify_inference_root(cache)


def test_tokenizer_ready_with_tokenizer_json_only(tmp_path: Path):
    cache = _write_partial_sft_cache(tmp_path / "sft")
    snapshot_resolve.verify_tokenizer_ready(cache, allow_download=False)


def test_ensure_snapshot_offline_partial_cache_no_incomplete_error(tmp_path: Path):
    """Hub-style IncompleteSnapshotError must not fire for missing optional sidecars."""
    cache = _write_partial_sft_cache(tmp_path / "sft")

    def fake_snapshot_download(**kwargs):
        patterns = kwargs.get("allow_patterns") or []
        # Simulate hub completeness check: if patterns include optional files, fail.
        if any(p in ("vocab.json", "merges.txt") for p in patterns):
            raise RuntimeError(
                f"The cached snapshot for '{SFT_HF_ID}' (revision '{SFT_REV}', "
                f"commit {SFT_REV}) is incomplete: 2 file(s) are missing "
                f"(merges.txt, vocab.json). Outgoing traffic is disabled "
                f"('local_files_only=True')."
            )
        assert kwargs.get("local_files_only") is True
        assert kwargs.get("repo_id") == SFT_HF_ID
        assert kwargs.get("revision") == SFT_REV
        return str(cache)

    with patch("huggingface_hub.snapshot_download", side_effect=fake_snapshot_download):
        path = snapshot_resolve.ensure_inference_snapshot(
            SFT_HF_ID, SFT_REV, allow_download=False
        )
    assert path == cache


def test_ensure_snapshot_still_fails_when_required_weight_missing(tmp_path: Path):
    cache = _write_partial_sft_cache(tmp_path / "sft")
    (cache / "model-00001-of-00002.safetensors").unlink()

    with patch("huggingface_hub.snapshot_download", return_value=str(cache)):
        with pytest.raises(snapshot_resolve.SnapshotResolveError, match="missing shards"):
            snapshot_resolve.ensure_inference_snapshot(
                SFT_HF_ID, SFT_REV, allow_download=False
            )


def test_fetch_optional_refuses_weights():
    with pytest.raises(snapshot_resolve.SnapshotResolveError, match="non-optional"):
        snapshot_resolve.fetch_optional_tokenizer_files(
            SFT_HF_ID, SFT_REV, ["model-00001-of-00002.safetensors"]
        )


def test_targeted_optional_download_only_when_tokenizer_json_absent(tmp_path: Path):
    """If only slow sidecars can fix load, download vocab+merges only — never weights."""
    cache = tmp_path / "slow_only"
    cache.mkdir()
    (cache / "config.json").write_text("{}", encoding="utf-8")
    (cache / "model.safetensors").write_bytes(b"x")
    # No tokenizer.json — slow path would need vocab+merges.

    downloaded: list[str] = []

    def fake_hub_download(*, repo_id, filename, revision=None, **_k):
        downloaded.append(filename)
        assert repo_id == SFT_HF_ID
        assert revision == SFT_REV
        assert filename in ("vocab.json", "merges.txt")
        dest = cache / filename
        if filename == "vocab.json":
            dest.write_text(json.dumps({"a": 0, "b": 1, "<|endoftext|>": 2}), encoding="utf-8")
        else:
            dest.write_text("a b\n", encoding="utf-8")
        return str(dest)

    mock_tok = MagicMock()
    call_count = {"n": 0}

    def fake_from_pretrained(*_a, **_k):
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise OSError("Can't load tokenizer without vocab.json / merges.txt")
        return mock_tok

    with (
        patch("huggingface_hub.hf_hub_download", side_effect=fake_hub_download),
        patch("transformers.AutoTokenizer.from_pretrained", side_effect=fake_from_pretrained),
    ):
        snapshot_resolve.verify_tokenizer_ready(
            cache,
            hf_id=SFT_HF_ID,
            revision=SFT_REV,
            allow_download=True,
        )
    assert downloaded == ["vocab.json", "merges.txt"]
    assert call_count["n"] == 2


def test_tokenizer_json_present_does_not_redownload_sidecars_on_other_failure(tmp_path: Path):
    cache = _write_partial_sft_cache(tmp_path / "sft")
    downloaded: list[str] = []

    def boom(*_a, **_k):
        raise RuntimeError("corrupt tokenizer.json")

    def fake_hub_download(**kwargs):
        downloaded.append(kwargs["filename"])
        return str(cache / kwargs["filename"])

    with (
        patch("transformers.AutoTokenizer.from_pretrained", side_effect=boom),
        patch("huggingface_hub.hf_hub_download", side_effect=fake_hub_download),
    ):
        with pytest.raises(snapshot_resolve.SnapshotResolveError, match="despite tokenizer.json"):
            snapshot_resolve.verify_tokenizer_ready(
                cache,
                hf_id=SFT_HF_ID,
                revision=SFT_REV,
                allow_download=True,
            )
    assert downloaded == []
