"""Donor-cache tokenizer content fingerprints and per-item alignment (CPU)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from rc.exp.phase1 import l1
from rc.exp.phase1 import l1_pipeline as pipe
from rc.exp.phase1 import tokenizer_align as talign
from rc.exp.phase1.tiny import olmo3_tiny, write_pair_store


def _units(tmp_path: Path, n_pairs: int = 1):
    from rc.exp import exec_status as mech
    from rc.exp import exec_status_repr as repr_mod

    store = tmp_path / "pairs"
    write_pair_store(store, n_pairs=n_pairs, tiers=("T2",))
    return repr_mod.units_from_records(mech.load_exec_records(store), set_name="v3")


class _VocabTok:
    """Minimal HF-like tokenizer for fingerprint tests."""

    def __init__(self, name: str, *, vocab: dict[str, int] | None = None, eos_token_id: int = 1):
        self.name_or_path = name
        self.vocab = dict(vocab or {"a": 10, "b": 11, " ": 12})
        self.pad_token_id = 0
        self.bos_token_id = 2
        self.eos_token_id = eos_token_id
        self.chat_template = None

    def get_vocab(self) -> dict[str, int]:
        return dict(self.vocab)

    def get_added_vocab(self) -> dict[str, int]:
        return {}

    def __call__(self, text: str, add_special_tokens: bool = False, **_kw):
        del add_special_tokens
        ids = [self.vocab.get(ch, 99) for ch in text if ch in self.vocab]
        return {"input_ids": ids or [self.bos_token_id]}


def test_load_tokenizer_only_does_not_load_weights(monkeypatch):
    calls: list[tuple] = []

    class _Tok:
        name_or_path = "tok-only"

    def fake_from_pretrained(hf_id, revision=None, local_files_only=True, **_kw):
        calls.append((hf_id, revision, local_files_only))
        return _Tok()

    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", fake_from_pretrained)
    tok = talign.load_tokenizer_only("olmo3-7b-think", allow_download=False)
    assert tok is not None
    assert calls and calls[0][2] is True


def test_content_fingerprint_ignores_repository_name():
    a = talign.tokenizer_content_fingerprint(_VocabTok("org/checkpoint-dpo"))
    b = talign.tokenizer_content_fingerprint(_VocabTok("org/checkpoint-final"))
    assert a["content_fingerprint"] == b["content_fingerprint"]
    assert a["provenance"]["name_or_path"] != b["provenance"]["name_or_path"]


def test_content_fingerprint_detects_vocab_change():
    t1 = talign.tokenizer_content_fingerprint(_VocabTok("same", vocab={"x": 1}))
    t2 = talign.tokenizer_content_fingerprint(_VocabTok("same", vocab={"x": 2}))
    assert t1["content_fingerprint"] != t2["content_fingerprint"]


def test_content_fingerprint_detects_special_token_change():
    t1 = talign.tokenizer_content_fingerprint(_VocabTok("x", eos_token_id=1))
    t2 = talign.tokenizer_content_fingerprint(_VocabTok("x", eos_token_id=9))
    assert t1["content_fingerprint"] != t2["content_fingerprint"]


def test_legacy_manifest_rejected(tmp_path: Path):
    units = _units(tmp_path)
    recip = olmo3_tiny(n_layers=3, d_model=32, n_heads=4, seed=0)
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "donor_cache_manifest.json").write_text(
        json.dumps(
            {
                "d_model": 32,
                "tokenizer_fingerprint": "deadbeef",
                "item_ids": [units[0].item_id],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(pipe.L1PipelineError, match="per-item alignment"):
        pipe.assert_donor_cache_complete(
            cache, units[:1], layers=[0], head_layers=[], heads=[], d_model=32, tok=recip.tok
        )


def test_mismatched_alignment_fingerprint_fails(tmp_path: Path):
    units = _units(tmp_path)
    donor = olmo3_tiny(n_layers=3, d_model=32, n_heads=4, seed=0)
    cache = tmp_path / "cache"
    l1.cache_donor_activations(donor, units[:1], cache, layers=[0], heads=[], stage="donor")
    man = json.loads((cache / "donor_cache_manifest.json").read_text(encoding="utf-8"))
    man["item_alignments"][str(units[0].item_id)] = "0" * 64
    (cache / "donor_cache_manifest.json").write_text(json.dumps(man), encoding="utf-8")
    recip = olmo3_tiny(n_layers=3, d_model=32, n_heads=4, seed=1)
    with pytest.raises(pipe.L1PipelineError, match="alignment mismatch"):
        pipe.assert_donor_cache_complete(
            cache, units[:1], layers=[0], head_layers=[], heads=[], d_model=32, tok=recip.tok
        )


def test_cross_checkpoint_tiny_donor_recipient_e2e(tmp_path: Path):
    units = _units(tmp_path, n_pairs=2)
    dpo = olmo3_tiny(n_layers=4, d_model=32, n_heads=4, seed=1)
    final = olmo3_tiny(n_layers=4, d_model=32, n_heads=4, seed=2)
    dpo.tok.name_or_path = "allenai/Olmo-3-7B-Think-DPO-0326"
    final.tok.name_or_path = "allenai/Olmo-3-7B-Think-0326"
    cache = tmp_path / "donor_cache"
    l1.cache_donor_activations(
        dpo, units[:2], cache, layers=[0, 2], heads=[(0, 0)], stage="olmo3-7b-think-dpo"
    )
    man = json.loads((cache / "donor_cache_manifest.json").read_text(encoding="utf-8"))
    assert man["tokenizer"]["provenance"]["name_or_path"] != final.tok.name_or_path
    assert man["tokenizer"]["content_fingerprint"] == talign.tokenizer_content_fingerprint(final.tok)[
        "content_fingerprint"
    ]
    donor_clean = {u.item_id: 0.1 for u in units[:2]}
    rows = l1.patch_from_cache(
        final,
        units[:2],
        cache,
        layers=[0, 2],
        heads=[(0, 0)],
        donor_clean=donor_clean,
        arm="assign_resid",
    )
    assert len(rows) == 4
    head_rows = l1.patch_from_cache(
        final,
        units[:2],
        cache,
        layers=[],
        heads=[(0, 0)],
        donor_clean=donor_clean,
        arm="fetch_heads_z",
    )
    assert len(head_rows) == 2


def test_supplement_legacy_cache_with_donor_tokenizer(tmp_path: Path):
    units = _units(tmp_path)
    donor = olmo3_tiny(n_layers=3, d_model=32, n_heads=4, seed=0)
    cache = tmp_path / "cache"
    l1.cache_donor_activations(donor, units[:1], cache, layers=[0], heads=[], stage="donor")
    man = json.loads((cache / "donor_cache_manifest.json").read_text(encoding="utf-8"))
    legacy = {
        "d_model": man["d_model"],
        "tokenizer_fingerprint": "legacy16chars000",
        "item_ids": man["item_ids"],
    }
    (cache / "donor_cache_manifest.json").write_text(json.dumps(legacy), encoding="utf-8")
    assert pipe.supplement_donor_cache_manifest_if_absent(
        cache,
        units=units[:1],
        layers=[0],
        head_layers=[],
        heads=[],
        d_model=32,
        tok=donor.tok,
        stage="donor",
    )
    recip = olmo3_tiny(n_layers=3, d_model=32, n_heads=4, seed=1)
    pipe.assert_donor_cache_complete(
        cache, units[:1], layers=[0], head_layers=[], heads=[], d_model=32, tok=recip.tok
    )


def test_npz_position_mismatch_fails(tmp_path: Path):
    units = _units(tmp_path)
    donor = olmo3_tiny(n_layers=3, d_model=32, n_heads=4, seed=0)
    cache = tmp_path / "cache"
    l1.cache_donor_activations(donor, units[:1], cache, layers=[0], heads=[], stage="donor")
    path = cache / f"{units[0].item_id}.npz"
    blob = dict(np.load(path))
    blob["assign"] = np.asarray([0, 1, 2])
    np.savez_compressed(path, **blob)
    recip = olmo3_tiny(n_layers=3, d_model=32, n_heads=4, seed=1)
    with pytest.raises(pipe.L1PipelineError, match="assign positions"):
        pipe.assert_donor_cache_complete(
            cache, units[:1], layers=[0], head_layers=[], heads=[], d_model=32, tok=recip.tok
        )