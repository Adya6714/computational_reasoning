"""Run manifest: required fields, hashes, no overwrite, dirty-tree guard for GPU runs, cost stamping."""
from __future__ import annotations

import json

import pytest

from rc.common import manifest as mf
from rc.common.config import config_hash
from rc.common.hashing import sha256_file

REQUIRED = {
    "git_commit", "git_dirty", "config_sha256", "prereg_ledger_sha256", "uv_lock_sha256", "python",
    "libraries", "hostname", "device", "seeds", "start_utc", "end_utc", "gpu_seconds", "rupees_estimate",
}


def test_required_fields_and_hashes(tmp_path):
    cfg = {"seeds": [1, 2], "device": "cpu"}
    path = mf.write_manifest(tmp_path / "out", cfg)
    m = json.loads(path.read_text())
    assert REQUIRED <= m.keys()
    assert m["config_sha256"] == config_hash(cfg)
    assert m["uv_lock_sha256"] == sha256_file(mf.ROOT / "uv.lock")
    assert m["prereg_ledger_sha256"] == sha256_file(mf.ROOT / "prereg" / "ledger.jsonl")
    assert len(m["git_commit"]) == 40
    assert m["device"] == "cpu" and m["seeds"] == [1, 2]
    assert m["end_utc"] is None and m["gpu_seconds"] == 0.0 and m["rupees_estimate"] is None
    assert "torch" in m["libraries"] and "pydantic" in m["libraries"]


def test_missing_prereg_files_hash_to_null(tmp_path):
    m = json.loads(mf.write_manifest(tmp_path / "out", {}, root=tmp_path).read_text())
    assert m["prereg_ledger_sha256"] is None and m["uv_lock_sha256"] is None


def test_ledger_hash_tracks_content(tmp_path):
    (tmp_path / "prereg").mkdir()
    ledger = tmp_path / "prereg" / "ledger.jsonl"
    ledger.write_text('{"event": "freeze"}\n')
    m = json.loads(mf.write_manifest(tmp_path / "out", {}, root=tmp_path).read_text())
    assert m["prereg_ledger_sha256"] == sha256_file(ledger)


def test_never_overwrites(tmp_path):
    mf.write_manifest(tmp_path, {})
    with pytest.raises(FileExistsError):
        mf.write_manifest(tmp_path, {})


@pytest.mark.parametrize("device", ["gpu", "cuda", "GPU"])
def test_dirty_tree_refused_for_gpu(tmp_path, monkeypatch, device):
    monkeypatch.setattr(mf, "git_dirty", lambda root=mf.ROOT: True)
    with pytest.raises(mf.DirtyTreeError):
        mf.write_manifest(tmp_path, {"device": device})
    assert not (tmp_path / "manifest.json").exists()


def test_dirty_tree_recorded_for_cpu(tmp_path, monkeypatch):
    monkeypatch.setattr(mf, "git_dirty", lambda root=mf.ROOT: True)
    m = json.loads(mf.write_manifest(tmp_path, {"device": "cpu"}).read_text())
    assert m["git_dirty"] is True


def test_model_revisions_flat_and_nested(tmp_path):
    flat = {"hf_id": "org/m", "revision": "abc", "tokenizer_revision": "def"}
    m = json.loads(mf.write_manifest(tmp_path / "a", flat).read_text())
    assert (m["hf_id"], m["revision"], m["tokenizer_revision"]) == ("org/m", "abc", "def")
    m = json.loads(mf.write_manifest(tmp_path / "b", {"model": flat, "seed": 9}).read_text())
    assert m["revision"] == "abc" and m["seeds"] == [9]
    m = json.loads(mf.write_manifest(tmp_path / "c", {}).read_text())
    assert "revision" not in m


def test_finish_cpu_keeps_rupees_null(tmp_path):
    path = mf.write_manifest(tmp_path, {})
    m = mf.finish_manifest(path, gpu_seconds=0.0, rupees_per_gpu_hour=100.0)
    assert m["end_utc"] is not None and m["rupees_estimate"] is None
    assert json.loads(path.read_text()) == m


def test_finish_gpu_estimates_rupees(tmp_path):
    path = mf.write_manifest(tmp_path, {})
    m = json.loads(path.read_text())
    m["device"] = "NVIDIA A100"
    path.write_text(json.dumps(m))
    m = mf.finish_manifest(path, gpu_seconds=1800, rupees_per_gpu_hour=100.0)
    assert m["rupees_estimate"] == 50.0 and m["gpu_seconds"] == 1800.0
