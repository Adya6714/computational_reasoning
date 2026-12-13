"""Phase 1 snapshot preflight unit tests (no network download)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from rc.exp.phase1 import preflight


def test_batch_specs_qwen_and_olmo():
    q = preflight.batch_specs("qwen")
    names = {s["name"] for s in q}
    assert "qwen3-4b" in names
    assert "qwen3-0.6b" in names
    assert "qwen3-4b-transcoders" in names
    o = preflight.batch_specs("olmo")
    onames = {s["name"] for s in o}
    assert "olmo3-7b-think-sft" in onames
    assert "olmo3-7b-think-rlvr-step_0825" in onames
    assert "olmo3-7b-think" in onames


def test_preflight_fails_loud_when_incomplete(tmp_path: Path):
    def boom(*_a, **_k):
        raise RuntimeError("IncompleteSnapshotError: missing shards")

    with patch.object(preflight, "verify_or_download", side_effect=boom):
        with pytest.raises(RuntimeError, match="preflight failed"):
            preflight.run_preflight("olmo", allow_download=False, out=tmp_path / "pf.json")


def test_preflight_ok_logs_sizes(tmp_path: Path):
    def ok(hf_id, revision=None, allow_download=True):
        return {
            "hf_id": hf_id,
            "revision": revision,
            "path": "/tmp/fake",
            "bytes": 1024**3,
            "gb": 1.0,
            "status": "ok_cached",
        }

    with patch.object(preflight, "verify_or_download", side_effect=ok):
        payload = preflight.run_preflight("olmo", allow_download=False, out=tmp_path / "pf.json")
    assert payload["n_fail"] == 0
    assert payload["n_ok"] == 4
    assert (tmp_path / "pf.json").is_file()
