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


def test_selective_preflight_skips_ag_transcoders_when_not_needed():
    names = set(preflight.models_for_steps("qwen", ["g2", "g2n1"]))
    assert names == {"qwen3-4b"}
    assert "qwen3-4b-transcoders" not in names
    r1 = set(preflight.models_for_steps("qwen", ["r1_qwen"]))
    assert r1 == set(preflight.QWEN_MODELS)
    ag = set(preflight.models_for_steps("qwen", ["ag"]))
    assert "qwen3-4b-transcoders" in ag
    assert "qwen3-4b" in ag


def test_selective_preflight_olmo_w1b_only():
    names = set(preflight.models_for_steps("olmo", ["w1b"]))
    assert names == {"olmo3-7b-think", "olmo3-7b-think-dpo"}
    assert "olmo3-7b-think-sft" not in names


def test_l1n3_deps_historical_vs_fresh():
    hist = set(preflight.models_for_steps("olmo", ["l1n3"]))
    assert hist == {"olmo3-7b-think-dpo", "olmo3-7b-think"}
    assert "olmo3-7b-think-sft" not in hist
    fresh = set(preflight.models_for_steps("olmo", ["l1n3_fresh"]))
    assert fresh == {
        "olmo3-7b-think-sft",
        "olmo3-7b-think-dpo",
        "olmo3-7b-think",
    }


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
        payload = preflight.run_preflight(
            "qwen", allow_download=False, out=tmp_path / "pf.json", steps="g2 g1"
        )
    assert payload["n_fail"] == 0
    assert payload["models_required"] == ["qwen3-4b"]
    assert payload["n_ok"] == 1
    assert (tmp_path / "pf.json").is_file()


def test_unknown_step_fails_closed():
    with pytest.raises(ValueError, match="unknown STEPS"):
        preflight.models_for_steps("qwen", ["not_a_real_step"])
