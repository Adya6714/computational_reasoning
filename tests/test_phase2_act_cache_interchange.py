"""Phase 2 activation cache + S2 instrumentation on tiny real tensors (CPU)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from rc.exp.phase1.tiny import qwen3_tiny
from rc.exp.phase2.act_cache import ActivationCache, CacheKey, capture_selected_resid
from rc.exp.phase2.interchange import run_patch_instrumentation, run_sham_instrumentation
from rc.exp.phase2.sites import align_spans


def test_capture_and_cache_resume(tmp_path: Path):
    loaded = qwen3_tiny(n_layers=2, d_model=32, n_heads=4, n_kv=2, seed=0)
    program = "x = 1\nx = 2\nprint(x)\n"
    prompt = "P:\n" + program + "A: "
    aligned = align_spans(
        loaded.tok,
        prompt,
        program,
        {
            "assign_orig": (0, 5),
            "assign_compete": (6, 11),
            "use": (12, 19),
        },
        require_answer=True,
        answer_char=len(prompt) - 1,
    )
    arrays = capture_selected_resid(loaded, aligned.ids, aligned.positions, layers=[0, 1])
    assert arrays["resid"].shape[0] == 2
    assert arrays["resid"].shape[1] == len(aligned.positions)
    assert arrays["resid"].dtype == np.float16

    cache = ActivationCache(tmp_path)
    key = CacheKey(
        item_id="it1",
        checkpoint="SFT",
        revision="0" * 40,
        site_keys=tuple(sorted(aligned.positions.keys())),
        layers=(0, 1),
        prompt_sha256="abc",
    )
    e1 = cache.store(key, arrays, positions=aligned.positions, d_model=arrays["resid"].shape[-1])
    e2 = cache.store(key, arrays, positions=aligned.positions, d_model=arrays["resid"].shape[-1])
    assert e1.sha256 == e2.sha256
    assert cache.has(key)
    loaded_arr = cache.load(key)
    assert loaded_arr["resid"].shape == arrays["resid"].shape


def test_sham_and_patch_instrumentation():
    loaded = qwen3_tiny(n_layers=2, d_model=32, n_heads=4, n_kv=2, seed=1)
    ids = list(range(8))
    positions = [2, 5]
    sham = run_sham_instrumentation(loaded, layer=0, positions=positions, ids=ids)
    assert sham["ok"] is True
    assert sham["tensor_changed"] is False

    # donor values: [P, d]
    values = torch.randn(len(positions), loaded.d_model)
    patch = run_patch_instrumentation(
        loaded, layer=0, positions=positions, ids=ids, values=values
    )
    assert patch["ok"] is True
    assert patch["tensor_changed"] is True
    assert patch["max_abs_delta"] > 0
