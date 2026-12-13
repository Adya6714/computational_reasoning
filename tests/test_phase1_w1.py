"""W1 unit + streaming/state_dict e2e tests (CPU only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from rc.cli import app
from rc.exp.phase1 import w1


def test_changed_fraction_and_cosine():
    delta = np.array([0.0, 0.0, 1.0, -1.0])
    assert w1.changed_fraction(delta, tolerance=0.5) == 0.5
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    assert w1.cosine_delta(a, b) == pytest.approx(1.0)
    assert w1.cosine_delta(a, -a) == pytest.approx(-1.0)


def test_classify_skips_attn_norms_and_biases():
    assert w1.classify_parameter("model.layers.0.self_attn.q_norm.weight")["category"] == "attn_norm"
    assert w1.attn_proj_kind("model.layers.0.self_attn.q_norm.weight") is None
    assert not w1.is_attn_qkv_o("model.layers.0.self_attn.q_norm.weight")
    assert not w1.is_attn_qkv_o("model.layers.0.self_attn.q_proj.bias")
    assert w1.attn_proj_kind("model.layers.0.self_attn.q_proj.weight") == "q"
    assert w1.is_gate_matrix("model.layers.18.mlp.gate_proj.weight")
    assert not w1.is_gate_matrix("model.layers.18.self_attn.q_norm.weight")
    flag_norm = w1.flag_matrix("model.layers.23.self_attn.q_norm.weight", fetch_heads=[(23, 5)])
    assert not flag_norm["flagged"]
    flag_q = w1.flag_matrix("model.layers.23.self_attn.q_proj.weight", fetch_heads=[(23, 5)])
    assert flag_q["flagged"] and "fetch_head_qkvo" in flag_q["reasons"]
    with pytest.raises(ValueError, match="q_norm"):
        w1.per_head_delta_norms(np.ones(128), n_heads=32, matrix_name="model.layers.0.self_attn.q_norm.weight")
    with pytest.raises(w1.W1CoverageError, match="expected 2d"):
        w1.validate_w1_tensor_schema(
            {"model.layers.0.self_attn.q_proj.weight": (128,)},
            n_heads=32,
            n_kv_heads=32,
        )


def test_per_head_and_overlap():
    delta = np.zeros((8, 4))
    delta[0:2] = 1.0
    norms = w1.per_head_delta_norms(
        delta, n_heads=4, matrix_name="model.layers.0.self_attn.q_proj.weight"
    )
    assert len(norms) == 4
    assert norms[0] > norms[2]
    overlap = w1.fetch_head_overlap(
        {(0, 0): 10.0, (0, 1): 1.0, (1, 0): 0.1},
        [(0, 0), (9, 9)],
        top_frac=0.5,
    )
    assert overlap["overlap"] == 0.5
    assert "L0H0" in overlap["intersection"]


def test_smoke_and_cli(tmp_path: Path):
    smoke = w1.run_cpu_smoke(tmp_path / "w1")
    assert "cosine_dpo_rlvr" in smoke or "overlap" in smoke
    assert smoke["n_rows"] > 0
    assert (tmp_path / "w1" / "rows.parquet").is_file()
    runner = CliRunner()
    res = runner.invoke(app, ["phase1", "w1", "--dry-run", "--out", str(tmp_path / "out")])
    assert res.exit_code == 0, res.output
    assert w1.estimate().hours_a100 == 0.0


def test_w1_state_dict_e2e_nonstub(tmp_path: Path):
    """Real W1 compute on in-memory state dicts (same path as streaming safetensors)."""
    rng = np.random.default_rng(0)
    base = {
        "model.layers.0.self_attn.o_proj.weight": rng.normal(size=(32, 32)),
        "model.layers.0.mlp.up_proj.weight": rng.normal(size=(64, 32)),
        "model.layers.1.self_attn.o_proj.weight": rng.normal(size=(32, 32)),
    }

    def bump(d, scale):
        return {k: v + rng.normal(size=v.shape) * scale for k, v in d.items()}

    state_dicts = {
        "sft": base,
        "dpo": bump(base, 0.02),
        "rlvr_0825": bump(base, 0.04),
        "final": bump(base, 0.05),
    }
    result = w1.run_w1(
        {"tolerance": 1e-4, "n_heads": 4},
        tmp_path / "w1_e2e",
        state_dicts=state_dicts,
        fetch_heads=[(18, 0), (20, 1)],
    )
    assert "result" in result
    assert result["fetch_heads_source"] == "explicit"
    rows = pd.read_parquet(tmp_path / "w1_e2e" / "rows.parquet")
    assert len(rows) > 0
    assert "matrix" in rows.columns
    assert "delta_norm" in rows.columns
    assert (tmp_path / "w1_e2e" / "SHA256SUMS").is_file()


def test_olmo_attn_geometry_from_yaml_not_gqa():
    geom = w1.olmo_attn_geometry("olmo3-7b-think")
    assert geom["n_heads"] == 32
    assert geom["n_kv_heads"] == 32
    assert geom["hidden_size"] == 4096
    assert geom["gqa"] == 0
    assert geom["head_dim"] == 128


def test_w1_refuses_exploratory_ranking_method(tmp_path: Path):
    l1n3 = tmp_path / "l1n3"
    l1n3.mkdir()
    (l1n3 / "fetch_heads.json").write_text(
        '{"heads": [{"layer": 17, "head": 3}], "ranking_method": "exploratory_mass_only"}\n',
        encoding="utf-8",
    )
    with pytest.raises(w1.MissingFetchHeadsError, match="behavioural_contrast"):
        w1.resolve_olmo_fetch_heads({"l1n3_out": str(l1n3), "l1_out": str(tmp_path / "no_l1")})


def test_w1_refuses_qwen_g1_fetch_heads_fallback(tmp_path: Path):
    with pytest.raises(w1.MissingFetchHeadsError, match="refusing Qwen|L1n3|fetch_heads"):
        w1.resolve_olmo_fetch_heads({"l1_out": str(tmp_path / "missing_l1"), "l1n3_out": str(tmp_path / "missing_l1n3")})


def test_w1_uses_l1n3_ranked_heads_when_l1_absent(tmp_path: Path):
    l1n3 = tmp_path / "l1n3"
    l1n3.mkdir()
    (l1n3 / "fetch_heads.json").write_text(
        '{"heads": [{"layer": 17, "head": 3, "delta": 1.0}, {"layer": 19, "head": 5, "delta": 0.5}], "ranking_method": "behavioural_contrast"}\n',
        encoding="utf-8",
    )
    heads, source = w1.resolve_olmo_fetch_heads(
        {"l1_out": str(tmp_path / "no_l1"), "l1n3_out": str(l1n3)},
    )
    assert heads == [(17, 3), (19, 5)]
    assert "L1n3" in source


def test_w1_baseline_seeds_stable_across_pythonhashseed(tmp_path: Path):
    """matrix_baseline_seed must not depend on PYTHONHASHSEED / built-in hash()."""
    import hashlib
    import os
    import subprocess
    import sys

    name = "model.layers.18.self_attn.o_proj.weight"
    a = w1.matrix_baseline_seed(0, name, kind="w1-random-baseline")
    b = w1.matrix_baseline_seed(0, name, kind="w1-sparse-null")
    assert a != b
    expected = int(hashlib.sha256(b"0|" + name.encode() + b"|w1-random-baseline").hexdigest()[:16], 16) % (2**63)
    assert a == expected
    # Subprocess with different PYTHONHASHSEED must agree
    code = (
        "from rc.exp.phase1.w1 import matrix_baseline_seed; "
        f"print(matrix_baseline_seed(0, {name!r}, kind='w1-random-baseline'))"
    )
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONHASHSEED": "1", "PYTHONPATH": str(root)}
    out1 = subprocess.check_output([sys.executable, "-c", code], cwd=root, env=env, text=True)
    env["PYTHONHASHSEED"] = "2"
    out2 = subprocess.check_output([sys.executable, "-c", code], cwd=root, env=env, text=True)
    assert int(out1.strip()) == int(out2.strip()) == a


def test_w1_bf16_safetensors_and_incomplete_coverage(tmp_path: Path):
    import torch
    from safetensors.torch import save_file

    def dump(root: Path, scale: float, *, drop: bool = False) -> Path:
        root.mkdir(parents=True, exist_ok=True)
        t = (torch.randn(8, 8) * scale).to(torch.bfloat16)
        payload = {"model.layers.0.self_attn.o_proj.weight": t}
        if not drop:
            payload["model.layers.0.mlp.gate_proj.weight"] = (torch.randn(8, 8) * scale).to(torch.bfloat16)
        save_file(payload, str(root / "model.safetensors"))
        return root

    roots = {
        "sft": dump(tmp_path / "sft", 1.0),
        "dpo": dump(tmp_path / "dpo", 1.01),
        "rlvr_0825": dump(tmp_path / "rlvr", 1.02),
        "final": dump(tmp_path / "final", 1.03),
    }
    result = w1.run_w1(
        {"tolerance": 1e-4, "n_heads": 4, "sparse_n": 5, "seed": 0},
        tmp_path / "w1_bf16",
        weight_roots=roots,
        fetch_heads=[(0, 0)],
    )
    assert result["result"]["cosine_n"] >= 1
    incomplete = dict(roots)
    incomplete["final"] = dump(tmp_path / "final_bad", 1.03, drop=True)
    with pytest.raises(w1.W1CoverageError, match="incomplete"):
        w1.run_w1(
            {"tolerance": 1e-4, "n_heads": 4},
            tmp_path / "w1_bad",
            weight_roots=incomplete,
            fetch_heads=[(0, 0)],
        )


def test_w1_records_baseline_seeds_in_outputs(tmp_path: Path):
    rng = np.random.default_rng(0)
    base = {"model.layers.0.self_attn.o_proj.weight": rng.normal(size=(16, 16))}
    state_dicts = {
        "sft": base,
        "dpo": {k: v + 0.01 for k, v in base.items()},
        "rlvr_0825": {k: v + 0.02 for k, v in base.items()},
        "final": {k: v + 0.03 for k, v in base.items()},
    }
    w1.run_w1(
        {"tolerance": 1e-4, "n_heads": 4, "seed": 7},
        tmp_path / "w1_seeds",
        state_dicts=state_dicts,
        fetch_heads=[(0, 0)],
    )
    rows = pd.read_parquet(tmp_path / "w1_seeds" / "rows.parquet")
    assert "random_baseline_seed" in rows.columns or (tmp_path / "w1_seeds" / "baseline_seeds.json").is_file()
    assert (tmp_path / "w1_seeds" / "baseline_seeds.json").is_file()
