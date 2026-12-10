"""CPU smoke: log_pass + helix/jlens/neurons on Pythia-70M; Qwen3-0.6B heavy; Qwen3-4B dry-run."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

torch = pytest.importorskip("torch")

from rc.cli import app  # noqa: E402
from rc.exp import e0_competence as e0  # noqa: E402
from rc.repr import helix, jlens, neurons  # noqa: E402
from rc.run import cache, model, prompts  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "configs" / "campaigns" / "e0_round1.yaml"
REPR_QWEN = ROOT / "configs" / "campaigns" / "repr_qwen3_4b.yaml"
PYTHIA = "pythia-70m-deduped"
QWEN06 = "qwen3-0.6b"


def _load(name: str):
    try:
        return model.load(model.load_cfg(name, device="cpu", dtype="float32"), local_files_only=True)
    except OSError as e:
        pytest.skip(f"{name} not in the local Hugging Face cache: {e}")


@pytest.fixture(scope="module")
def pythia():
    return _load(PYTHIA)


@pytest.mark.parametrize("name", [PYTHIA])
def test_cpu_smoke_log_pass_and_vjp_jlens(name, tmp_path):
    L = _load(name)
    ids = prompts.build(L, prompts.FAKE_ITEMS[0]).ids
    pos_update, pos_note, pos_read, pos_pre = 2, 4, max(5, len(ids) - 3), len(ids) - 1
    named = {
        "pos_update": pos_update,
        "pos_note_0": pos_note,
        "pos_read": pos_read,
        "pos_pre_answer": pos_pre,
    }
    row = cache.log_pass(L, ids, named, tmp_path, f"smoke-{L.cfg.name}", print_size=True)
    assert row["n_bytes"] < cache.MAX_ITEM_BYTES
    got = cache.load_item(tmp_path, f"smoke-{L.cfg.name}")
    assert got["resid"].shape[0] == L.n_layers
    assert got["mlp_act"].shape == (L.n_layers, 2, cache.mlp_width(L))

    n = 24
    rng = np.random.default_rng(0)
    values = np.arange(n, dtype=float)
    B = helix.helix_basis(values)
    C = rng.normal(size=(L.d_model, B.shape[1])) * 0.1
    X = B @ C.T + 0.01 * rng.normal(size=(n, L.d_model))
    fit = helix.fit_helix(X, values, layer=0, position="pos_read", pca_dim=min(32, L.d_model), seed=0)
    assert fit.r2_helix > fit.r2_shuffled

    # Real VJP J-lens on a tiny prompt set (one layer).
    short = [ids[: min(12, len(ids))]]
    token_ids = jlens.default_target_token_ids(L.tok, digit_max=9, int_max=20)
    lenses = jlens.estimate_jlens_on_prompts(L, short, token_ids=token_ids[:8], layers=[0])
    assert 0 in lenses and lenses[0].matrix.shape == (8, L.d_model)
    path = jlens.save_jlens(lenses[0], tmp_path)
    assert path.exists() and lenses[0].sha256 == jlens.load_jlens(tmp_path, 0).sha256

    W_U = L.model.get_output_embeddings().weight.detach().float().cpu().numpy()
    h = got["resid"][0, 2].astype(np.float64)
    scores = jlens.number_race_scores(W_U, lenses[0], h, token_ids[0], token_ids[1])
    assert "margin" in scores

    # Margin grads on MLP post-activations at pos_read / pos_pre_answer.
    grads = neurons.margin_grads_mlp_act(
        L, ids, named, int(token_ids[0]), int(token_ids[1]), layers=[0],
    )
    assert 0 in grads["grads"] and grads["grads"][0].shape[0] == 2

    attr = rng.normal(size=cache.mlp_width(L))
    ranked = neurons.rank_neurons(attr, layer=0, position="pos_read", top_k=5)
    assert len(ranked) == 5


@pytest.mark.heavy
def test_qwen06_heavy_smoke(tmp_path):
    """Marked heavy: runs once Qwen3-0.6B weights are cached."""
    L = _load(QWEN06)
    ids = prompts.build(L, prompts.FAKE_ITEMS[0]).ids
    named = {
        "pos_update": 2,
        "pos_note_0": 4,
        "pos_read": max(5, len(ids) - 3),
        "pos_pre_answer": len(ids) - 1,
    }
    row = cache.log_pass(L, ids, named, tmp_path, "qwen06", print_size=True)
    assert row["n_bytes"] < cache.MAX_ITEM_BYTES
    toks = jlens.default_target_token_ids(L.tok, digit_max=3, int_max=5)
    lenses = jlens.estimate_jlens_on_prompts(L, [ids[:16]], token_ids=toks[:4], layers=[0])
    assert lenses[0].matrix.shape[1] == L.d_model


def test_qwen3_4b_e0_and_repr_dry_run_hours_and_rupees():
    """Dry-run only: no model load, no GPU. Prints hours and rupees for Qwen3-4B."""
    cfg = yaml.safe_load(CAMPAIGN.read_text(encoding="utf-8"))
    lines: list[str] = []
    est = e0.dry_run(cfg, n=1200, echo=lines.append)
    assert est.hours > 0 and est.rupees_gst > 0
    h_cost = helix.dry_run_cost()
    j_cost = jlens.dry_run_cost()
    n_cost = neurons.dry_run_cost()
    print("Qwen3-4B E0 dry-run hours", round(est.hours, 3), "Rs_gst", round(est.rupees_gst, 0))
    print("repr helix-fit dry-run gpu_h", h_cost["gpu_hours_fit"], "Rs", h_cost["rupees_fit"])
    print("repr helix-patch dry-run gpu_h", round(h_cost["gpu_hours"], 3),
          "Rs_gst", round(h_cost["rupees_with_gst"], 0))
    print("repr jlens-fit dry-run gpu_h", round(j_cost["gpu_hours"], 3),
          "Rs_gst", round(j_cost["rupees_with_gst"], 0))
    print("repr neurons-ablate dry-run gpu_h", round(n_cost["gpu_hours"], 3),
          "Rs_gst", round(n_cost["rupees_with_gst"], 0))
    for line in lines:
        print(line)
    assert cfg["logging"]["max_item_bytes"] == 8_000_000
    assert cfg["logging"]["mlp_neuron_activations"]["positions"] == ["pos_read", "pos_pre_answer"]

    runner = CliRunner()
    result = runner.invoke(app, ["repr", "dry-run-all", "--config", str(REPR_QWEN)])
    assert result.exit_code == 0, result.output
    assert "jlens-fit" in result.output and "neurons-ablate" in result.output
    for cmd in ("jlens-fit", "prep-race", "race", "helix-fit", "helix-patch", "prep-neurons", "neurons-rank", "neurons-ablate"):
        r = runner.invoke(app, ["repr", cmd, "--dry-run", "--config", str(REPR_QWEN)])
        assert r.exit_code == 0, f"{cmd}: {r.output}"
        assert "gpu_hours" in r.output or "0.000" in r.output or "Rs" in r.output or cmd in r.output
