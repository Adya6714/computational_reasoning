"""CPU smoke: log_pass + helix/jlens/neurons on Pythia-70M and Qwen3-0.6B; Qwen3-4B dry-run."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from rc.exp import e0_competence as e0  # noqa: E402
from rc.repr import helix, jlens, neurons  # noqa: E402
from rc.run import cache, model, prompts  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "configs" / "campaigns" / "e0_round1.yaml"
PYTHIA = "pythia-70m-deduped"
QWEN06 = "qwen3-0.6b"


def _load(name: str):
    # Tests run with the network disabled; skip when weights are not already cached.
    try:
        return model.load(model.load_cfg(name, device="cpu", dtype="float32"), local_files_only=True)
    except OSError as e:
        pytest.skip(f"{name} not in the local Hugging Face cache: {e}")


@pytest.fixture(scope="module", params=[PYTHIA, QWEN06])
def L(request):
    return _load(request.param)


def test_cpu_smoke_log_pass_prints_size_and_fits_budget(L, tmp_path):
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
    assert got["mlp_act_positions"].tolist() == [pos_read, pos_pre]
    # Helix on random values over layers at pos_read index in the resid stack.
    # Named order: update, note, read, pre_answer -> index 2 is pos_read.
    n = 24
    rng = np.random.default_rng(0)
    values = np.arange(n, dtype=float)
    # Synthetic activations shaped like a weak helix in d_model.
    B = helix.helix_basis(values)
    C = rng.normal(size=(L.d_model, B.shape[1])) * 0.1
    X = B @ C.T + 0.01 * rng.normal(size=(n, L.d_model))
    fit = helix.fit_helix(X, values, layer=0, position="pos_read", pca_dim=min(32, L.d_model), seed=0)
    assert fit.r2_helix > fit.r2_shuffled

    W_U = L.model.get_output_embeddings().weight.detach().float().cpu().numpy()
    lens = jlens.identity_lens(L.d_model, layer=0)
    h = got["resid"][0, 2].astype(np.float64)
    # Number race needs two token ids; use first vocab tokens as placeholders.
    scores = jlens.number_race_scores(W_U, lens, h, 10, 11)
    assert "margin" in scores

    attr = rng.normal(size=cache.mlp_width(L))
    ranked = neurons.rank_neurons(attr, layer=0, position="pos_read", top_k=5)
    assert len(ranked) == 5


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
    print("repr helix dry-run", h_cost)
    print("repr jlens dry-run gpu_h", round(j_cost["gpu_hours"], 3),
          "Rs_gst", round(j_cost["rupees_with_gst"], 0))
    print("repr neurons dry-run ablation Rs", round(n_cost["rupees_ablation_est"] * 1.18, 0))
    for line in lines:
        print(line)
    assert cfg["logging"]["max_item_bytes"] == 8_000_000
    assert cfg["logging"]["mlp_neuron_activations"]["positions"] == ["pos_read", "pos_pre_answer"]
