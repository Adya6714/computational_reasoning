"""Direction 10 functional map vs CKA: unit tests, dry-run cost, Pythia CPU smoke."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from rc.analysis import funcmap as fm
from rc.cli import app

ROOT = Path(__file__).resolve().parents[1]
PYTHIA = "EleutherAI/pythia-70m-deduped"
PYTHIA_REV = "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c"


def pythia_cached() -> bool:
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(PYTHIA, "config.json", revision=PYTHIA_REV), str)


needs_pythia = pytest.mark.skipif(not pythia_cached(), reason="Pythia-70M not in the local Hugging Face cache")


def test_fit_map_recovers_known_transform():
    rng = np.random.default_rng(1)
    w_true = rng.normal(size=(6, 6))
    x = rng.normal(size=(40, 6))
    y = x @ w_true
    w = fm.fit_linear_map(x, y)
    assert w == pytest.approx(w_true, abs=1e-6)
    assert fm.map_r2(x, y, w) == pytest.approx(1.0, abs=1e-6)
    # Linear CKA is 1 for identical columns; orthogonal (not arbitrary) feature transforms.
    assert fm.linear_cka(x, x) == pytest.approx(1.0, abs=1e-6)
    q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    assert fm.linear_cka(x, x @ q) == pytest.approx(1.0, abs=1e-5)


def test_functional_score_and_operator_split():
    rng = np.random.default_rng(2)
    # Shared linear map plus noise on held-out ops.
    w = rng.normal(size=(4, 4))
    ops = [f"op{i // 5}" for i in range(40)]
    x_a = rng.normal(size=(40, 4))
    x_b = x_a @ w + rng.normal(size=(40, 4)) * 0.01
    split = fm.split_operators(x_a, x_b, ops, seed=0)
    assert split["train_operators"] and split["held_out_operators"]
    assert set(split["train_operators"]).isdisjoint(split["held_out_operators"])
    scores = fm.functional_score(
        split["x_train_a"], split["x_train_b"], split["x_test_a"], split["x_test_b"],
    )
    assert scores["train_r2"] > 0.9
    assert scores["functional_cosine"] > 0.9
    assert scores["cka_train"] > 0.5
    assert "falsifiable" in scores["note"]


def test_enumerate_pairs_and_dissociation():
    rng = np.random.default_rng(3)
    d = 5
    n = 30
    ops = [f"op{i // 6}" for i in range(n)]
    # Two models almost identical (high CKA) but a third rotated so functional map is still good.
    base = rng.normal(size=(n, d))
    acts = {
        ("BIND", 0): base,
        ("BIND", 1): base + rng.normal(size=(n, d)) * 0.01,
        ("SHUF", 0): base @ np.eye(d),
        ("NEUTRAL", 0): rng.normal(size=(n, d)),
    }
    pairs = fm.enumerate_pairs(acts, ops, seed=0)
    assert len(pairs) == 6
    report = fm.analyse(acts, ops, seed=0)
    assert report["status"] == "proposed"
    assert "does not resolve" in report["note"]
    assert report["dissociation"]["n_pairs"] == 6
    # Force a dissociation case.
    fake = [
        dict(cka_test=0.95, functional_cosine=0.1),
        dict(cka_test=0.2, functional_cosine=0.9),
    ]
    diss = fm.dissociation(fake)
    assert diss["dissociation_observed"] is True
    assert diss["high_cka_low_functional"] == 1
    assert diss["low_cka_high_functional"] == 1


def test_dry_run_cost():
    est = fm.dry_run_cost(n_arms=3, seeds_per_arm=5)
    assert est["n_models"] == 15
    assert est["n_pairs"] == 15 * 14 // 2
    assert est["gpu_hours"] > 0
    text = fm.format_dry_run(est)
    assert "Direction 10" in text and "Rs" in text


def test_analyse_funcmap_cli_dry_run():
    res = CliRunner().invoke(app, ["analyse", "funcmap", "--dry-run"])
    assert res.exit_code == 0, res.output
    assert "Direction 10" in res.output


@needs_pythia
def test_funcmap_pythia_smoke_collect_and_map(tmp_path):
    """Two tiny PEFT adapters on Pythia: collect resid, fit map, CKA, optional interchange."""
    import torch
    from peft import LoraConfig, get_peft_model

    from rc.run import model as rc_model

    try:
        base = rc_model.load("pythia-70m-deduped", local_files_only=True)
    except OSError as exc:
        pytest.skip(f"pythia-70m-deduped is not in the local cache: {exc}")

    def _adapter(scale: float) -> Path:
        raw = rc_model.load("pythia-70m-deduped", local_files_only=True)
        peft_model = get_peft_model(
            raw.model,
            LoraConfig(r=4, lora_alpha=8, target_modules=["query_key_value"], task_type="CAUSAL_LM"),
        )
        with torch.no_grad():
            for name, param in peft_model.named_parameters():
                if "lora_B" in name:
                    param.mul_(0.0).add_(scale)
        out = tmp_path / f"adapter_{scale}"
        peft_model.save_pretrained(out)
        return out

    a_path = _adapter(0.0)
    b_path = _adapter(0.05)
    model_a = rc_model.load_adapter("pythia-70m-deduped", a_path, local_files_only=True)
    model_b = rc_model.load_adapter("pythia-70m-deduped", b_path, local_files_only=True)
    prompts = [
        "Here is a Python program.\n\n```python\nprint(1)\n```\n\nWhat does this program print? Reply with the integer only.",
        "Here is a Python program.\n\n```python\nprint(2)\n```\n\nWhat does this program print? Reply with the integer only.",
        "Here is a Python program.\n\n```python\nprint(3)\n```\n\nWhat does this program print? Reply with the integer only.",
        "Here is a Python program.\n\n```python\nprint(4)\n```\n\nWhat does this program print? Reply with the integer only.",
    ]
    ops = ["op0", "op0", "op1", "op1"]
    layer = 0
    xa = fm.collect_read_site(model_a, prompts, layer=layer, position=-1)
    xb = fm.collect_read_site(model_b, prompts, layer=layer, position=-1)
    assert xa.shape == (4, base.d_model)
    report = fm.pair_report("BIND-s0", "SHUF-s0", xa, xb, ops, seed=0)
    assert report["n_train"] >= 1 and report["n_test"] >= 1
    assert np.isfinite(report["cka_train"])
    w = fm.fit_linear_map(xa[:2], xb[:2])
    inter = fm.cross_model_interchange_accuracy(
        model_a, model_b, prompts[2:], ["3", "4"], w, layer=layer, max_new_tokens=4,
    )
    assert inter["n"] == 2
    assert 0.0 <= inter["accuracy"] <= 1.0
