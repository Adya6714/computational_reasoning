"""Wave-2 fixes: I2 logit lens and sanity, E1 controls, E2 prediction controls, I3 provenance, Olmo DPO template."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

sys.path.insert(0, str(Path(__file__).resolve().parent))

import e2_fixture as fx  # noqa: E402

from rc.exp import e1_probes  # noqa: E402
from rc.exp import e2_interchange as e2
from rc.exp.e0_competence import prompt_for  # noqa: E402
from rc.repr import jlens, prep  # noqa: E402
from rc.run import prompts  # noqa: E402


def test_logit_lens_scores_each_fitted_layer():
    d, V = 8, 50
    rng = np.random.default_rng(0)
    W_U = rng.normal(size=(V, d))
    true_t, stale_t = 10, 11
    J = np.stack([W_U[true_t], W_U[stale_t]], axis=0)
    lens = jlens.JLens(
        layer=0, matrix=J, token_ids=(true_t, stale_t),
        n_prompts=1, n_positions=1, sha256=jlens._matrix_sha(J, (true_t, stale_t)),
    )
    h = np.stack([W_U[true_t], W_U[stale_t]])
    rows = [dict(h=h, true_token=true_t, stale_token=stale_t, trial=jlens.SWITCH_JUSTIFIED, family="F0", item_id="a")]
    table = jlens.number_race_table(W_U, {0: lens, 1: lens}, rows, include_logit_lens=True)
    logit = [r for r in table if r["method"] == jlens.LOGIT_LENS]
    assert {r["layer"] for r in logit} == {0, 1}
    assert all(r["margin"] != 0 for r in logit)
    assert all(r["layer"] != -1 for r in logit)


def test_jlens_sanity_reports_pass_and_fail():
    good = [
        dict(method=jlens.JLENS, layer=2, trial=jlens.SWITCH_JUSTIFIED, margin=0.8),
        dict(method=jlens.JLENS, layer=2, trial="correct", margin=0.4),
        dict(method=jlens.JLENS, layer=2, trial=jlens.PERSIST, margin=-0.5),
    ]
    passed = jlens.jlens_sanity_check(good)
    assert passed["pass"] is True and passed["status"] == "pass"

    bad = [
        dict(method=jlens.JLENS, layer=35, trial="correct", margin=0.55),
        dict(method=jlens.JLENS, layer=35, trial=jlens.PERSIST, margin=0.94),
    ]
    failed = jlens.jlens_sanity_check(bad)
    assert failed["pass"] is False and failed["status"] == "fail"
    assert "PERSIST" in failed["reason"]


def test_control_labels_are_item_level():
    y = np.array([0, 1, 0, 1, 0, 1])
    types = np.array([7, 7, 7, 7, 7, 7])
    labels = e1_probes._control_labels(y, types, np.random.default_rng(0))
    assert labels.shape == y.shape
    # A constant token type must not force one shared label onto every item.
    assert len(set(labels.tolist())) > 1


def test_source_line_label_uses_queried_update_flag():
    assert e1_probes._source_line_label({"target_is_queried": True, "positions": {"pos_update": 152}}) == 1
    assert e1_probes._source_line_label({"target_is_queried": False, "positions": {"pos_update": 152}}) == 0
    assert e1_probes._source_line_label({"source_line": 3, "target_is_queried": True}) == 3


def test_stratified_folds_keep_families_together():
    families = np.repeat(np.arange(12), 4)
    labels = np.tile(np.array([0, 1, 0, 1]), 12)
    folds = e1_probes.group_folds(families, 4, labels=labels)
    for tr, te in folds:
        assert not set(families[tr]) & set(families[te])
        assert set(labels[tr]) == {0, 1}


def test_digits_accuracy_is_mean_per_digit():
    head = e1_probes._DigitRegressor(2, 1.0)
    pred = np.zeros((2, 2, 10))
    pred[0, 0, 1] = 1
    pred[0, 1, 2] = 1
    pred[1, 0, 1] = 1
    pred[1, 1, 9] = 1
    y = np.array([[1, 2], [1, 3]])
    got = head.correct(pred, y)
    assert got[0] == 1.0
    assert got[1] == 0.5


def test_random_init_runs_when_cache_omits_it(tmp_path):
    from test_e1_probes import make_data

    from rc.cli import app

    data = make_data(n_families=10, per_family=6, n_layers=4, d_model=8, n_values=6)
    root = tmp_path / "cache"
    root.mkdir()
    np.save(root / "acts.npy", data.acts)
    data.items.to_parquet(root / "items.parquet", index=False)
    (root / "meta.json").write_text(json.dumps({"layers": data.layers, "positions": data.positions}))
    config = tmp_path / "cfg.yaml"
    config.write_text(yaml.safe_dump({
        "seed": 3, "cache_dir": str(root), "probes": ["value"], "top_k": 3, "n_jobs": 1,
    }))
    out = tmp_path / "out"
    result = CliRunner().invoke(app, ["e1", "probes", "--config", str(config), "--out", str(out)])
    assert result.exit_code == 0, result.output
    scores = pd.read_parquet(out / "scores.parquet")
    assert "random_init" in set(scores.condition)
    assert "gain_bow" in scores.columns
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["random_init"]["status"] == "surrogate"


def test_derived_prediction_controls_match_fixture_programs():
    triad = fx.dev_triads()[0]
    programs, preds, failures = e2.derive_prediction_controls(triad)
    assert failures == []
    assert programs["unrelated"].query_expr == 'inv["B"]'
    assert programs["snapshot"].query_expr == "snap"
    expected = fx.control_predictions(0, triad.operator)
    assert preds["unrelated"]["none"] == expected["unrelated"]["none"]
    assert preds["snapshot"]["none"] == expected["snapshot"]["none"]
    assert preds["reverse"]["none"] == expected["reverse"]["none"]
    assert len(preds["unrelated"]["value"]) == 3
    assert len(preds["reverse"]["none"]) == 1


def test_prediction_controls_are_recorded_in_the_default_manifest_config():
    cfg = e2.merge_config({"experiment": "e2", "seed": 0})
    assert cfg["prediction_controls"]["enabled"] is True
    assert cfg["prediction_controls"]["source"] == "derived"
    assert set(e2.PREDICTION_CONTROLS) <= set(cfg["conditions"])
    off = e2.merge_config({"experiment": "e2", "prediction_controls": False})
    assert off["prediction_controls"]["enabled"] is False
    assert not set(e2.PREDICTION_CONTROLS) & set(off["conditions"])


def test_ablation_outcomes_are_written_with_provenance(tmp_path):
    ranked = tmp_path / "neurons_ranked.jsonl"
    ranked.write_text(
        json.dumps({"layer": 22, "position": "pos_pre_answer", "neuron": 4, "attribution": -1.5}) + "\n"
        + json.dumps({"layer": 30, "position": "pos_read", "neuron": 7, "attribution": -0.2}) + "\n",
        encoding="utf-8",
    )
    data = {
        "persist_clean": [True, False],
        "persist_topk": [False, False],
        "persist_random": [True, False],
        "families": ["a", "b"],
    }
    annotated = prep.ablation_provenance(data, ranked, top_k=1, seed=0)
    path = prep.write_ablation_outcomes(tmp_path / "ablate", annotated)
    loaded = json.loads(path.read_text())
    assert path.name == "ablation_outcomes.json"
    assert loaded["n_ablated"] == 1
    assert loaded["ablated"][0]["neuron"] == 4
    assert loaded["sites"] == [{"layer": 22, "position": "pos_pre_answer"}]
    assert loaded["means"]["persist_clean"] == 0.5
    assert loaded["top_k"] == 1 and loaded["seed"] == 0


def _olmo_tok(name: str):
    from rc.gen import align

    root = Path(__file__).resolve().parents[1]
    try:
        return align.load_tokenizer(str(root / "configs" / "models" / f"{name}.yaml"), local_only=True)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"{name} tokenizer not in local HF cache: {exc}")


class _Item:
    def __init__(self, text: str):
        self.program = type("P", (), {"text": text})()


def test_sft_prompt_can_use_the_dpo_template():
    sft = _olmo_tok("olmo3-7b-think-sft")
    item = _Item("print(3)\n")
    native, native_ids = prompt_for(sft, item, prompt_id="P1b")
    dpo_text, dpo_ids = prompt_for(sft, item, prompt_id="P1b", prompt_template="dpo")
    assert native != dpo_text
    assert len(dpo_ids) - len(native_ids) == 19
    again, _ = prompt_for(sft, item, prompt_id="P1b")
    assert again == native
    assert prompts.chat_template_for(None) is None
