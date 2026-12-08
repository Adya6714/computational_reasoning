"""J-lens readout, number-race filter, and PERSIST vs SWITCH bootstrap (I2)."""
from __future__ import annotations

import numpy as np

from rc.repr import jlens


class _Tok:
    def encode(self, text, add_special_tokens=False):
        # First character code point as a stand-in token id.
        return [ord(str(text)[0])]


def test_identity_lens_and_readout():
    d, V = 8, 20
    lens = jlens.identity_lens(d, layer=2)
    assert lens.matrix.shape == (d, d)
    W_U = np.eye(V, d)
    h = np.zeros(d)
    h[3] = 2.0
    probs = jlens.readout_probs(W_U, lens, h)
    assert probs.shape == (V,)
    assert abs(probs.sum() - 1.0) < 1e-6


def test_fit_jlens_finite_diff_and_cache(tmp_path):
    d = 4
    mats = [np.eye(d) * (i + 1) for i in range(3)]
    lens = jlens.fit_jlens_finite_diff(mats, layer=1)
    assert np.allclose(lens.matrix, 2.0 * np.eye(d))
    path = jlens.save_jlens(lens, tmp_path)
    assert path.exists()
    loaded = jlens.load_jlens(tmp_path, 1)
    assert np.allclose(loaded.matrix, lens.matrix)
    assert loaded.n_prompts == 3


def test_first_digit_filter_logs_and_keeps():
    records = [
        dict(true_value=125, stale_value=90, item_id="a"),
        dict(true_value=125, stale_value=120, item_id="b"),
        dict(true_value=7, stale_value=3, item_id="c"),
    ]
    out = jlens.filter_first_digit_items(records)
    assert out["log"]["n_kept"] == 2
    assert out["log"]["n_dropped"] == 1
    assert {r["item_id"] for r in out["kept"]} == {"a", "c"}


def test_number_race_and_persist_vs_switch():
    d, V = 8, 50
    W_U = np.random.default_rng(0).normal(size=(V, d))
    lens = jlens.identity_lens(d, layer=0)
    true_t, stale_t = 10, 11
    h_true = W_U[true_t]
    scores = jlens.number_race_scores(W_U, lens, h_true, true_t, stale_t)
    assert scores["margin"] > 0
    assert scores["true_prob"] > scores["stale_prob"]

    rng = np.random.default_rng(1)
    # PERSIST: stale-leaning residual; SWITCH_JUSTIFIED: true-leaning residual.
    rows = []
    for fam in range(6):
        for i in range(3):
            rows.append(dict(
                h=W_U[stale_t] + 0.01 * rng.normal(size=d),
                true_token=true_t, stale_token=stale_t,
                trial=jlens.PERSIST, family=f"F{fam}", item_id=f"p{fam}-{i}",
            ))
            rows.append(dict(
                h=W_U[true_t] + 0.01 * rng.normal(size=d),
                true_token=true_t, stale_token=stale_t,
                trial=jlens.SWITCH_JUSTIFIED, family=f"F{fam}", item_id=f"s{fam}-{i}",
            ))
    table = jlens.number_race_table(W_U, {0: lens}, rows, include_logit_lens=True)
    assert any(r["method"] == jlens.LOGIT_LENS for r in table)
    cmp_ = jlens.compare_persist_vs_switch(table, layer=0, method=jlens.JLENS, n_boot=200, seed=0)
    assert cmp_["n_persist"] == 18
    assert cmp_["persist_minus_switch"]["estimate"] < 0
    assert cmp_["persist_minus_switch"]["interval_ok"]


def test_first_token_ids_and_dry_run():
    ids = jlens.first_token_ids(_Tok(), [120, 225])
    assert ids == [ord("1"), ord("2")]
    cost = jlens.dry_run_cost(n_prompts=10, n_layers=2, pairs_per_prompt=2, n_probe=2)
    assert cost["gpu_hours"] > 0
    assert "rupees_with_gst" in cost


def test_generic_prompts_deterministic():
    class T:
        def encode(self, text, add_special_tokens=False):
            return list(range(min(8, len(text))))

    a = jlens.generic_prompt_ids(T(), n=5, seed=0)
    b = jlens.generic_prompt_ids(T(), n=5, seed=0)
    assert a == b and len(a) == 5
