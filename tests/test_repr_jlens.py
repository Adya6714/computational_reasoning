"""J-lens VJP fit, closed-form check, number-race filter, PERSIST vs SWITCH (I2)."""
from __future__ import annotations

import numpy as np

from rc.repr import jlens


class _Tok:
    def encode(self, text, add_special_tokens=False):
        return [ord(str(text)[0])]


def test_identity_lens_and_token_scores():
    d = 8
    toks = (3, 5, 7)
    lens = jlens.identity_lens(d, token_ids=toks, layer=2)
    assert lens.matrix.shape == (3, d)
    assert lens.token_ids == toks
    # Fitted-style lens: one-hot rows.
    J = np.zeros((3, d))
    J[0, 1] = 2.0
    J[1, 2] = 3.0
    fitted = jlens.JLens(layer=0, matrix=J, token_ids=toks, n_prompts=1, n_positions=1,
                         sha256=jlens._matrix_sha(J, toks))
    h = np.zeros(d)
    h[1] = 1.0
    scores = jlens.jlens_token_scores(fitted, h)
    assert scores[3] == 2.0 and scores[5] == 0.0


def test_fit_jlens_from_rows_and_cache(tmp_path):
    d, K = 4, 3
    toks = (10, 11, 12)
    mats = [np.ones((K, d)) * (i + 1) for i in range(3)]
    lens = jlens.fit_jlens_from_rows(mats, toks, layer=1)
    assert np.allclose(lens.matrix, 2.0 * np.ones((K, d)))
    path = jlens.save_jlens(lens, tmp_path)
    assert path.exists()
    loaded = jlens.load_jlens(tmp_path, 1)
    assert np.allclose(loaded.matrix, lens.matrix)
    assert loaded.token_ids == toks
    assert loaded.sha256 == lens.sha256
    assert loaded.n_prompts == 3


def test_closed_form_linear_vjp_matches_autograd():
    """2-layer position-wise linear net: autograd VJP rows match the analytic Jacobian."""
    rng = np.random.default_rng(0)
    d0, d1, d2, V = 5, 6, 7, 20
    W1 = rng.normal(size=(d1, d0))
    W2 = rng.normal(size=(d2, d1))
    W_U = rng.normal(size=(V, d2))
    toks = [1, 4, 9]
    T = 5
    prompts = [rng.normal(size=(T, d0)) for _ in range(3)]
    exact = jlens.closed_form_linear_jlens(W1, W2, W_U, toks, T=T)
    fitted = jlens.estimate_jlens_on_linear_toy(W1, W2, W_U, prompts, toks)
    assert fitted[0].matrix.shape == (len(toks), d1)
    assert fitted[1].matrix.shape == (len(toks), d2)
    assert np.allclose(fitted[0].matrix, exact["layer0"], atol=1e-8)
    assert np.allclose(fitted[1].matrix, exact["layer1"], atol=1e-8)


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
    rng = np.random.default_rng(0)
    W_U = rng.normal(size=(V, d))
    true_t, stale_t = 10, 11
    # Lens rows: true token aligns with W_U[true], stale with W_U[stale].
    J = np.stack([W_U[true_t], W_U[stale_t]], axis=0)
    lens = jlens.JLens(
        layer=0, matrix=J, token_ids=(true_t, stale_t),
        n_prompts=1, n_positions=1, sha256=jlens._matrix_sha(J, (true_t, stale_t)),
    )
    h_true = W_U[true_t]
    scores = jlens.number_race_scores(W_U, lens, h_true, true_t, stale_t)
    assert scores["margin"] > 0
    assert scores["true_prob"] > scores["stale_prob"]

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


def test_first_token_ids_default_targets_and_dry_run():
    ids = jlens.first_token_ids(_Tok(), [120, 225])
    assert ids == [ord("1"), ord("2")]
    toks = jlens.default_target_token_ids(_Tok(), digit_max=9, int_max=20)
    assert ord("0") in toks and len(toks) >= 10
    cost = jlens.dry_run_cost(n_prompts=10, n_layers=2, n_tokens_K=5)
    assert cost["gpu_hours"] > 0
    assert "rupees_with_gst" in cost
    assert "no final norm" in cost["note"]


def test_generic_prompts_deterministic():
    class T:
        def encode(self, text, add_special_tokens=False):
            return list(range(min(8, len(text))))

    a = jlens.generic_prompt_ids(T(), n=5, seed=0)
    b = jlens.generic_prompt_ids(T(), n=5, seed=0)
    assert a == b and len(a) == 5


def test_fit_jlens_finite_diff_compat():
    d = 4
    mats = [np.eye(d) * (i + 1) for i in range(3)]
    lens = jlens.fit_jlens_finite_diff(mats, layer=1)
    assert np.allclose(lens.matrix, 2.0 * np.eye(d))
