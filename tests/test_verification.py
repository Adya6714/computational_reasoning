"""SWARM-GENERATED | role=verifier | item=verification | date=2026-12-04
(1) second implementation agrees; (2) mutation tests: broken code MUST make the checks fail; (3) null/shuffle test."""
import numpy as np
import pytest
torch = pytest.importorskip("torch")
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
from rc.interp.patching import Cache
from rc.model.hooks import assert_no_hooks, patch_residual, position_patch, count_hooks
from rc.interp import readouts as R
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent / "independent"))
import second_impl as S

torch.manual_seed(0)
M = GPTNeoXForCausalLM(GPTNeoXConfig(vocab_size=120, hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
                                      intermediate_size=64, max_position_embeddings=64)).eval()
PATH = "gpt_neox.layers"
REC = torch.randint(0, 120, (14,)).tolist()
DON = REC.copy(); DON[5] = (DON[5] + 7) % 120; DON[9] = (DON[9] + 3) % 120
UP, DOWN = [11, 12, 13], [20, 21]
POS = [5, 9]
cache = Cache(M, PATH, 3)


def rc_effect(rec, don, layer, positions):
    dres = cache.residuals(don, positions)[layer]
    base, _ = cache.m(rec, [UP, DOWN], 0, 1)
    pm, _ = cache.m(rec, [UP, DOWN], 0, 1, {layer: position_patch(positions, dres)})
    return pm - base


def indep_effect(rec, don, layer, positions):
    lm = M.gpt_neox.layers[layer]
    dv = S.residual_at(M, lm, don, positions)
    return S.patched_m(M, lm, rec, UP, DOWN, positions, dv) - S.m_value(M, rec, UP, DOWN)


def test_second_implementation_agrees_for_m_and_effect():
    a, _ = cache.m(REC, [UP, DOWN], 0, 1)
    assert abs(a - S.m_value(M, REC, UP, DOWN)) < 1e-4
    for layer in range(3):
        assert abs(rc_effect(REC, DON, layer, POS) - indep_effect(REC, DON, layer, POS)) < 1e-4


def test_mutation_swapped_donor_recipient_is_detected():
    t = rc_effect(REC, DON, 0, POS)
    rev = rc_effect(DON, REC, 0, POS)
    assert abs(t) > 1e-4 and abs(t - indep_effect(DON, REC, 0, POS)) > 1e-5   # swapped roles give a different number
    assert abs(rev - indep_effect(DON, REC, 0, POS)) < 1e-4                   # and the independent impl matches the true reverse


def test_mutation_off_by_one_position_is_detected():
    good = rc_effect(REC, DON, 0, POS)
    bad = rc_effect(REC, DON, 0, [p + 1 for p in POS])
    assert abs(good - bad) > 1e-4
    assert abs(bad - indep_effect(REC, DON, 0, POS)) > 1e-4                   # the independent check would flag the mutant


def test_mutation_leaked_hook_is_detected():
    h = M.gpt_neox.layers[0].register_forward_hook(lambda *a: None)
    with pytest.raises(AssertionError):
        assert_no_hooks(M)
    h.remove()
    assert_no_hooks(M)


def test_identity_patch_before_and_after_other_patches():
    d0 = rc_effect(REC, REC, 1, POS)
    rc_effect(REC, DON, 1, POS)
    assert abs(d0) < 1e-6 and abs(rc_effect(REC, REC, 1, POS)) < 1e-6          # no leakage across forwards
    assert count_hooks(M) == 0


def test_null_shuffled_labels_probe_at_chance():
    rng = np.random.default_rng(0)
    n, H = 240, 32
    g = np.repeat(np.arange(8), n // 8)
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, H)); X[:, 0] += 5.0 * (y - 0.5)                      # planted linear signal
    folds = R.group_folds(g)
    real = np.mean(list(R.cv_by_group(X, y, g, folds).values()))
    shuf = np.mean(list(R.cv_by_group(X, R.shuffled_within_group(y, g, 1), g, folds).values()))
    assert real > 0.8 and 0.35 < shuf < 0.65
