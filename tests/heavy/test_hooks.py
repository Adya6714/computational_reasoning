"""SWARM-GENERATED | role=verifier | item=3.4 | date=2026-12-04
G5/G6/G9-style tests on tiny random models of BOTH families (no downloads)."""
import pytest

torch = pytest.importorskip("torch")
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, Qwen3Config, Qwen3ForCausalLM  # noqa: E402

from rc.run.hooks import (  # noqa: E402
    assert_no_hooks,
    capture_residual,
    count_hooks,
    patch_residual,
    position_patch,
)
from rc.run.score import sequence_logprobs  # noqa: E402

torch.manual_seed(0)


def tiny(family):
    if family == "gpt_neox":
        m = GPTNeoXForCausalLM(GPTNeoXConfig(vocab_size=120, hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
                                              intermediate_size=64, max_position_embeddings=64, use_parallel_residual=True))
        return m.eval(), "gpt_neox.layers"
    m = Qwen3ForCausalLM(Qwen3Config(vocab_size=120, hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
                                      num_key_value_heads=2, head_dim=8, intermediate_size=64, max_position_embeddings=64))
    return m.eval(), "model.layers"


FAMS = ["gpt_neox", "qwen3"]
IDS = torch.randint(0, 120, (2, 12))


@pytest.mark.parametrize("fam", FAMS)
def test_capture_equals_hidden_states(fam):
    m, path = tiny(fam)
    store = {}
    with torch.no_grad(), capture_residual(m, path, [0, 1], store):
        out = m(IDS, output_hidden_states=True)
    for L in (0, 1):  # not the last layer: HF applies final norm to the last hidden state
        assert torch.allclose(store[L], out.hidden_states[L + 1].float(), atol=1e-6)
    assert_no_hooks(m)


@pytest.mark.parametrize("fam", FAMS)
def test_self_patch_is_identity(fam):
    m, path = tiny(fam)
    pos = [3, 4, 5]
    store = {}
    with torch.no_grad(), capture_residual(m, path, [1], store, positions=pos):
        base = m(IDS[:1]).logits
    with torch.no_grad(), patch_residual(m, path, {1: position_patch(pos, store[1][0])}):
        patched = m(IDS[:1]).logits
    assert (base - patched).abs().max() < 1e-5
    assert_no_hooks(m)


@pytest.mark.parametrize("fam", FAMS)
def test_patch_changes_output_only_from_position_onward(fam):
    m, path = tiny(fam)
    with torch.no_grad():
        base = m(IDS[:1]).logits
        v = torch.randn(1, 32) * 5
        with patch_residual(m, path, {0: position_patch([6], v)}):
            patched = m(IDS[:1]).logits
    assert (base[:, :6] - patched[:, :6]).abs().max() < 1e-6      # causal: earlier positions untouched
    assert (base[:, 6:] - patched[:, 6:]).abs().max() > 1e-4


@pytest.mark.parametrize("fam", FAMS)
def test_hooks_removed_even_on_exception(fam):
    m, path = tiny(fam)
    with pytest.raises(RuntimeError):
        with patch_residual(m, path, {0: position_patch([1], torch.zeros(1, 32))}):
            assert count_hooks(m) == 1
            raise RuntimeError("boom")
    assert_no_hooks(m)


@pytest.mark.parametrize("fam", FAMS)
def test_norm_matched_random_patch_runs(fam):
    m, path = tiny(fam)
    pos = [5]
    s1, s2 = {}, {}
    with torch.no_grad(), capture_residual(m, path, [1], s1, positions=pos):
        m(IDS[:1])
    with torch.no_grad(), capture_residual(m, path, [1], s2, positions=pos):
        m(IDS[1:])
    diff = s2[1][0] - s1[1][0]
    g = torch.Generator().manual_seed(1)
    r = torch.randn(diff.shape, generator=g)
    r = r / r.norm() * diff.norm()
    assert abs(r.norm() - diff.norm()) < 1e-5
    with torch.no_grad(), patch_residual(m, path, {1: position_patch(pos, s1[1][0] + r)}):
        out = m(IDS[:1]).logits
    assert out.shape[0] == 1


@pytest.mark.parametrize("fam", FAMS)
def test_sequence_logprob_matches_manual_and_padding(fam):
    m, path = tiny(fam)
    prompt = IDS[0, :7].tolist()
    conts = [[5, 6, 7], [9, 8]]
    got = sequence_logprobs(m, prompt, conts)
    for c, g in zip(conts, got):                       # separate unbatched forward
        ids = torch.tensor([prompt + c])
        with torch.no_grad():
            lp = torch.log_softmax(m(ids).logits.float(), -1)[0]
        man = sum(lp[len(prompt) - 1 + i, t].item() for i, t in enumerate(c))
        assert abs(man - g) < 1e-4
    # batch-of-1 equals batched
    assert abs(sequence_logprobs(m, prompt, [conts[1]])[0] - got[1]) < 1e-4


@pytest.mark.parametrize("fam", FAMS)
def test_cached_scorer_equals_uncached(fam):
    from rc.run.score import sequence_logprobs_cached
    m, path = tiny(fam)
    prompt = IDS[0, :9].tolist()
    conts = [[5, 6, 7, 8], [9, 8], [3]]
    a = sequence_logprobs(m, prompt, conts)
    b = sequence_logprobs_cached(m, prompt, conts)
    assert max(abs(x - y) for x, y in zip(a, b)) < 1e-4
    pos = [4]
    with torch.no_grad():
        v = torch.randn(1, 32)
    a = sequence_logprobs(m, prompt, conts, patch_residual(m, path, {1: position_patch(pos, v)}))
    b = sequence_logprobs_cached(m, prompt, conts, patch_residual(m, path, {1: position_patch(pos, v)}))
    assert max(abs(x - y) for x, y in zip(a, b)) < 1e-4


@pytest.mark.parametrize("fam", FAMS)
def test_embedding_site_capture_and_identity_patch(fam):
    m, path = tiny(fam)
    store = {}
    with torch.no_grad(), capture_residual(m, path, [-1], store):
        out = m(IDS, output_hidden_states=True)
    assert torch.allclose(store[-1], out.hidden_states[0].float(), atol=1e-6)
    pos = [2, 3]
    s = {}
    with torch.no_grad(), capture_residual(m, path, [-1], s, positions=pos):
        base = m(IDS[:1]).logits
    with torch.no_grad(), patch_residual(m, path, {-1: position_patch(pos, s[-1][0])}):
        patched = m(IDS[:1]).logits
    assert (base - patched).abs().max() < 1e-5
    assert_no_hooks(m)
