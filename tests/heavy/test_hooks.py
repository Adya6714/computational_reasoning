"""Hooks, scoring and caching on tiny random models of both families (GPT-NeoX and Qwen3), no downloads."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, Qwen3Config, Qwen3ForCausalLM  # noqa: E402

from rc.run import cache, hooks  # noqa: E402
from rc.run.model import ModelCfg, wrap  # noqa: E402
from rc.run.score import continuation_logprobs  # noqa: E402

FAMS = ["gpt_neox", "qwen3"]
V, D = 120, 32


class Tok:
    pad_token_id = 0
    eos_token_id = 1


def tiny(family):
    torch.manual_seed(0)
    common = dict(vocab_size=V, hidden_size=D, num_hidden_layers=3, num_attention_heads=4, intermediate_size=64,
                  max_position_embeddings=64)
    if family == "gpt_neox":
        cfg = GPTNeoXConfig(**common, use_parallel_residual=True)
        cfg._attn_implementation = "eager"
        m = GPTNeoXForCausalLM(cfg)
    else:
        cfg = Qwen3Config(**common, num_key_value_heads=2, head_dim=8)
        cfg._attn_implementation = "eager"
        m = Qwen3ForCausalLM(cfg)
    rev = "0" * 40
    return wrap(m.eval(), Tok(), ModelCfg(name=family, hf_id=family, revision=rev, tokenizer_revision=rev))


IDS = torch.randint(2, V, (2, 12), generator=torch.Generator().manual_seed(1))


def run(L, ids=IDS[:1]):
    with torch.no_grad():
        return L.model(input_ids=ids).logits


def grab(L, site, layers, pos, ids=IDS[:1]):
    store = {}
    with torch.no_grad(), hooks.capture(L, site, layers, store, pos):
        L.model(input_ids=ids)
    return {k[1]: v[0] for k, v in store.items()}


@pytest.mark.parametrize("fam", FAMS)
def test_sizes_read_from_model_config(fam):
    L = tiny(fam)
    assert (L.n_layers, L.d_model, L.n_heads) == (3, D, 4)


@pytest.mark.parametrize("fam", FAMS)
def test_capture_equals_hidden_states(fam):
    L = tiny(fam)
    vals = grab(L, "resid", [-1, 0, 1], None, IDS)
    with torch.no_grad():
        hs = L.model(input_ids=IDS, output_hidden_states=True).hidden_states
    store = {}
    with torch.no_grad(), hooks.capture(L, "resid", [-1, 0, 1], store):
        L.model(input_ids=IDS)
    for layer in (-1, 0, 1):          # not the last layer: HF applies the final norm to the last hidden state
        assert torch.equal(store[("resid", layer)], hs[layer + 1])
    assert vals[0].shape == (IDS.shape[1], D)
    hooks.assert_no_hooks(L.model)


@pytest.mark.parametrize("fam", FAMS)
@pytest.mark.parametrize("site", ["resid", "attn", "mlp"])
def test_identity_patch_is_exact(fam, site):
    L = tiny(fam)
    base = run(L)
    pos = [3, 4, 5]
    layers = [-1, 0, 1, 2] if site == "resid" else [0, 1, 2]
    vals = grab(L, site, layers, pos)
    for layer in layers:
        cm = (hooks.patch_resid(L, layer, pos, vals[layer]) if site == "resid"
              else hooks.patch_component(L, layer, site, pos, vals[layer]))
        with cm:
            assert torch.equal(run(L), base), (site, layer)
    hooks.assert_no_hooks(L.model)


@pytest.mark.parametrize("fam", FAMS)
def test_identity_subspace_and_control_patches_are_exact(fam):
    L = tiny(fam)
    pos = [6]
    vals = grab(L, "resid", [1], pos)[1]
    base = run(L)
    with hooks.patch_subspace(L, 1, pos, hooks.random_subspaces(D, 4, [0])[0], vals):
        assert torch.equal(run(L), base)
    batch = IDS[:1].repeat(hooks.N_CONTROL_SEEDS, 1)
    base20 = run(L, batch)
    store = {}
    with torch.no_grad(), hooks.capture(L, "resid", [1], store, pos):
        L.model(input_ids=batch)
    for rank in (None, 4):
        with hooks.random_control(L, 1, pos, store[("resid", 1)], rank=rank):
            assert torch.equal(run(L, batch), base20)
    hooks.assert_no_hooks(L.model)


@pytest.mark.parametrize("fam", FAMS)
def test_patch_changes_output_only_from_position_onward(fam):
    L = tiny(fam)
    base = run(L)
    for cm in (hooks.patch_resid(L, 0, [6], torch.randn(1, D) * 5),
               hooks.patch_component(L, 0, "attn", [6], torch.randn(1, D) * 5),
               hooks.patch_component(L, 0, "mlp", [6], torch.randn(1, D) * 5)):
        with cm:
            patched = run(L)
        assert torch.equal(base[:, :6], patched[:, :6])
        assert (base[:, 6:] - patched[:, 6:]).abs().max() > 1e-4
    hooks.assert_no_hooks(L.model)


@pytest.mark.parametrize("fam", FAMS)
def test_hooks_removed_even_on_exception(fam):
    L = tiny(fam)
    with pytest.raises(RuntimeError, match="boom"):
        with hooks.patch_resid(L, 0, [1], torch.zeros(1, D)):
            assert hooks.count_hooks(L.model) == 1
            raise RuntimeError("boom")
    hooks.assert_no_hooks(L.model)


@pytest.mark.parametrize("fam", FAMS)
def test_sequence_logprob_matches_manual_and_padding(fam):
    L = tiny(fam)
    prompt = IDS[0, :7].tolist()
    conts = [[5, 6, 7], [9, 8]]
    got = continuation_logprobs(L, prompt, conts)
    for c, g in zip(conts, got):
        with torch.no_grad():
            lp = torch.log_softmax(L.model(input_ids=torch.tensor([prompt + c])).logits.float(), -1)[0]
        man = sum(lp[len(prompt) - 1 + i, t].item() for i, t in enumerate(c))
        assert abs(man - g.item()) < 1e-4
    assert abs(continuation_logprobs(L, prompt, [conts[1]])[0].item() - got[1].item()) < 1e-4


@pytest.mark.parametrize("fam", FAMS)
def test_cache_matches_hooks_and_output_attentions(fam, tmp_path):
    L = tiny(fam)
    ids = IDS[0].tolist()
    pos = [2, 11]
    cache.log_pass(L, ids, pos, tmp_path, "t")
    got = cache.load_item(tmp_path, "t")
    with torch.no_grad():
        out = L.model(input_ids=IDS[:1], output_attentions=True)
    for layer in range(L.n_layers):
        assert np.array_equal(got["attn_rows"][layer], out.attentions[layer][0][:, pos].to(torch.float16).numpy())
    vals = grab(L, "resid", range(L.n_layers), pos)
    for layer in range(L.n_layers):
        assert np.array_equal(got["resid"][layer], vals[layer].to(torch.float16).numpy())
    hooks.assert_no_hooks(L.model)
