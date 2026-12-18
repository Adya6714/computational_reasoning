"""Hooks on Pythia-70M (CPU), in float32 and bfloat16: identity patches, controls, hook cleanup."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from rc.run import hooks, model, prompts  # noqa: E402

PYTHIA = "pythia-70m-deduped"


@pytest.fixture(scope="module", params=["float32", "bfloat16"])
def L(request):
    try:
        return model.load(model.load_cfg(PYTHIA, dtype=request.param), local_files_only=True)
    except OSError as e:
        pytest.skip(f"{PYTHIA} not in the local Hugging Face cache: {e}")


@pytest.fixture(scope="module")
def ids(L):
    return prompts.build(L, prompts.FAKE_ITEMS[0]).ids


def positions(ids):
    return [10, 20, len(ids) - 1]


def logits(L, ids, batch=1):
    with torch.no_grad():
        return L.model(input_ids=torch.tensor([ids] * batch)).logits


def captured(L, ids, site, layers, pos):
    store = {}
    with torch.no_grad(), hooks.capture(L, site, layers, store, pos):
        L.model(input_ids=torch.tensor([ids]))
    return {k[1]: v[0] for k, v in store.items()}


def test_identity_resid_patch_gives_identical_logits_at_every_layer(L, ids):
    base = logits(L, ids)
    pos = positions(ids)
    layers = [-1, *range(L.n_layers)]
    vals = captured(L, ids, "resid", layers, pos)
    for layer in layers:
        with hooks.patch_resid(L, layer, pos, vals[layer]):
            assert torch.equal(logits(L, ids), base), layer
    hooks.assert_no_hooks(L.model)


@pytest.mark.parametrize("component", ["attn", "mlp"])
def test_identity_component_patch_gives_identical_logits(L, ids, component):
    base = logits(L, ids)
    pos = positions(ids)
    vals = captured(L, ids, component, range(L.n_layers), pos)
    for layer in range(L.n_layers):
        with hooks.patch_component(L, layer, component, pos, vals[layer]):
            assert torch.equal(logits(L, ids), base), layer
    hooks.assert_no_hooks(L.model)


def test_identity_subspace_patch_gives_identical_logits(L, ids):
    base = logits(L, ids)
    pos = positions(ids)
    vals = captured(L, ids, "resid", [2], pos)
    R = hooks.random_subspaces(L.d_model, 4, [0])[0]
    with hooks.patch_subspace(L, 2, pos, R, vals[2]):
        assert torch.equal(logits(L, ids), base)
    hooks.assert_no_hooks(L.model)


def test_subspace_patch_moves_only_the_subspace(L, ids):
    other = prompts.build(L, prompts.FAKE_ITEMS[1]).ids
    pos = [len(ids) - 1]
    base_h = captured(L, ids, "resid", [3], pos)[3].float()
    src = captured(L, other, "resid", [3], [len(other) - 1])[3]
    R = hooks.random_subspaces(L.d_model, 4, [5])[0]
    store = {}
    with torch.no_grad(), hooks.patch_subspace(L, 3, pos, R, src), hooks.capture(L, "resid", [3], store, pos):
        L.model(input_ids=torch.tensor([ids]))
    got = store[("resid", 3)][0].float()
    want = (base_h + (src.float() - base_h) @ R @ R.T).to(L.model.dtype).float()
    if L.model.dtype == torch.float32:
        assert torch.allclose(got, want, atol=1e-5)
        assert torch.allclose(got @ R, src.float() @ R, atol=1e-4)
        assert torch.allclose(got - got @ R @ R.T, base_h - base_h @ R @ R.T, atol=1e-4)
    else:
        assert torch.allclose(got, want, rtol=1e-2, atol=1e-2)


def test_patch_changes_logits_only_from_patched_position_on(L, ids):
    base = logits(L, ids)
    p = 15
    with hooks.patch_resid(L, 1, [p], torch.randn(1, L.d_model) * 5):
        patched = logits(L, ids)
    assert torch.equal(patched[:, :p], base[:, :p])
    assert (patched[:, p:] - base[:, p:]).abs().max() > 1e-3


def test_random_control_with_own_source_is_identity_for_all_seeds(L, ids):
    pos = positions(ids)
    n = hooks.N_CONTROL_SEEDS
    base = logits(L, ids, batch=n)
    store = {}
    with torch.no_grad(), hooks.capture(L, "resid", [2], store, pos):
        L.model(input_ids=torch.tensor([ids] * n))
    for rank in (None, 4):
        with hooks.random_control(L, 2, pos, store[("resid", 2)], rank=rank) as info:
            assert torch.equal(logits(L, ids, batch=hooks.N_CONTROL_SEEDS), base)
        assert info["seeds"] == list(range(20))
    hooks.assert_no_hooks(L.model)


def test_random_control_is_norm_matched_seeded_and_batched(L, ids):
    other = prompts.build(L, prompts.FAKE_ITEMS[2]).ids
    pos = [len(ids) - 1]
    base_h = captured(L, ids, "resid", [2], pos)[2].float()
    src = captured(L, other, "resid", [2], [len(other) - 1])[2]
    n = hooks.N_CONTROL_SEEDS
    runs = []
    for _ in range(2):
        store = {}
        with torch.no_grad(), hooks.random_control(L, 2, pos, src, seed=7) as info, \
                hooks.capture(L, "resid", [2], store, pos):
            out = L.model(input_ids=torch.tensor([ids] * (2 * n))).logits
        runs.append((out, store[("resid", 2)].float()))
    assert info["seeds"] == list(range(7, 27))
    (out, h), (out2, _) = runs
    assert torch.equal(out, out2)
    assert torch.equal(out[0::2], out[1::2])           # two rows per seed group, seed-major
    assert not torch.equal(out[0], out[2])
    want = (src.float() - base_h).norm(dim=-1)
    got = (h - base_h).norm(dim=-1)
    rtol = 1e-4 if L.model.dtype == torch.float32 else 3e-2
    assert torch.allclose(got, want.expand_as(got), rtol=rtol)
    hooks.assert_no_hooks(L.model)


@pytest.mark.parametrize("site", hooks.SITES)
def test_sham_hook_is_identity_at_every_site(L, ids, site):
    base = logits(L, ids)
    with hooks.sham(L, site, 2, positions(ids)):
        assert hooks.count_hooks(L.model) == 1
        assert torch.equal(logits(L, ids), base)
    hooks.assert_no_hooks(L.model)


@pytest.mark.parametrize("site", hooks.COMPONENTS)
def test_random_control_at_component_sites_is_norm_matched(L, ids, site):
    other = prompts.build(L, prompts.FAKE_ITEMS[2]).ids
    pos = [len(ids) - 1]
    base_h = captured(L, ids, site, [2], pos)[2].float()
    src = captured(L, other, site, [2], [len(other) - 1])[2]
    n = 4
    store = {}
    with torch.no_grad(), hooks.random_control(L, 2, pos, src, n_seeds=n, site=site), \
            hooks.capture(L, site, [2], store, pos):
        L.model(input_ids=torch.tensor([ids] * n))
    got = (store[(site, 2)].float() - base_h).norm(dim=-1)
    want = (src.float() - base_h).norm(dim=-1).expand_as(got)
    rtol = 1e-4 if L.model.dtype == torch.float32 else 3e-2
    assert torch.allclose(got, want, rtol=rtol)
    hooks.assert_no_hooks(L.model)


def test_random_control_rejects_batch_not_multiple_of_seeds(L, ids):
    pos = [len(ids) - 1]
    with pytest.raises(ValueError, match="multiple"), hooks.random_control(L, 0, pos, torch.zeros(1, L.d_model)):
        logits(L, ids, batch=3)
    hooks.assert_no_hooks(L.model)


def test_no_hooks_left_after_exit_or_error(L, ids):
    pos = positions(ids)
    v = torch.zeros(len(pos), L.d_model)
    R = hooks.random_subspaces(L.d_model, 1, [0])[0]
    managers = [
        lambda: hooks.patch_resid(L, 0, pos, v),
        lambda: hooks.patch_component(L, 1, "attn", pos, v),
        lambda: hooks.patch_component(L, 1, "mlp", pos, v),
        lambda: hooks.patch_subspace(L, 2, pos, R, v),
        lambda: hooks.random_control(L, 3, pos, v),
        lambda: hooks.capture(L, "resid", range(L.n_layers), {}, pos),
        lambda: hooks.capture_attn_rows(L, range(L.n_layers), {}, pos),
    ]
    for make in managers:
        with make():
            assert hooks.count_hooks(L.model) > 0
        hooks.assert_no_hooks(L.model)
        with pytest.raises(RuntimeError, match="boom"), make():
            raise RuntimeError("boom")
        hooks.assert_no_hooks(L.model)


def test_out_of_range_positions_raise(L, ids):
    with pytest.raises(IndexError), hooks.patch_resid(L, 0, [len(ids)], torch.zeros(1, L.d_model)):
        logits(L, ids)
    with pytest.raises(ValueError, match="component"):
        hooks.patch_component(L, 0, "resid", [0], torch.zeros(1, L.d_model))
    hooks.assert_no_hooks(L.model)
