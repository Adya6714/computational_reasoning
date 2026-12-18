"""DAS on Pythia-70M (CPU, float32): orthonormal R of rank 1/4/16 trained on given examples."""
from __future__ import annotations

import itertools

import pytest

torch = pytest.importorskip("torch")

from rc.run import das, hooks, model, prompts  # noqa: E402

PYTHIA = "pythia-70m-deduped"
LAYER = 3


@pytest.fixture(scope="module")
def L():
    try:
        return model.load(PYTHIA, local_files_only=True)
    except OSError as e:
        pytest.skip(f"{PYTHIA} not in the local Hugging Face cache: {e}")


@pytest.fixture(scope="module")
def examples(L):
    built = {it.item_id: (it, prompts.build(L, it).ids) for it in prompts.FAKE_ITEMS}
    out = []
    for (b, bids), (s, sids) in itertools.islice(itertools.permutations(built.values(), 2), 8):
        out.append(das.DASExample(base_ids=bids, source_ids=sids, base_positions=[len(bids) - 1],
                                  source_positions=[len(sids) - 1], target=s.rivals["current"]))
    return out


@pytest.mark.parametrize("rank", das.RANKS)
def test_fit_returns_orthonormal_basis_and_lowers_loss(L, examples, rank):
    before = [p.clone() for p in L.model.parameters()]
    res = das.fit(L, LAYER, examples, rank=rank, epochs=4, lr=5e-2, seed=0)
    assert res.R.shape == (L.d_model, rank) and res.R.dtype == torch.float32
    assert torch.allclose(res.R.T @ res.R, torch.eye(rank), atol=1e-5)
    assert (res.layer, res.rank, len(res.losses)) == (LAYER, rank, 4)
    assert res.losses[-1] < res.losses[0]
    assert all(torch.equal(a, b) for a, b in zip(before, L.model.parameters()))
    assert not any(p.requires_grad for p in L.model.parameters())
    hooks.assert_no_hooks(L.model)


def test_fit_is_deterministic_given_seed(L, examples):
    a = das.fit(L, LAYER, examples[:3], rank=1, epochs=2, seed=3)
    b = das.fit(L, LAYER, examples[:3], rank=1, epochs=2, seed=3)
    assert torch.equal(a.R, b.R) and a.losses == b.losses


def test_trained_subspace_beats_random_subspace_on_training_examples(L, examples):
    res = das.fit(L, LAYER, examples, rank=4, epochs=4, lr=5e-2, seed=0)
    rand = hooks.random_subspaces(L.d_model, 4, [0])[0]
    src = das.source_states(L, LAYER, examples)
    with torch.no_grad():
        trained = sum(das.target_logprob(L, LAYER, res.R, ex, s).item() for ex, s in zip(examples, src))
        random = sum(das.target_logprob(L, LAYER, rand, ex, s).item() for ex, s in zip(examples, src))
    assert trained > random


def test_fit_rejects_bad_inputs(L, examples):
    with pytest.raises(ValueError, match="rank"):
        das.fit(L, LAYER, examples, rank=0)
    bad = das.DASExample(examples[0].base_ids, examples[0].source_ids, [1, 2], [3], 5)
    with pytest.raises(ValueError, match="equal length"):
        das.fit(L, LAYER, [bad], rank=1)
