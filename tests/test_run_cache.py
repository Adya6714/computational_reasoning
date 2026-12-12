"""Activation cache on Pythia-70M (CPU), float32 and bfloat16: logged values equal what hooks see."""
from __future__ import annotations

import hashlib

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rc.run import cache, hooks, model, prompts  # noqa: E402

PYTHIA = "pythia-70m-deduped"


@pytest.fixture(scope="module", params=["float32", "bfloat16"])
def L(request):
    try:
        return model.load(model.load_cfg(PYTHIA, dtype=request.param), local_files_only=True)
    except OSError as e:
        pytest.skip(f"{PYTHIA} not in the local Hugging Face cache: {e}")


def fp16(t):
    return t.detach().to(torch.float16).numpy()


def _mlp_down(L, layer: int):
    mlp = L.mlp(layer)
    return mlp.down_proj if hasattr(mlp, "down_proj") else mlp.dense_4h_to_h


def test_logged_values_equal_values_seen_in_hooks(L, tmp_path):
    ids = prompts.build(L, prompts.FAKE_ITEMS[0]).ids
    pos, apos = [5, 17, len(ids) - 1], [len(ids) - 1]
    seen: dict = {}

    def record(key):
        def hook(mod, inp, out):
            seen[key] = out

        return hook

    def record_pre(key):
        def hook(mod, inp):
            seen[key] = inp[0] if isinstance(inp, tuple) else inp

        return hook

    handles = [L.embed().register_forward_hook(record(("embed", None)))]
    for layer in range(L.n_layers):
        handles.append(L.layers[layer].register_forward_hook(record(("resid", layer))))
        handles.append(L.attn(layer).register_forward_hook(record(("attn", layer))))
        handles.append(L.mlp(layer).register_forward_hook(record(("mlp", layer))))
        handles.append(_mlp_down(L, layer).register_forward_pre_hook(record_pre(("mlp_act", layer))))
    try:
        row = cache.log_pass(L, ids, pos, tmp_path, "fake-000", attn_positions=apos, print_size=True)
    finally:
        for h in handles:
            h.remove()
    hooks.assert_no_hooks(L.model)

    got = cache.load_item(tmp_path, "fake-000")
    assert np.array_equal(got["ids"], ids) and got["positions"].tolist() == pos
    assert np.array_equal(got["embed"], fp16(seen[("embed", None)][0, pos]))
    d_mlp = cache.mlp_width(L)
    for layer in range(L.n_layers):
        assert np.array_equal(got["resid"][layer], fp16(seen[("resid", layer)][0, pos])), layer
        assert np.array_equal(got["attn"][layer], fp16(seen[("attn", layer)][0][0, pos])), layer
        assert np.array_equal(got["mlp"][layer], fp16(seen[("mlp", layer)][0, pos])), layer
        assert np.array_equal(got["attn_rows"][layer], fp16(seen[("attn", layer)][1][0][:, apos])), layer
        assert np.array_equal(got["mlp_act"][layer], fp16(seen[("mlp_act", layer)][0, apos])), layer
    T = len(ids)
    assert got["resid"].shape == (L.n_layers, len(pos), L.d_model)
    assert got["attn_rows"].shape == (L.n_layers, L.n_heads, len(apos), T)
    assert got["mlp_act"].shape == (L.n_layers, len(apos), d_mlp)
    assert got["mlp_act_positions"].tolist() == apos
    rows = got["attn_rows"].astype(np.float32)
    assert np.allclose(rows.sum(-1), 1.0, atol=1e-2)
    assert np.all(rows[..., apos[0] + 1:] == 0)
    assert row["n_bytes"] < cache.MAX_ITEM_BYTES
    assert row["d_mlp"] == d_mlp
    assert cache.MAX_ITEM_BYTES == 8_000_000


def test_budget_is_8mb_and_default_attn_keeps_pos_read_and_pre_answer(L, tmp_path):
    assert cache.MAX_ITEM_BYTES == 8_000_000
    ids = prompts.build(L, prompts.FAKE_ITEMS[0]).ids
    pos_note, pos_update, pos_read, pos_pre_answer = 2, 6, len(ids) - 3, len(ids) - 1

    # Passing a full list without attn_positions defaults attention rows to [pos_read, pos_pre_answer].
    row1 = cache.log_pass(L, ids, [pos_note, pos_update, pos_read, pos_pre_answer], tmp_path, "seq")
    assert row1["positions"] == [pos_note, pos_update, pos_read, pos_pre_answer]
    assert row1["attn_positions"] == [pos_read, pos_pre_answer]
    assert row1["mlp_act_positions"] == [pos_read, pos_pre_answer]
    got1 = cache.load_item(tmp_path, "seq")
    assert got1["resid"].shape == (L.n_layers, 4, L.d_model)
    assert got1["attn_rows"].shape == (L.n_layers, L.n_heads, 2, len(ids))
    assert got1["mlp_act"].shape == (L.n_layers, 2, cache.mlp_width(L))

    # Passing named positions keeps resid/attn/mlp for all 4 and attn_rows / mlp_act for pos_read & pos_pre_answer only.
    named = {"pos_note": pos_note, "pos_update": pos_update, "pos_read": pos_read, "pos_pre_answer": pos_pre_answer}
    row2 = cache.log_pass(L, ids, named, tmp_path, "named", print_size=True)
    assert row2["attn_positions"] == [pos_read, pos_pre_answer]
    assert row2["mlp_act_positions"] == [pos_read, pos_pre_answer]
    got2 = cache.load_item(tmp_path, "named")
    assert np.array_equal(got2["attn_rows"], got1["attn_rows"])
    assert np.array_equal(got2["mlp_act"], got1["mlp_act"])
    assert row2["n_bytes"] < cache.MAX_ITEM_BYTES

    # Explicit pos_read / pos_pre_answer overrides also select just those two rows.
    row3 = cache.log_pass(
        L, ids, [pos_note, pos_update, pos_read, pos_pre_answer], tmp_path, "kw",
        pos_read=pos_read, pos_pre_answer=pos_pre_answer,
    )
    assert row3["attn_positions"] == [pos_read, pos_pre_answer]
    assert row3["mlp_act_positions"] == [pos_read, pos_pre_answer]


def test_logged_residual_matches_output_hidden_states(L, tmp_path):
    ids = prompts.build(L, prompts.FAKE_ITEMS[1]).ids
    pos = [3, len(ids) - 1]
    cache.log_pass(L, ids, pos, tmp_path, "x")
    with torch.no_grad():
        hs = L.model(input_ids=torch.tensor([ids]), output_hidden_states=True).hidden_states
    got = cache.load_item(tmp_path, "x")
    assert np.array_equal(got["embed"], fp16(hs[0][0, pos]))
    for layer in range(L.n_layers - 1):          # the last entry has the final layer norm applied
        assert np.array_equal(got["resid"][layer], fp16(hs[layer + 1][0, pos])), layer


def test_one_file_per_item_and_index(L, tmp_path):
    rows = []
    for it in prompts.FAKE_ITEMS:
        ids = prompts.build(L, it).ids
        rows.append(cache.log_pass(L, ids, [len(ids) - 2, len(ids) - 1], tmp_path, it.item_id))
    files = sorted(p.name for p in tmp_path.glob("*" + cache.SUFFIX))
    assert files == sorted(it.item_id + cache.SUFFIX for it in prompts.FAKE_ITEMS)
    df = cache.read_index(tmp_path)
    assert df["item_id"].tolist() == [it.item_id for it in prompts.FAKE_ITEMS]
    for r in df.to_dict("records"):
        blob = (tmp_path / r["file"]).read_bytes()
        assert r["sha256"] == hashlib.sha256(blob).hexdigest() and r["n_bytes"] == len(blob)
        assert r["n_bytes"] < cache.MAX_ITEM_BYTES
        assert (r["n_layers"], r["d_model"], r["dtype"]) == (L.n_layers, L.d_model, "float16")
        assert r["revision"] == L.cfg.revision
    assert list(df["positions"].iloc[0]) == rows[0]["positions"]


def test_never_overwrites_and_enforces_budget(L, tmp_path):
    ids = prompts.build(L, prompts.FAKE_ITEMS[2]).ids
    cache.log_pass(L, ids, [len(ids) - 1], tmp_path, "a")
    with pytest.raises(FileExistsError):
        cache.log_pass(L, ids, [len(ids) - 1], tmp_path, "a")
    with pytest.raises(ValueError, match="budget"):
        cache.log_pass(L, ids, [len(ids) - 1], tmp_path, "b", max_bytes=100)
    assert not cache.item_path(tmp_path, "b").exists()
    assert cache.read_index(tmp_path)["item_id"].tolist() == ["a"]
    with pytest.raises(ValueError, match="item_id"):
        cache.item_path(tmp_path, "../escape")


def test_float16_overflow_is_an_error():
    with pytest.raises(OverflowError):
        cache._fp16(torch.tensor([1e6]), "resid")
