"""Tensor-level proof that compact donor z is applied at absolute answer positions."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from rc.exp.phase1 import common as c
from rc.exp.phase1 import l1
from rc.exp.phase1.tiny import olmo3_tiny, write_pair_store
from rc.run.prompts import encode, render


def _units(tmp_path: Path, n_pairs: int = 1):
    from rc.exp import exec_status as mech
    from rc.exp import exec_status_repr as repr_mod

    store = tmp_path / "pairs"
    write_pair_store(store, n_pairs=n_pairs, tiers=("T2",))
    return repr_mod.units_from_records(mech.load_exec_records(store), set_name="v3")


def _capture_z_at(loaded, ids, layer: int, pos: int, head: int):
    store = {}

    def hook(mod, args):
        h = args[0]
        hd = c._head_dim(loaded)
        lo, hi = head * hd, (head + 1) * hd
        store["slice"] = h[0, pos, lo:hi].detach().cpu().clone()
        store["full"] = h.detach().cpu().clone()

    handle = loaded.attn(layer).o_proj.register_forward_pre_hook(hook)
    try:
        with torch.no_grad():
            loaded.model(input_ids=torch.tensor([ids], device=loaded.device), use_cache=False)
    finally:
        handle.remove()
    return store


def test_compact_z_nonzero_answer_position_applies(tmp_path: Path):
    donor = olmo3_tiny(n_layers=3, d_model=32, n_heads=4, seed=1)
    recip = olmo3_tiny(n_layers=3, d_model=32, n_heads=4, seed=2)
    units = _units(tmp_path)
    unit = units[0]
    text = render(recip.tok, unit.program.text, prompt_id=unit.prompt_id)
    ids = list(encode(recip.tok, text))
    answer = len(ids) - 1
    assert answer > 0
    layer, head = 1, 2
    cache = tmp_path / "cache"
    l1.cache_donor_activations(donor, [unit], cache, layers=[0], heads=[(layer, head)], recip_tok=recip.tok)
    blob = __import__("numpy").load(cache / f"{unit.item_id}.npz")
    compact = torch.as_tensor(blob[f"z_{layer}"])
    assert compact.ndim == 2 and compact.shape[0] == 1
    before = _capture_z_at(recip, ids, layer, answer, head)
    applied: list[dict] = []
    with c.freeze_heads_z(
        recip,
        [(layer, head)],
        {layer: compact},
        [answer],
        source_rows=[0],
        applied=applied,
    ):
        after = _capture_z_at(recip, ids, layer, answer, head)
    hd = c._head_dim(recip)
    lo, hi = head * hd, (head + 1) * hd
    torch.testing.assert_close(after["slice"], compact[0, lo:hi].cpu().to(after["slice"].dtype))
    # Untouched token 0 (not the answer) stays as in the unpatched forward for that head.
    # Compare against a fresh unpatched capture is already `before`; token 0 head slice:
    untouched_before = before["full"][0, 0, lo:hi]
    untouched_after = after["full"][0, 0, lo:hi]
    torch.testing.assert_close(untouched_after, untouched_before)
    assert applied
    assert applied[0]["target_pos"] == answer
    assert applied[0]["source_row"] == 0


def test_compact_z_without_source_rows_fails_closed(tmp_path: Path):
    donor = olmo3_tiny(n_layers=3, d_model=32, n_heads=4, seed=3)
    units = _units(tmp_path)
    unit = units[0]
    text = render(donor.tok, unit.program.text, prompt_id=unit.prompt_id)
    ids = list(encode(donor.tok, text))
    answer = len(ids) - 1
    assert answer > 0
    cache = tmp_path / "cache"
    l1.cache_donor_activations(donor, [unit], cache, layers=[], heads=[(0, 0)])
    blob = __import__("numpy").load(cache / f"{unit.item_id}.npz")
    compact = torch.as_tensor(blob["z_0"])
    with pytest.raises(c.HeadPatchError, match="source row|compact"):
        with c.freeze_heads_z(donor, [(0, 0)], {0: compact}, [answer]):
            with torch.no_grad():
                donor.model(input_ids=torch.tensor([ids], device=donor.device), use_cache=False)


def test_full_sequence_g1_style_still_indexes_absolute():
    loaded = olmo3_tiny(n_layers=2, d_model=32, n_heads=4, seed=4)
    ids = list(range(8))
    z = c.capture_attn_z(loaded, ids, [0])
    applied: list[dict] = []
    with c.freeze_heads_z(loaded, [(0, 1)], z, [5], applied=applied):
        with torch.no_grad():
            loaded.model(input_ids=torch.tensor([ids], device=loaded.device), use_cache=False)
    assert any(a["target_pos"] == 5 and a["source_row"] == 5 for a in applied)


def test_multi_layer_multi_head_compact(tmp_path: Path):
    dpo = olmo3_tiny(n_layers=4, d_model=32, n_heads=4, seed=5)
    final = olmo3_tiny(n_layers=4, d_model=32, n_heads=4, seed=6)
    units = _units(tmp_path, n_pairs=1)
    heads = [(0, 0), (0, 1), (2, 3)]
    cache = tmp_path / "c"
    l1.cache_donor_activations(dpo, units[:1], cache, layers=[0, 2], heads=heads, recip_tok=final.tok)
    donor_clean = {units[0].item_id: 0.0}
    rows = l1.patch_from_cache(
        final, units[:1], cache, layers=[], heads=heads, donor_clean=donor_clean, arm="fetch_heads_z"
    )
    assert len(rows) == 1
    resid = l1.patch_from_cache(
        final, units[:1], cache, layers=[0, 2], heads=[], donor_clean=donor_clean, arm="assign_resid"
    )
    assert len(resid) == 2


def test_missing_head_fails():
    loaded = olmo3_tiny(n_layers=2, d_model=32, n_heads=4, seed=7)
    z = c.capture_attn_z(loaded, list(range(6)), [0])
    with pytest.raises(c.HeadPatchError, match="outside n_heads"):
        with c.freeze_heads_z(loaded, [(0, 99)], z, [1]):
            pass
