"""Exploratory E2 knockout and necessity helpers."""
from __future__ import annotations

import json

import e2_fixture as fx
import pandas as pd
import pytest
import torch
from typer.testing import CliRunner

from rc.cli import app
from rc.exp import e2_flow as flow
from rc.exp import e2_interchange as e2


class _Tok:
    chat_template = None

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids = [ord(ch) % 997 for ch in text]
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return out


def test_windows_cover_layers_in_steps_of_two():
    assert flow.knockout_windows(36) == list(range(0, 34, 2))
    assert flow.window_layers(0, 36) == [0, 1, 2, 3]
    assert flow.window_layers(32, 36) == [32, 33, 34, 35]


def test_token_sets_cover_update_read_note_and_value_literal():
    triad = fx.triad(0, "v*3", "dev")
    sets = flow.token_sets_for(_Tok(), triad, "P1b")
    assert sets["update"] and sets["read"] and sets["note"] and sets["value"]
    text = triad.recipient.program.text
    rendered_start = None
    # Value literal tokens correspond to characters of the start value.
    assert len(sets["value"]) >= len(str(triad.recipient.cell.start))
    assert text.endswith("\n")
    del rendered_start


def test_random_same_size_matches_length_and_avoids_forbidden():
    got = flow.random_same_size(40, 6, [1, 2, 3], seed=0)
    assert len(got) == 6
    assert set(got).isdisjoint({1, 2, 3})
    span = flow.random_span(40, 4, [0, 1, 2, 3], seed=1)
    assert len(span) == 4
    assert span == list(range(span[0], span[0] + 4))


def test_knockout_mask_blocks_query_to_keys_only():
    mask = torch.zeros((1, 1, 5, 5))
    edited = flow.apply_knockout_mask(mask, 4, [1, 2])
    assert edited[0, 0, 4, 1] < -1e3 or edited[0, 0, 4, 1] == torch.finfo(mask.dtype).min
    assert edited[0, 0, 4, 2] == edited[0, 0, 4, 1]
    assert edited[0, 0, 3, 1] == 0
    assert edited[0, 0, 4, 0] == 0


def test_kept_units_come_from_localize_rows(tmp_path):
    units = fx.dev_triads()[:4]
    rows = tmp_path / "rows"
    rows.mkdir()
    keep = [e2.make_unit_id(units[1].triad_id, units[1].operator), e2.make_unit_id(units[3].triad_id, units[3].operator)]
    for uid in keep:
        (rows / f"{uid}.parquet").write_bytes(b"")
    chosen = flow.select_kept_units(units, tmp_path)
    assert [e2.make_unit_id(t.triad_id, t.operator) for t in chosen] == keep


def test_kept_units_fall_back_to_recipient_filter(tmp_path):
    units = fx.dev_triads()[:3]
    excluded = e2.make_unit_id(units[0].triad_id, units[0].operator)
    (tmp_path / "recipient_filter.json").write_text(json.dumps({"excluded_unit_ids": [excluded]}))
    chosen = flow.select_kept_units(units, tmp_path)
    assert len(chosen) == 2
    assert all(e2.make_unit_id(t.triad_id, t.operator) != excluded for t in chosen)


def test_cell_summary_reports_effect_ci_and_counts():
    rows = pd.DataFrame({
        "family_id": [f"f{i % 6}" for i in range(12)],
        "token_set": ["update"] * 12,
        "window": [0] * 12,
        "seed": [0] * 12,
        "accuracy_drop": [1.0] * 6 + [0.0] * 6,
        "switch_stale": [0.0] * 12,
        "margin_change": [-0.5] * 12,
    })
    cells = flow.summarize_cells(rows, ["token_set", "window", "seed"], ["accuracy_drop", "switch_stale", "margin_change"])
    assert len(cells) == 1
    assert cells.iloc[0]["n_units"] == 12
    assert cells.iloc[0]["n_families"] == 6
    assert cells.iloc[0]["accuracy_drop"] == 0.5
    assert cells.iloc[0]["accuracy_drop_lo"] is not None


def test_dry_run_keeps_token_sets_and_reports_budget():
    lines = flow.format_dry_run(67, 36)
    text = "\n".join(lines)
    assert "update, read, note, value" in text
    assert "budget: 1.50" in text
    plan = flow.choose_grids(67, 36)
    assert plan["hours"] <= flow.BUDGET_HOURS or plan["over_budget"]
    res = CliRunner().invoke(app, [
        "e2", "knockout", "--config", "configs/campaigns/e2_dev_sweep.yaml",
        "--out", "store/runs/e2_knockout", "--dry-run",
    ])
    assert res.exit_code == 0, res.output
    assert "token sets kept" in res.output
    res2 = CliRunner().invoke(app, [
        "e2", "necessity", "--config", "configs/campaigns/e2_dev_sweep.yaml",
        "--out", "store/runs/e2_necessity", "--dry-run",
    ])
    assert res2.exit_code == 0, res2.output
    assert "chosen:" in res2.output


def test_cli_lists_knockout_and_necessity():
    res = CliRunner().invoke(app, ["e2", "--help"])
    assert res.exit_code == 0, res.output
    assert "knockout" in res.output and "necessity" in res.output


def test_rival_values_include_correct_and_stale():
    triad = fx.triad(1, "v*3", "dev")
    values = flow.rival_values(triad)
    assert "correct" in values and "stale_note" in values
    assert values["correct"] == values["none"]
    logp = {str(v): -1.0 for v in values.values()}
    logp[str(values["correct"])] = -0.2
    logp[str(values["stale_note"])] = -0.4
    margin = flow.margin_of(logp, values["correct"], values)
    assert margin == pytest.approx(0.2)


def test_dirty_gpu_manifest_is_refused(tmp_path, monkeypatch):
    from rc.common.manifest import DirtyTreeError, write_manifest

    monkeypatch.setattr("rc.common.manifest.git_dirty", lambda root=None: True)
    with pytest.raises(DirtyTreeError, match="dirty"):
        write_manifest(tmp_path / "gpu_run", {"device": "cuda", "seed": 0})


def test_unit_rows_are_written_atomically_and_resume_skips_them(tmp_path):
    units = fx.dev_triads()[:3]
    first = e2.make_unit_id(units[0].triad_id, units[0].operator)
    second = e2.make_unit_id(units[1].triad_id, units[1].operator)
    flow.write_unit_rows(tmp_path, first, [{"unit_id": first, "family_id": units[0].family_id, "margin": 1.0}])
    flow.write_unit_rows(tmp_path, second, [{"unit_id": second, "family_id": units[1].family_id, "margin": 2.0}])
    assert flow.unit_is_written(tmp_path, first)
    assert not flow.unit_is_written(tmp_path, e2.make_unit_id(units[2].triad_id, units[2].operator))
    assert not list((tmp_path / "units").glob("*.tmp"))
    assembled = flow.assemble_unit_rows(tmp_path, units)
    assert list(assembled["unit_id"]) == [first, second]
    # A crash leaves no readable unit file, so resume recomputes that unit.
    broken = flow.unit_rows_path(tmp_path, first)
    broken.write_bytes(b"not a parquet")
    assert not flow.unit_is_written(tmp_path, first)


def test_cli_lists_resume_on_knockout_and_necessity():
    for command in ("knockout", "necessity"):
        res = CliRunner().invoke(app, ["e2", command, "--help"])
        assert res.exit_code == 0, res.output
        assert "--resume" in res.output


def test_chosen_grid_keeps_every_token_set():
    plan = flow.choose_grids(67, 36)
    assert plan["token_sets"] == ["update", "read", "note", "value"]
    if plan["hours"] > flow.BUDGET_HOURS:
        assert plan["over_budget"]
        cheapest = min(plan["options"], key=lambda o: o["hours"])
        assert plan["hours"] == cheapest["hours"]
    full = flow.choose_grids(67, 36, full_grid=True)
    assert full["match_each_set"] is True
    assert full["random_control"] == "all"
