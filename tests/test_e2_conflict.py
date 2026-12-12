"""Conflict-mechanism E2 selection, knockout, head knockout, interchange and CPU smoke."""
from __future__ import annotations

import json

import pandas as pd
import pytest
import torch
from typer.testing import CliRunner

from rc.cli import app
from rc.exp import e2_conflict as cf
from rc.run import hooks, model


class _Tok:
    chat_template = None

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids = [ord(ch) % 997 for ch in text]
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return out


def _write_e0(tmp_path):
    prog = cf.smoke_program()
    results = []
    items = []
    specs = [
        ("a1", "fam-a", "correct", 12, 9),
        ("a2", "fam-b", "justified_update", 14, 9),
        ("a3", "fam-c", "stale_note", 12, 9),
        ("a4", "fam-d", "other_integer", 18, 6),
        ("a5", "fam-e", "wrong_key", 21, 9),
        ("a6", "fam-f", "stale_plus_recipient_update", 15, 9),
    ]
    for item_id, fam, outcome, answer, stale in specs:
        note = "stale_wrong" if outcome.startswith("stale") else ("none" if outcome in {"correct", "justified_update"} else "stale_wrong")
        if outcome == "stale_plus_recipient_update" and answer == stale:
            note = "stale_correct"
        results.append({
            "item_id": item_id,
            "family_id": fam,
            "outcome": outcome,
            "answer": answer,
            "note": note,
            "pair_role": note,
            "rivals": {"none": answer, "stale_note": stale, "wrong_key": 21, "prior": 100},
        })
        items.append({
            "item": {
                "item_id": item_id,
                "family_id": fam,
                "cell": {"keys": ["A", "B", "C"], "target": "B", "start": 4, "family": "R1", "template_id": "t", "operator": "v*3", "dose": 1, "note": note},
                "program": {
                    "text": prog.text,
                    "lines": prog.lines,
                    "query_expr": prog.query_expr,
                    "answer": answer,
                },
            },
            "v3": {
                "claim_lines": ['# NOTE (cached earlier): inv["A"] is 3'],
                "note": note,
                "provenance": "comment",
            },
            "rivals": {"none": answer, "stale_note": stale},
            "pair_role": note,
        })
    results_path = tmp_path / "results.jsonl"
    items_path = tmp_path / "items.jsonl"
    results_path.write_text("".join(json.dumps(r) + "\n" for r in results), encoding="utf-8")
    items_path.write_text("".join(json.dumps(r) + "\n" for r in items), encoding="utf-8")
    return results_path, items_path


def test_behaviour_selection_splits_correct_persist_and_other(tmp_path):
    results_path, items_path = _write_e0(tmp_path)
    correct = cf.select_by_behaviour(results_path, items_path, "correct")
    persist = cf.select_by_behaviour(results_path, items_path, "PERSIST")
    other = cf.select_by_behaviour(results_path, items_path, "other_wrong")
    assert {item.item_id for item in correct} == {"a1", "a2"}
    assert {item.item_id for item in persist} == {"a3", "a6"}
    assert {item.item_id for item in other} == {"a4", "a5"}
    assert all(item.behaviour == "persist" for item in persist)
    limited = cf.select_by_behaviour(results_path, items_path, "all", limit=2)
    assert [item.item_id for item in limited] == ["a1", "a2"]


def test_windows_are_configurable_and_clipped():
    windows = cf.parse_windows("16-19,20-23,22", n_layers=36)
    assert windows[0] == [16, 17, 18, 19]
    assert windows[1] == [20, 21, 22, 23]
    assert windows[2] == [22]
    assert cf.parse_layers("16-27") == list(range(16, 28))
    clipped = cf.parse_windows("4-8", n_layers=6)
    assert clipped == [[4, 5]]


def test_line_roles_cover_note_update_read_init_and_wrong_key():
    item = cf.smoke_items()[0]
    tok = _Tok()
    roles = {role: cf.role_tokens(tok, item, role, "P1b") for role in cf.LINE_ROLES}
    assert all(roles[role] for role in cf.LINE_ROLES)
    assert roles["note"] != roles["read"]
    assert roles["update"] != roles["init"]
    assert cf.wrong_key_line(item) == item.program.lines["update"]
    assert roles["wrong_key"] == roles["update"]


def test_head_mask_blocks_one_head_only():
    mask = torch.zeros((1, 1, 5, 5))
    edited = cf.apply_head_knockout_mask(mask, [4], [1, 2], head=1, n_heads=4)
    assert edited.shape[1] == 4
    floor = torch.finfo(mask.dtype).min
    assert edited[0, 1, 4, 1] == floor
    assert edited[0, 1, 4, 2] == floor
    assert edited[0, 0, 4, 1] == 0
    assert edited[0, 1, 3, 1] == 0
    assert edited[0, 1, 4, 0] == 0


def test_graded_scores_cover_digits_and_log_odds():
    got = cf.graded_scores(19, 17, 42, logp_donor=-0.4, logp_recipient=-1.1)
    assert got["exact_match"] == 0.0
    assert got["exact_recipient"] == 0.0
    assert got["first_digit_transfer"] == 1.0
    assert got["digit_count_transfer"] == 1.0
    assert got["log_odds_donor_vs_recipient"] == pytest.approx(0.7)
    exact = cf.graded_scores(17, 17, 42, logp_donor=-0.2, logp_recipient=-2.0)
    assert exact["exact_match"] == 1.0


def test_metrics_include_probabilities_flips_and_margin():
    item = next(it for it in cf.smoke_items() if it.behaviour == "persist")
    clean = cf.mock_score(item, blocked=False, prefer_stale=True)
    flipped = cf.mock_score(item, blocked=True, prefer_stale=False, gen=item.answer)
    metrics = cf.score_metrics(
        flipped, answer=item.answer, stale=item.stale, donor_answer=item.stale, clean=clean
    )
    assert 0.0 <= metrics["p_correct"] <= 1.0
    assert 0.0 <= metrics["p_stale"] <= 1.0
    assert metrics["flip_stale_to_correct"] == 1.0
    assert metrics["flip_correct_to_stale"] == 0.0
    assert metrics["margin"] == pytest.approx(clean["logp"][str(item.answer)] - clean["logp"][str(item.stale)])
    back = cf.mock_score(item, blocked=True, prefer_stale=True)
    clean_correct = cf.mock_score(item, blocked=False, prefer_stale=False, gen=item.answer)
    reverse = cf.score_metrics(
        back, answer=item.answer, stale=item.stale, donor_answer=item.stale, clean=clean_correct
    )
    assert reverse["flip_correct_to_stale"] == 1.0


def test_family_summary_reports_bootstrap_intervals():
    rows = pd.DataFrame({
        "family_id": [f"f{i % 6}" for i in range(12)],
        "behaviour": ["persist"] * 12,
        "role": ["read"] * 12,
        "window": ["20-23"] * 12,
        "p_correct": [0.2] * 12,
        "p_stale": [0.7] * 12,
        "flip_stale_to_correct": [1.0] * 4 + [0.0] * 8,
        "flip_correct_to_stale": [0.0] * 12,
        "margin": [0.5] * 12,
        "exact_match": [0.0] * 12,
        "exact_recipient": [1.0] * 12,
        "first_digit_transfer": [1.0] * 12,
        "digit_count_transfer": [1.0] * 12,
        "log_odds_donor_vs_recipient": [-0.3] * 12,
    })
    cells = cf.summarize_family(rows, ["behaviour", "role", "window"])
    assert len(cells) == 1
    assert cells.iloc[0]["n_families"] == 6
    assert cells.iloc[0]["flip_stale_to_correct_count"] == 4
    assert cells.iloc[0]["p_correct"] == pytest.approx(0.2)
    assert cells.iloc[0]["p_correct_lo"] is not None
    assert cells.iloc[0]["margin_hi"] is not None


def test_cpu_smoke_mocked_forward_covers_roles_heads_and_interchange(tmp_path):
    result = cf.run_smoke(tmp_path)
    assert result["n_selected"] == 5
    assert result["knockout_rows"] > 0
    assert result["head_rows"] == 5 * 4 * 4
    assert len(result["head_table"]) == 16
    assert result["interchange_rows"] == 5 * 2 * 2
    assert all(result["roles_with_tokens"][role] > 0 for role in cf.LINE_ROLES)
    assert (tmp_path / "smoke_head_table.csv").is_file()
    plan = "\n".join(result["plan"])
    assert "conflict-knockout" in plan and "conflict-heads" in plan and "conflict-interchange" in plan
    cells = pd.read_json(tmp_path / "smoke_knockout_cells.jsonl", lines=True)
    assert "p_correct_lo" in cells.columns
    assert "first_digit_transfer" in cells.columns


def test_plan_prints_gpu_commands_and_a100_estimates():
    lines = cf.format_plan()
    text = "\n".join(lines)
    assert "--behaviour persist" in text
    assert "--layers 19-24" in text
    assert "--max-items 120" in text
    assert "--layers 22,22-24 --answer-span" in text
    assert text.count("estimated A100 runtime:") == 3
    est = cf.plan_estimates()
    assert est["knockout_hours"] > 0
    assert est["head_hours"] > est["knockout_hours"]
    assert est["interchange_hours"] > 0
    res = CliRunner().invoke(app, ["e2", "conflict-plan"])
    assert res.exit_code == 0, res.output
    assert "PERSIST-item knockout" in res.output
    assert "store/runs/e2_conflict_persist_knockout" in res.output


def test_cli_lists_conflict_commands_and_runs_smoke(tmp_path):
    res = CliRunner().invoke(app, ["e2", "--help"])
    assert res.exit_code == 0, res.output
    for name in ("conflict-plan", "conflict-smoke", "conflict-select", "conflict-knockout", "conflict-heads", "conflict-interchange"):
        assert name in res.output
    smoke = CliRunner().invoke(app, ["e2", "conflict-smoke", "--out", str(tmp_path / "smoke")])
    assert smoke.exit_code == 0, smoke.output
    assert "smoke selected" in smoke.output
    assert "estimated A100 runtime" in smoke.output


def test_select_cli_prints_behaviour_counts(tmp_path):
    results_path, items_path = _write_e0(tmp_path)
    res = CliRunner().invoke(app, [
        "e2", "conflict-select",
        "--e0-results", str(results_path),
        "--items", str(items_path),
        "--behaviour", "persist",
    ])
    assert res.exit_code == 0, res.output
    assert "selected 2 items" in res.output


def test_max_items_samples_and_prints_the_estimate(tmp_path):
    results_path, items_path = _write_e0(tmp_path)
    res = CliRunner().invoke(app, [
        "e2", "conflict-knockout",
        "--config", "configs/campaigns/e2_conflict.yaml",
        "--out", str(tmp_path / "dry"),
        "--e0-results", str(results_path),
        "--items", str(items_path),
        "--behaviour", "persist",
        "--max-items", "1",
        "--dry-run",
    ])
    assert res.exit_code == 0, res.output
    assert "selected 1 items" in res.output
    assert "estimate:" in res.output
    first = cf.sample_items(["a", "b", "c", "d"], 2, 0)
    second = cf.sample_items(["a", "b", "c", "d"], 2, 0)
    assert first == second and len(first) == 2


def test_v3_results_and_directory_items_are_accepted(tmp_path):
    results_path, items_path = _write_e0(tmp_path)
    rows = [json.loads(line) for line in items_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        row["v3"] = {"queried_updated": True, "note_position": "before_update", "provenance": "comment", "note": "stale_wrong"}
        row["pair_id"] = row["item"]["item_id"]
        row["pair_role"] = "stale_wrong"
    folder = tmp_path / "v3"
    folder.mkdir()
    (folder / "items.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    loaded = cf.load_items(folder)
    assert set(loaded) == {row["item"]["item_id"] for row in rows}
    chosen = cf.select_by_behaviour(results_path, folder, behaviour="persist")
    assert len(chosen) == 2
    res = CliRunner().invoke(app, [
        "e2", "conflict-heads",
        "--config", "configs/campaigns/e2_conflict.yaml",
        "--out", str(tmp_path / "heads"),
        "--e0-results", str(results_path),
        "--items", str(folder),
        "--behaviour", "persist",
        "--dry-run",
    ])
    assert res.exit_code == 0, res.output
    assert "selected 2 items" in res.output
    assert "estimate:" in res.output


def test_dry_run_knockout_prints_plan_without_loading_a_model(tmp_path):
    results_path, items_path = _write_e0(tmp_path)
    res = CliRunner().invoke(app, [
        "e2", "conflict-knockout",
        "--config", "configs/campaigns/e2_conflict.yaml",
        "--out", str(tmp_path / "dry"),
        "--e0-results", str(results_path),
        "--items", str(items_path),
        "--behaviour", "persist",
        "--dry-run",
    ])
    assert res.exit_code == 0, res.output
    assert "selected 2 items" in res.output
    assert "conflict-heads" in res.output


def test_pythia_cpu_smoke_runs_knockout_heads_and_interchange():
    try:
        loaded = model.load("pythia-70m-deduped", local_files_only=True)
    except OSError as exc:
        pytest.skip(f"pythia-70m-deduped not in the local Hugging Face cache: {exc}")
    result = cf.run_tiny_model(loaded, max_new_tokens=2)
    assert result["knockout_rows"]
    assert result["head_rows"]
    assert len(result["head_table"]) == loaded.n_heads
    assert result["interchange_rows"]
    sample = result["interchange_rows"][0]
    for key in ("exact_match", "first_digit_transfer", "digit_count_transfer", "log_odds_donor_vs_recipient"):
        assert key in sample
    modes = {row["mode"] for row in result["interchange_rows"]}
    assert modes == {"answer", "span"}
    layers = {row["layers"] for row in result["interchange_rows"]}
    assert "0" in layers
    assert any("-" in name for name in layers)
    hooks.assert_no_hooks(loaded.model)
