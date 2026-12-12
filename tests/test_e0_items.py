"""E0 single items and the stage-0 frontier export."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from rc.cli import app
from rc.exp import e0_competence as e0
from rc.gen.e0_items import (
    N_DEV,
    apply_grid_overrides,
    cell_counts,
    drop_reason,
    dry_run_report,
    generate_e0_items,
    make_plan,
    note_summary,
)
from rc.gen.factors import load_config
from rc.gen.frontier import (
    KEY_NAME,
    PROMPT_NAME,
    export_frontier,
    load_prompt_template,
    prompt_bodies,
    render_prompt,
)
from rc.gen.render import run_program
from rc.gen.schema import family_id_of
from rc.gen.splits import split_of_family

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "configs" / "campaigns" / "e0_round1.yaml"
PROMPT = ROOT / "prereg" / "prompt.yaml"
SHORT = ROOT / "configs" / "gen" / "tier1_short.yaml"
# Frozen before doses / distractors / line buckets became configurable. Default tier1 + seed 0.
DEFAULT_PLAN_SHA = "0ec1e063e9544dfc1dd8ad12a523c99be8151501e35754008da67030356ce7b6"
DEFAULT_ITEMS_SHA = "35066dc429523527f6dc40963d64ba2b3277d0c7247a08ee432297567637662b"


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory):
    out = tmp_path_factory.mktemp("e0items")
    return generate_e0_items(load_config(), out_dir=out, n=63, seed=0, split="dev", commit="test")


def test_plan_has_three_notes_thirty_families_and_balanced_cells():
    plan, _ = make_plan(load_config(), N_DEV, seed=0, split="dev")
    notes = note_summary(plan.slots)
    assert set(notes) == {"none", "stale_wrong", "stale_correct"}
    noted = notes["stale_wrong"] + notes["stale_correct"]
    assert noted > 0 and abs(notes["stale_correct"] / noted - 0.5) < 0.02
    assert len(plan.family_ids) >= 30 and len(set(plan.family_ids)) == len(plan.family_ids)
    assert all(split_of_family(fid) == "dev" for fid in plan.family_ids)
    counts = cell_counts(plan.slots)
    assert max(counts.values()) - min(counts.values()) <= 1
    assert {s.distractors for s in plan.slots} == {3, 5, 8}
    assert {s.alias_hops for s in plan.slots} == {1, 2, 3}
    assert {s.value_form for s in plan.slots} == {"computed", "written"}
    assert {s.dose for s in plan.slots if s.note == "none"} == {0}
    assert {s.dose for s in plan.slots if s.note != "none"} == {1, 2, 3}
    assert len({s.template_id for s in plan.slots}) == 7
    text = "\n".join(dry_run_report(load_config(), n=N_DEV, seed=0))
    assert "1200" in text and "Rs 0" in text and "no API" in text


def test_drop_reason_rejects_stale_equal_to_the_oracle():
    equal = {"none": 10, "stale_note": 10, "wrong_key": 4, "prior": 100}
    assert drop_reason("stale_wrong", equal) == "stale_equals_oracle"
    _, _, ok = e0.resolve_rivals(equal, "stale_wrong")
    assert not ok
    kept = {"none": 10, "stale_note": 10, "stale_plus_recipient_update": 18, "wrong_key": 4, "prior": 100}
    assert drop_reason("stale_correct", kept) is None
    _, _, ok = e0.resolve_rivals(kept, "stale_correct")
    assert ok
    crossed = {"none": 10, "stale_note": 3, "wrong_key": 3, "prior": 100}
    assert drop_reason("stale_wrong", crossed) is not None
    _, _, ok = e0.resolve_rivals(crossed, "stale_wrong")
    assert not ok


def test_generated_items_cover_notes_families_and_stale_answers(generated):
    records = e0.load_records(generated.files["items"])
    assert len(records) == 63
    assert len(generated.records) == 63
    notes = Counter(r.item.cell.note for r in records)
    assert set(notes) == {"none", "stale_wrong", "stale_correct"}
    families = {r.item.family_id for r in records}
    assert len(families) >= 30
    assert all(split_of_family(fid) == "dev" for fid in families)
    for row, record in zip(generated.records, records, strict=True):
        assert "role" not in row and "triad_id" not in row and "donors" not in row
        item = record.item
        assert item.family_id == family_id_of(item.cell)
        assert item.cell.distractors in {3, 5, 8} and item.cell.alias_hops in {1, 2, 3}
        if item.cell.note == "none":
            assert item.cell.dose == 0
        else:
            assert item.cell.dose in {1, 2, 3}
        answer = run_program(item.program.text)
        assert answer == item.program.answer == record.rivals["none"]
        if item.cell.note == "stale_wrong":
            assert record.rivals["stale_note"] != answer
        if item.cell.note == "stale_correct":
            assert record.rivals["stale_note"] == answer
    for row in generated.rejections:
        if row["reason"] == "stale_equals_oracle":
            assert row["stale"] == row["oracle"]


def test_round1_points_at_the_single_item_set():
    cfg = yaml.safe_load(CAMPAIGN.read_text(encoding="utf-8"))
    assert cfg["items"]["path"] == "store/e0_dev"
    text = CAMPAIGN.read_text(encoding="utf-8")
    assert "e0-items" in text and "triad recipients" in text


def test_refuses_the_held_out_split(tmp_path: Path):
    with pytest.raises(ValueError, match="sealed"):
        generate_e0_items(load_config(), out_dir=tmp_path, n=1, seed=0, split="test", commit="test")
    assert list(tmp_path.iterdir()) == []


def test_export_writes_50_prompts_and_50_keys(generated, tmp_path: Path):
    result = export_frontier(generated.files["items"], n=50, seed=0, out_dir=tmp_path, prompt_path=PROMPT)
    prompts = (tmp_path / PROMPT_NAME).read_text(encoding="utf-8")
    key_lines = [line for line in (tmp_path / KEY_NAME).read_text(encoding="utf-8").splitlines() if line.strip()]
    bodies = prompt_bodies(prompts)
    assert len(bodies) == 50 and len(key_lines) == 50
    assert prompts == result.prompts
    template = load_prompt_template(PROMPT)
    notes = set()
    templates = set()
    for number, ((index, item_id, body), key, row) in enumerate(zip(bodies, key_lines, result.rows, strict=True), start=1):
        item = row["item"]
        fields = key.split("\t")
        assert fields[0] == str(index) == str(number)
        assert fields[1] == item_id == item["item_id"]
        assert int(fields[2]) == item["program"]["answer"]
        assert body == render_prompt(template, item["program"]["text"])
        notes.add(item["cell"]["note"])
        templates.add(item["cell"]["template_id"])
    assert notes == {"none", "stale_wrong", "stale_correct"}
    assert len(templates) == 7
    assert "Rs 0" in "\n".join(result.report) and result.files["prompts"].is_file()
    # The answer key is a separate file: the prompt file has no answer-key rows.
    assert not any(line.startswith("1\t") for line in prompts.splitlines())


def test_export_refuses_triad_rows(tmp_path: Path, generated):
    triad = tmp_path / "triads.jsonl"
    row = dict(generated.records[0])
    row["role"] = "R"
    triad.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="triad"):
        export_frontier(triad, n=1, out_dir=tmp_path / "out")


def test_cli_dry_runs_print_zero_cost(generated):
    runner = CliRunner()
    items = runner.invoke(app, ["gen", "e0-items", "--dry-run", "--n", "1200"])
    assert items.exit_code == 0, items.output
    assert "Rs 0" in items.output and "1200" in items.output and "families" in items.output
    pairs = runner.invoke(app, ["gen", "e0-items", "--dry-run", "--n", "1200", "--pairs"])
    assert pairs.exit_code == 0, pairs.output
    assert "pairs" in pairs.output and "balance unchanged" in pairs.output
    frontier = runner.invoke(
        app, ["gen", "export-frontier", "--items", str(generated.files["items"]), "--n", "50", "--dry-run"]
    )
    assert frontier.exit_code == 0, frontier.output
    assert "Rs 0" in frontier.output and "no API" in frontier.output and "50" in frontier.output
    assert not (generated.files["items"].parent / PROMPT_NAME).exists()


def test_pairs_emit_none_twins_without_changing_balance(tmp_path: Path):
    result = generate_e0_items(
        load_config(), out_dir=tmp_path, n=21, seed=1, split="dev", commit="test", pairs=True,
    )
    assert "pairs" in result.files and result.files["pairs"].is_file()
    assert len(result.records) == 21
    notes = Counter(r["item"]["cell"]["note"] for r in result.records)
    # Main file balance unchanged (still has none / stale_wrong / stale_correct).
    assert set(notes) == {"none", "stale_wrong", "stale_correct"}
    from rc.gen.e0_items import read_item_rows

    pair_rows = read_item_rows(result.files["pairs"])
    stale = [r for r in pair_rows if r.get("pair_role") == "stale_wrong"]
    none = [r for r in pair_rows if r.get("pair_role") == "none"]
    assert len(stale) == notes["stale_wrong"]
    assert len(none) == len(stale)
    by_id = {r["pair_id"]: [] for r in pair_rows}
    for r in pair_rows:
        by_id[r["pair_id"]].append(r)
    for pid, group in by_id.items():
        assert len(group) == 2
        roles = {g["pair_role"] for g in group}
        assert roles == {"stale_wrong", "none"}
        stale_row = next(g for g in group if g["pair_role"] == "stale_wrong")
        none_row = next(g for g in group if g["pair_role"] == "none")
        sc, nc = stale_row["item"]["cell"], none_row["item"]["cell"]
        assert nc["note"] == "none" and nc["dose"] == 0 and nc["note_value"] is None
        for key in ("start", "inc", "target", "template_id", "value_form", "distractors", "alias_hops", "operator"):
            assert sc[key] == nc[key], key
        assert none_row["rivals"]["none"] == stale_row["rivals"]["none"]


def _item_fingerprint(records: list[dict]) -> str:
    rows = []
    for rec in records:
        rows.append({
            "item_id": rec["item"]["item_id"],
            "cell": rec["item"]["cell"],
            "text": rec["item"]["program"]["text"],
            "answer": rec["item"]["program"]["answer"],
            "rivals": rec["rivals"],
        })
    blob = json.dumps(rows, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def test_default_config_matches_fixed_seed(tmp_path: Path):
    """The configurable grid must not move the default tier1 items."""
    cfg = load_config()
    plan, _ = make_plan(cfg, N_DEV, seed=0, split="dev")
    plan_blob = json.dumps([s.key() for s in plan.slots], separators=(",", ":"))
    assert hashlib.sha256(plan_blob.encode()).hexdigest() == DEFAULT_PLAN_SHA
    result = generate_e0_items(cfg, out_dir=tmp_path, n=14, seed=0, split="dev", commit="baseline")
    assert _item_fingerprint(result.records) == DEFAULT_ITEMS_SHA
    assert {r["item"]["cell"]["distractors"] for r in result.records} <= {3, 5, 8}


def test_short_config_and_cli_restrict_dose_distractors_and_buckets(tmp_path: Path):
    short = load_config(SHORT)
    plan, _ = make_plan(short, n=63, seed=0, split="dev")
    assert {s.distractors for s in plan.slots} <= {0, 1, 2, 3}
    assert {(s.line_lo, s.line_hi) for s in plan.slots} == {(10, 15), (16, 22), (23, 30)}
    restricted = apply_grid_overrides(short, doses="1", distractors="0", line_buckets="10-15")
    result = generate_e0_items(restricted, out_dir=tmp_path, n=6, seed=1, split="dev", commit="test")
    assert len(result.records) == 6
    for rec in result.records:
        cell = rec["item"]["cell"]
        n_lines = len(rec["item"]["program"]["text"].splitlines())
        assert 10 <= n_lines <= 15
        assert cell["distractors"] == 0
        if cell["note"] == "none":
            assert cell["dose"] == 0
        else:
            assert cell["dose"] == 1
    report = "\n".join(dry_run_report(restricted, n=12, seed=0))
    assert "doses            1" in report
    assert "10-15" in report
    assert "0=" in report
    runner = CliRunner()
    cli = runner.invoke(
        app,
        ["gen", "e0-items", "--config", str(SHORT), "--doses", "1", "--distractors", "0,1",
         "--line-buckets", "10-15", "--dry-run", "--n", "12"],
    )
    assert cli.exit_code == 0, cli.output
    assert "10-15" in cli.output and "doses" in cli.output and "Rs 0" in cli.output


def test_round1_v2_pooled_cells_note_mix_and_family_keys():
    from rc.gen.e0_items import design_family_keys

    cfg = load_config(ROOT / "configs" / "gen" / "e0_round1_v2.yaml")
    keys = design_family_keys(cfg)
    assert len(keys) == 17
    assert ("R1.alias_chain_fn", 1, 1) in keys
    assert ("R3.nested_loop", 1, 1) not in keys  # d=1 only on 10-15; R3 cannot fit that bucket
    plan, _ = make_plan(cfg, n=3000, seed=101, split="dev")
    notes = note_summary(plan.slots)
    assert notes == {"stale_wrong": 2000, "none": 500, "stale_correct": 500}
    assert {s.value_form for s in plan.slots} == {"written"}
    assert {s.dose for s in plan.slots if s.note != "none"} == {1}
    cells = {(s.line_lo, s.line_hi, s.distractors) for s in plan.slots}
    assert cells <= {(10, 15, 0), (10, 15, 1), (23, 30, 0)}
    assert (23, 30, 1) not in cells
    assert len(plan.families) == 17
    gates = yaml.safe_load((ROOT / "prereg" / "gates_v2_proposed.yaml").read_text(encoding="utf-8"))
    assert gates["status"] == "proposed"
    assert gates["min_dev_families"] == 17
    assert [tuple(k) for k in gates["family_keys"]] == keys
    assert "3,000 dev items" in gates["gates"]["G0"]["description"]


def test_calib_fingerprints_reads_items_jsonl_zst(tmp_path):
    from rc.gen.e0_items import calib_fingerprints
    from rc.gen.splits import zstd_jsonl

    root = tmp_path / "calib_zst"
    (root / "run").mkdir(parents=True)
    rows = [
        {"item": {"item_id": "cal-zst-1", "program": {"text": "z = 3\nprint(z)\n"}}},
        {"item_id": "cal-zst-2", "program": {"text": "w = 4\nprint(w)\n"}},
    ]
    (root / "run" / "items.jsonl.zst").write_bytes(zstd_jsonl(rows))
    ids, texts, _seeds, n_items, problems = calib_fingerprints([root])
    assert problems == []
    assert n_items == 2
    assert ids == {"cal-zst-1", "cal-zst-2"}
    assert texts == {"z = 3\nprint(z)\n", "w = 4\nprint(w)\n"}

    mixed = tmp_path / "calib_mixed"
    (mixed / "plain").mkdir(parents=True)
    (mixed / "plain" / "items.jsonl").write_text(
        json.dumps({"item": {"item_id": "cal-plain", "program": {"text": "y = 2\nprint(y)\n"}}}) + "\n",
        encoding="utf-8",
    )
    (mixed / "packed").mkdir()
    (mixed / "packed" / "items.jsonl.zst").write_bytes(
        zstd_jsonl([{"item": {"item_id": "cal-packed", "program": {"text": "x = 1\nprint(x)\n"}}}])
    )
    ids, texts, _seeds, n_items, problems = calib_fingerprints([mixed])
    assert problems == []
    assert n_items == 2
    assert ids == {"cal-plain", "cal-packed"}


def test_assert_disjoint_from_calib_missing_overlap_and_pass(tmp_path, capsys):
    from rc.gen.e0_items import assert_disjoint_from_calib

    program = "x = 1\nprint(x)\n"
    records = [{"item": {"item_id": "fresh-1", "program": {"text": program}}}]

    missing = tmp_path / "missing_calib"
    with pytest.raises(FileNotFoundError, match="missing or hold no items.jsonl"):
        assert_disjoint_from_calib(records, seed=101, calib_roots=[missing])

    empty = tmp_path / "empty_calib"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="missing or hold no items.jsonl"):
        assert_disjoint_from_calib(records, seed=101, calib_roots=[empty])

    overlap = tmp_path / "overlap_calib"
    (overlap / "run").mkdir(parents=True)
    (overlap / "run" / "items.jsonl").write_text(
        json.dumps({"item": {"item_id": "cal-1", "program": {"text": program}}}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="program texts"):
        assert_disjoint_from_calib(records, seed=101, calib_roots=[overlap])

    ok = tmp_path / "ok_calib"
    (ok / "run").mkdir(parents=True)
    (ok / "run" / "items.jsonl").write_text(
        json.dumps({"item": {"item_id": "cal-2", "program": {"text": "y = 2\nprint(y)\n"}}}) + "\n",
        encoding="utf-8",
    )
    assert_disjoint_from_calib(records, seed=101, calib_roots=[ok])
    out = capsys.readouterr().out
    assert "checked against 1 calibration items, 0 overlapping ids, 0 overlapping program texts" in out
