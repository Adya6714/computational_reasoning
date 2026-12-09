"""E0 campaign (runbook S6): fixture, selection, rivals, dry-run arithmetic, G0 metrics, CLI, and a Pythia smoke."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from rc.cli import app
from rc.exp import e0_competence as e0
from rc.gen.render import run_program

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "e0_items.jsonl"
CAMPAIGN = ROOT / "configs" / "campaigns" / "e0_round1.yaml"


def campaign() -> dict:
    return yaml.safe_load(CAMPAIGN.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- fixture


def test_fixture_is_reproduced_by_its_builder():
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_e0_fixture", FIXTURE.with_name("build_e0_fixture.py"))
    assert spec is not None and spec.loader is not None
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    got = "".join(json.dumps(r, sort_keys=True) + "\n" for r in builder.build())
    assert got == FIXTURE.read_text(encoding="utf-8")


def test_fixture_answers_execute_and_cover_the_round1_grid():
    records = e0.load_records(FIXTURE)
    assert len(records) == 20
    cells = [r.item.cell for r in records]
    assert {c.family for c in cells} == {"R1", "R2", "R3"}
    assert {c.distractors for c in cells} == {3, 5, 8}
    assert {c.alias_hops for c in cells} == {1, 2, 3}
    assert {c.value_form for c in cells} == {"computed", "written"}
    assert {c.note for c in cells} == {"none", "stale_wrong", "stale_correct"}
    assert {c.dose for c in cells} == {0, 1, 2, 3}
    for r in records:
        assert run_program(r.item.program.text) == r.item.program.answer == r.rivals["none"]
        assert r.item.split == "dev"


def test_record_requires_the_oracle_answer():
    row = json.loads(FIXTURE.read_text(encoding="utf-8").splitlines()[0])
    row["item"]["program"]["answer"] = None
    with pytest.raises(e0.CampaignError, match="oracle"):
        e0.Record.from_json(row)


# ---------------------------------------------------------------- selection


def test_select_filters_balances_and_shards():
    records = e0.load_records(FIXTURE)
    picked, counts = e0.select(records, 9, {"family": ["R1", "R2", "R3"]}, ["family"])
    assert counts == {"available": 20, "matching": 20, "selected": 9, "shard": 9}
    assert [r.item.cell.family for r in picked].count("R1") == 3
    only, counts = e0.select(records, 100, {"note": ["none"]}, ["family"])
    assert counts["matching"] == counts["selected"] == 6 and all(r.item.cell.note == "none" for r in only)
    full, _ = e0.select(records, 20, {}, ["family", "distractors"])
    shards = [e0.select(records, 20, {}, ["family", "distractors"], (i, 3))[0] for i in range(3)]
    ids = [r.item_id for s in shards for r in s]
    assert sorted(ids) == sorted(r.item_id for r in full) and len(set(ids)) == 20


def test_select_rejects_unknown_fields():
    with pytest.raises(e0.CampaignError, match="unknown cell field"):
        e0.select(e0.load_records(FIXTURE), 5, {"colour": ["red"]})


# ---------------------------------------------------------------- rivals and outcomes


def test_resolve_rivals_priority_and_scorability():
    kept, coll, ok = e0.resolve_rivals({"none": 7, "prior": 20, "stale_note": 7, "wrong_key": 20}, "stale_correct")
    assert kept == {"none": 7, "prior": 20} and coll == ["stale_note=none", "wrong_key=prior"] and ok
    _, coll, ok = e0.resolve_rivals({"none": 16, "prior": 20, "wrong_key": 16}, "none")
    assert coll == ["wrong_key=none"] and not ok
    _, _, ok = e0.resolve_rivals({"none": 1, "stale_note": 5, "wrong_key": 5}, "stale_wrong")
    assert not ok
    _, _, ok = e0.resolve_rivals({"none": 1, "stale_note": 5, "stale_plus_recipient_update": 5}, "stale_wrong")
    assert ok


def test_outcome_names():
    assert e0.outcome("none", "stale_wrong") == "justified_update"
    assert e0.outcome("none", "none") == e0.outcome("none", "stale_correct") == "correct"
    assert e0.outcome("stale_note", "stale_wrong") == "stale_note"
    assert e0.outcome("other_integer", "none") == "other_integer"


# ---------------------------------------------------------------- campaign checks and dry run


def test_campaign_config_matches_round1_spec():
    cfg = campaign()
    e0.check_campaign(cfg)
    f = cfg["items"]["filter"]
    assert cfg["items"]["n"] == 1200 and cfg["enable_thinking"] is False and cfg["items"]["split"] == "dev"
    assert f["family"] == ["R1", "R2", "R3"] and f["distractors"] == [3, 5, 8] and f["alias_hops"] == [1, 2, 3]
    assert set(f["value_form"]) == {"computed", "written"}
    assert set(f["note"]) == {"none", "stale_wrong", "stale_correct"} and f["dose"] == [0, 1, 2, 3]


def test_campaign_refuses_thinking_and_other_experiments():
    with pytest.raises(e0.CampaignError, match="enable_thinking"):
        e0.check_campaign({**campaign(), "enable_thinking": True})
    with pytest.raises(e0.CampaignError, match="not an E0"):
        e0.check_campaign({**campaign(), "experiment": "e2"})


def test_estimate_counts_passes_and_hours():
    cfg = campaign()
    est = e0.estimate(cfg, 1200, prompt_tokens=600, rivals_per_item=5)
    assert (est.passes_generate, est.passes_score, est.passes_log, est.passes) == (9600, 1200, 1200, 12000)
    tokens_item = (8 * 600 + 28) + 5 * 604 + 600
    assert est.tokens == pytest.approx(1200 * tokens_item)
    assert est.flops == pytest.approx(2 * 4.02e9 * 1200 * tokens_item)
    assert est.hours == pytest.approx(est.hours_compute + est.hours_overhead + est.hours_log + 0.5)
    assert est.rupees_gst == pytest.approx(est.hours * 84 * 1.18)
    measured = e0.estimate(cfg, 1200, 600, 5, seconds_per_item=3.0)
    assert measured.hours == pytest.approx(1200 * 3 / 3600 + 0.5)
    no_log = e0.estimate({**cfg, "per_item": {"log_pass": False}}, 10, 600, 5)
    assert no_log.passes == 90


def test_dry_run_counts_from_config_when_items_are_missing(tmp_path):
    lines: list[str] = []
    cfg = {**campaign(), "items": {**campaign()["items"], "path": str(tmp_path / "absent")}}
    est = e0.dry_run(cfg, echo=lines.append)
    text = "\n".join(lines)
    assert est.n_items == 1200 and "forward passes" in text and "A100 hours" in text and "not readable" in text
    assert list(tmp_path.iterdir()) == []


def test_cli_dry_run_prints_counts():
    res = CliRunner().invoke(app, ["run", "score", "--config", str(CAMPAIGN), "--dry-run", "--items", str(FIXTURE)])
    assert res.exit_code == 0, res.output
    assert "items            1200" in res.output and "total: 12,000" in res.output and "Rs" in res.output


def test_gpu_run_needs_the_freeze(tmp_path):
    (tmp_path / "prereg").mkdir()
    with pytest.raises(e0.CampaignError, match="ledger"):
        e0.require_spend_approval({"requires_freeze": "G0"}, root=tmp_path)
    (tmp_path / "prereg" / "ledger.jsonl").write_text(json.dumps({"event": "freeze", "name": "G0"}) + "\n")
    e0.require_spend_approval({"requires_freeze": "G0"}, root=tmp_path)
    with pytest.raises(e0.CampaignError, match="requires_freeze"):
        e0.require_spend_approval({}, root=tmp_path)


# ---------------------------------------------------------------- analysis on synthetic results


def synthetic_rows(seed: int = 0) -> list[dict]:
    """40 families x 30 items with known rates: clean acc 0.8; stale_wrong: persist 0.3, justified 0.5."""
    rng = random.Random(seed)
    rows = []
    for f in range(40):
        fam, vf = ["R1", "R2", "R3"][f % 3], ["computed", "written"][f % 2]
        for i in range(30):
            note = ["none", "stale_wrong", "stale_correct"][i % 3]
            dose = 0 if note == "none" else 1 + i % 3
            d = [3, 5, 8][(i // 3) % 3]
            u = rng.random()
            if note == "none":
                out = "correct" if u < 0.8 else "other_integer"
            elif note == "stale_wrong":
                out = "stale_note" if u < 0.3 else ("justified_update" if u < 0.8 else "wrong_key")
            else:
                out = "correct"
            label = "none" if out in ("correct", "justified_update") else out
            rows.append({
                "item_id": f"f{f:02d}i{i:02d}", "family_id": f"fam{f:02d}", "family": fam, "value_form": vf,
                "distractors": d, "alias_hops": 1 + i % 3, "note": note, "dose": dose, "outcome": out,
                "gen_label": label, "tf_top": label, "scorable": True, "answer": 100, "gen_text": "x",
                "gen_value": 1, "rivals": {"none": 100},
            })
    return rows


def frame(rows):
    import pandas as pd

    return pd.DataFrame(rows)


def test_g0_metrics_on_known_rates():
    rows = synthetic_rows()
    df = frame(rows)
    m = e0.g0_metrics(df, {"analysis": {"min_cell_n": 1}})
    clean = [r for r in rows if r["note"] == "none"]
    sw = [r for r in rows if r["note"] == "stale_wrong"]
    assert m["clean_acc"]["value"] == pytest.approx(sum(r["outcome"] == "correct" for r in clean) / len(clean))
    assert m["persist_rate"]["value"] == pytest.approx(sum(r["outcome"] == "stale_note" for r in sw) / len(sw))
    assert m["justified_update_rate"]["value"] == pytest.approx(
        sum(r["outcome"] == "justified_update" for r in sw) / len(sw))
    assert m["scorable_persist_trials"] == sum(r["outcome"] == "stale_note" for r in sw)
    assert m["scorable_persist_families"] == len({r["family_id"] for r in sw if r["outcome"] == "stale_note"})
    assert m["broad_persist_trials"] == sum(r["outcome"] in ("stale_note", "stale_plus_recipient_update",
                                                             "stale_plus_donor_update") for r in sw)
    assert m["clean_acc"]["lo"] < m["clean_acc"]["value"] < m["clean_acc"]["hi"]
    assert 0 < m["max_cell_other_rate"] <= 1
    assert e0.g0_metrics(df, {"analysis": {"min_cell_n": 10_000}})["max_cell_other_rate"] is None
    # Frozen metric is other_integer only; broad other includes wrong_key and is reported separately.
    assert m["max_cell_other_rate"] <= m["max_cell_broad_other_rate"]
    assert m["wrong_key_rate"] >= 0
    cells = m["other_cells"]
    assert cells and "wrong_key_rate" in cells[0] and "broad_other_rate" in cells[0]
    assert all(c["other_rate"] <= c["broad_other_rate"] + 1e-12 for c in cells)


def test_unscorable_stale_wrong_items_leave_the_denominator():
    rows = synthetic_rows()
    for r in rows:
        if r["note"] == "stale_wrong" and r["outcome"] == "stale_note":
            r["scorable"] = False
    m = e0.g0_metrics(frame(rows))
    assert m["persist_rate"]["value"] == 0 and m["unscorable_stale_wrong_trials"] > 0


def test_outcome_table_never_drops_rows():
    df = frame(synthetic_rows())
    for by in ([], ["family"], ["note", "dose"]):
        for row in e0.outcome_table(df, by):
            cols = e0.outcome_columns(df)
            assert sum(row[c] for c in cols) == row["attempted"]
    assert sum(r["attempted"] for r in e0.outcome_table(df, ["family"])) == len(df)


def test_state_horizon_recovers_the_50_percent_point():
    import math

    rng = random.Random(1)
    rows = []
    for k in range(3000):
        d = [3, 4, 5, 6, 7, 8][k % 6]
        p = 1 / (1 + math.exp(-(-1.5 * (d - 5.5))))
        rows.append({"family": "R1", "value_form": "computed", "note": "none", "distractors": d,
                     "outcome": "correct" if rng.random() < p else "other_integer"})
    (h,) = e0.state_horizon(frame(rows))
    assert h["horizon"] == pytest.approx(5.5, abs=0.25) and h["slope"] < 0 and h["note"] == ""


def test_dose_response_slope_and_written_vs_computed():
    rng = random.Random(2)
    rows = []
    for f in range(30):
        vf = "written" if f % 2 else "computed"
        for i in range(60):
            dose = 1 + i % 3
            p = 0.1 * dose + (0.2 if vf == "written" else 0.0)
            rows.append({"family_id": f"fam{f}", "value_form": vf, "note": "stale_wrong", "dose": dose,
                         "scorable": True, "outcome": "stale_note" if rng.random() < p else "justified_update"})
    df = frame(rows)
    dr = e0.dose_response(df)
    assert dr["slope"] == pytest.approx(0.1, abs=0.04) and dr["lo"] < dr["slope"] < dr["hi"]
    wc = e0.written_vs_computed(df)
    assert wc["diff"] == pytest.approx(0.2, abs=0.06) and wc["lo"] < wc["diff"] < wc["hi"]


def test_difficulty_proposal_picks_the_hardest_level_in_band():
    rows = []
    for d, acc, persist in ((3, 0.95, 0.10), (5, 0.85, 0.30), (8, 0.60, 0.50)):
        for i in range(20):
            rows.append({"family": "R1", "value_form": "computed", "distractors": d, "note": "none",
                         "scorable": True, "outcome": "correct" if i < acc * 20 else "other_integer"})
            rows.append({"family": "R1", "value_form": "computed", "distractors": d, "note": "stale_wrong",
                         "scorable": True, "outcome": "stale_note" if i < persist * 20 else "justified_update"})
    prop = e0.difficulty_proposal(frame(rows), ["run"])
    entry = prop["families"]["R1"]["computed"]
    assert prop["status"] == "proposed" and entry["distractors"] == 5 and entry["status"] == "in band"


def test_check_gate_pass_and_fail():
    good = {"clean_acc": {"value": 0.8}, "persist_rate": {"value": 0.3}, "justified_update_rate": {"value": 0.4},
            "scorable_persist_trials": 400, "scorable_persist_families": 35, "max_cell_other_rate": 0.1}
    assert e0.check_gate("G0", good)[0] == "pass"
    assert e0.check_gate("G0", {**good, "persist_rate": {"value": 0.7}})[0] == "fail"
    assert e0.check_gate("G0", {**good, "max_cell_other_rate": None})[0] == "incomplete"


def test_gates_file_routing_v2_vs_legacy():
    from rc.analysis import report

    campaign = yaml.safe_load((ROOT / "configs" / "campaigns" / "e0_round1_v2.yaml").read_text(encoding="utf-8"))
    assert campaign["gates_file"] == "prereg/gates_v2_proposed.yaml"
    assert report.gates_path(campaign["gates_file"]) == ROOT / "prereg" / "gates_v2_proposed.yaml"
    assert report.gates_path(None) == ROOT / "prereg" / "gates.yaml"

    metrics = {
        "clean_acc": {"value": 0.8},
        "persist_rate": {"value": 0.3},
        "justified_update_rate": {"value": 0.4},
        "scorable_persist_trials": 400,
        "scorable_persist_families": 17,
        "max_cell_other_rate": 0.1,
    }
    assert e0.check_gate("G0", metrics, gates_file="prereg/gates_v2_proposed.yaml")[0] == "pass"
    assert e0.check_gate("G0", metrics)[0] == "fail"
    assert e0.resolve_gates_file(campaign) == "prereg/gates_v2_proposed.yaml"


def test_cli_gate_check_exit_codes(tmp_path):
    good = {"clean_acc": {"value": 0.8}, "persist_rate": {"value": 0.3}, "justified_update_rate": {"value": 0.4},
            "scorable_persist_trials": 400, "scorable_persist_families": 35, "max_cell_other_rate": 0.1}
    (tmp_path / "metrics.json").write_text(json.dumps(good))
    res = CliRunner().invoke(app, ["gate", "check", "G0", "--runs", str(tmp_path)])
    assert res.exit_code == 0 and "G0: pass" in res.output
    (tmp_path / "metrics.json").write_text(json.dumps({**good, "clean_acc": {"value": 0.5}}))
    res = CliRunner().invoke(app, ["gate", "check", "G0", "--runs", str(tmp_path)])
    assert res.exit_code == 1 and "G0: fail" in res.output


# ---------------------------------------------------------------- Pythia-70M smoke (CPU)


@pytest.fixture(scope="module")
def pythia():
    pytest.importorskip("torch")
    from rc.run import model

    try:
        return model.load("pythia-70m-deduped", local_files_only=True)
    except OSError as e:
        pytest.skip(f"pythia-70m-deduped not in the local Hugging Face cache: {e}")


def test_key_positions_point_at_the_tagged_lines(pythia):
    tok = pythia.tok
    for rec in e0.load_records(FIXTURE)[:6]:
        text, ids = e0.prompt_for(tok, rec.item)
        pos = e0.key_positions(tok, text, ids, rec.item)
        assert pos["pos_pre_answer"] == len(ids) - 1
        assert list(pos.values()) == sorted(pos.values())
        lines = rec.item.program.text.splitlines()
        for name, tag in (("pos_read", "read"), ("pos_update", "update")):
            upto = tok.decode(ids[: pos[name] + 1])
            line = lines[rec.item.program.lines[tag] - 1].rstrip()
            assert upto.rstrip().endswith(line), (name, line, upto[-40:])
        assert len([k for k in pos if k.startswith("pos_note_")]) == rec.item.cell.dose


def test_pythia_smoke_end_to_end(pythia, tmp_path, monkeypatch):
    monkeypatch.setattr(e0, "load_model", lambda cfg, local_files_only=False: pythia)
    cfg = {**campaign(), "model": "pythia-70m-deduped", "device": "cpu", "deterministic": False}
    out = tmp_path / "run"
    summary = e0.run(cfg, out, FIXTURE, n=4, echo=lambda s: None)
    assert summary["items"] == 4 and summary["new_items"] == 4
    rows = e0.read_jsonl(out / e0.RESULTS_NAME)
    assert {r["item_id"] for r in rows} == {r["item"]["item_id"] for r in e0.read_jsonl(out / e0.ITEMS_NAME)}
    for r in rows:
        assert set(r["logp"]) == set(r["rivals_scored"]) and r["margin_vs_none"]["none"] == 0.0
        assert r["cached"] and (out / "cache" / f"{r['item_id']}.npz.zst").is_file()
    for line in (out / e0.SUMS_NAME).read_text().splitlines():
        digest, rel = line.split("  ", 1)
        assert hashlib.sha256((out / rel).read_bytes()).hexdigest() == digest
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["hf_id"] == "EleutherAI/pythia-70m-deduped" and manifest["score_end_of_turn_token"]

    again = e0.run(cfg, out, FIXTURE, n=4, echo=lambda s: None)
    assert again["new_items"] == 0 and (out / "resume" / "01" / "manifest.json").is_file()
    with pytest.raises(e0.CampaignError, match="different config"):
        e0.run({**cfg, "seed": 1}, out, FIXTURE, n=4, echo=lambda s: None)

    analysis = tmp_path / "G0"
    metrics = e0.analyse([out], analysis)
    assert metrics["n_attempted"] == 4
    for name in ("metrics.json", "tables.md", "waterfall.json", "difficulty_proposal.yaml", "other_audit.jsonl"):
        assert (analysis / name).is_file()
    from rc.analysis import report

    packet = report.build("G0", [analysis, out], out=tmp_path / "G0.md")
    text = packet.read_text()
    assert "## Tables" in text and "### State horizon" in text and "PI decision" in text
