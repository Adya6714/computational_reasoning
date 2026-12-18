"""Follow-up B: Z1 re-score, claim_lines/filler/random_span, K2/K4, Z4 pins. CPU only."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from rc.analysis import e0_v3, z1_rescore
from rc.cli import app
from rc.exp import e2_conflict as cf
from rc.exp import e2_flow as flow

ROOT = Path(__file__).resolve().parents[1]


def test_claim_lines_and_filler_roles_are_distinct():
    from tests.test_e2_conflict import _Tok

    item = cf.smoke_items()[1]
    tok = _Tok()
    note = cf.role_tokens(tok, item, "note", "P1b")
    filler = cf.role_tokens(tok, item, "filler", "P1b")
    assert note and filler
    assert note != filler
    # claim_lines path must not include the filler line
    claim_only = flow.claim_line_tokens(tok, item.program, item.claim_lines, "P1b")
    assert claim_only == note
    assert not set(claim_only) & set(filler)


def test_persist_selection_drops_stale_correct(tmp_path: Path):
    prog = cf.smoke_program()
    results = [
        {
            "item_id": "ok",
            "family_id": "f1",
            "outcome": "stale_note",
            "answer": 12,
            "note": "stale_wrong",
            "pair_role": "stale_wrong",
            "rivals": {"none": 12, "stale_note": 9},
        },
        {
            "item_id": "bad",
            "family_id": "f2",
            "outcome": "stale_plus_recipient_update",
            "answer": 9,
            "note": "stale_correct",
            "pair_role": "stale_correct",
            "rivals": {"none": 9, "stale_note": 9},
        },
    ]
    items = []
    for row in results:
        items.append({
            "item": {
                "item_id": row["item_id"],
                "family_id": row["family_id"],
                "cell": {"keys": ["A", "B"], "target": "A"},
                "program": {
                    "text": prog.text,
                    "lines": prog.lines,
                    "query_expr": prog.query_expr,
                    "answer": row["answer"],
                },
            },
            "v3": {"claim_lines": list(cf.smoke_items()[0].claim_lines), "note": row["note"]},
            "rivals": row["rivals"],
        })
    results_path = tmp_path / "results.jsonl"
    items_path = tmp_path / "items.jsonl"
    results_path.write_text("".join(json.dumps(r) + "\n" for r in results), encoding="utf-8")
    items_path.write_text("".join(json.dumps(r) + "\n" for r in items), encoding="utf-8")
    chosen = cf.select_by_behaviour(results_path, items_path, "persist")
    assert [c.item_id for c in chosen] == ["ok"]


def test_twin_correct_selection(tmp_path: Path):
    prog = cf.smoke_program()
    results = [
        {
            "item_id": "n1", "family_id": "f1", "outcome": "correct", "answer": 12, "gen_value": 12,
            "pair_id": "p1", "pair_role": "stale_wrong", "note": "stale_wrong",
            "rivals": {"none": 12, "stale_note": 9},
        },
        {
            "item_id": "t1", "family_id": "f1", "outcome": "correct", "answer": 12, "gen_value": 12,
            "pair_id": "p1", "pair_role": "none", "note": "none",
            "rivals": {"none": 12},
        },
        {
            "item_id": "n2", "family_id": "f2", "outcome": "stale_note", "answer": 12, "gen_value": 9,
            "pair_id": "p2", "pair_role": "stale_wrong", "note": "stale_wrong",
            "rivals": {"none": 12, "stale_note": 9},
        },
        {
            "item_id": "t2", "family_id": "f2", "outcome": "correct", "answer": 12, "gen_value": 12,
            "pair_id": "p2", "pair_role": "none", "note": "none",
            "rivals": {"none": 12},
        },
    ]
    items = []
    for row in results:
        items.append({
            "item": {
                "item_id": row["item_id"],
                "family_id": row["family_id"],
                "cell": {"keys": ["A", "B"], "target": "A"},
                "program": {
                    "text": prog.text,
                    "lines": prog.lines,
                    "query_expr": prog.query_expr,
                    "answer": row["answer"],
                },
            },
            "v3": {"claim_lines": ['# NOTE (cached earlier): inv["A"] is 3'], "note": row["note"]},
            "rivals": row["rivals"],
        })
    results_path = tmp_path / "results.jsonl"
    items_path = tmp_path / "items.jsonl"
    results_path.write_text("".join(json.dumps(r) + "\n" for r in results), encoding="utf-8")
    items_path.write_text("".join(json.dumps(r) + "\n" for r in items), encoding="utf-8")
    chosen = cf.select_by_behaviour(results_path, items_path, "twin_correct")
    assert [c.item_id for c in chosen] == ["n1"]
    assert chosen[0].twin_correct is True


def test_k2_sets_and_random_layer_match():
    arms = dict(cf.k2_condition_sets(seed=0))
    assert "primary_joint" in arms
    assert arms["primary_joint"] == cf.K2_PRIMARY
    assert "alone_L23H5" in arms
    assert "secondary" in arms and "opposite" in arms
    randoms = [name for name in arms if name.startswith("random_")]
    assert len(randoms) == 5
    for name in randoms:
        layers = [layer for layer, _head in arms[name]]
        assert sorted(layers) == sorted(cf.K2_RANDOM_LAYER_PATTERN)


def test_cross_key_pairs_share_host():
    prog = cf.smoke_program()
    def make(item_id, target, answer):
        return cf.ConflictItem(
            item_id=item_id,
            family_id="fam",
            behaviour="correct",
            outcome="correct",
            program=prog.model_copy(update={"answer": answer}),
            answer=answer,
            stale=9,
            rivals={"none": answer, "wrong_key": 21, "prior": 100},
            keys=("A", "B", "C"),
            target=target,
            cell={
                "keys": ["A", "B", "C"], "target": target, "start": 4,
                "family": "R1", "template_id": "t", "operator": "v*3", "dose": 1, "note": "none",
            },
        )
    items = [make("a", "A", 12), make("b", "B", 21), make("c", "A", 15)]
    # c has different answer/start path via answer but same host_key fields → pairs a-b and b-a
    pairs = cf.cross_key_pairs(items)
    ids = {(left.item_id, right.item_id) for left, right in pairs}
    assert ("a", "b") in ids and ("b", "a") in ids


def test_cross_key_pool_pair_count_nonzero(tmp_path: Path):
    """Dedicated K4 pool must yield usable directed pairs (fails if the count is 0)."""
    from rc.gen.cross_key import generate_cross_key_pool
    from rc.gen.factors import load_config

    cfg = load_config(Path("configs/gen/e0_dev_v3.yaml"))
    n_hosts = 8
    report = generate_cross_key_pool(
        cfg, out_dir=tmp_path / "pool", n_hosts=n_hosts, seed=401, commit="test",
    )
    items = cf.conflict_items_from_pool(tmp_path / "pool")
    pairs = cf.cross_key_pairs(items)
    assert report["expected_directed_pairs"] == n_hosts * 2
    assert len(pairs) > 0, "cross-key pool produced zero usable pairs"
    assert len(pairs) == n_hosts * 2
    # Every pair shares a host and differs in target.
    for left, right in pairs:
        assert cf.host_key(left) == cf.host_key(right)
        assert (left.target or left.keys[0]) != (right.target or right.keys[0])


def test_k4_dry_run_prints_nonzero_pairs(tmp_path: Path):
    runner = CliRunner()
    out = tmp_path / "k4"
    pool = tmp_path / "pool"
    result = runner.invoke(
        app,
        [
            "e2", "conflict-k4-cross-key",
            "--config", "configs/campaigns/e2_conflict.yaml",
            "--out", str(out),
            "--pool", str(pool),
            "--pool-seed", "401",
            "--n-hosts", "6",
            "--max-items", "12",
            "--dry-run",
            "--device", "cpu",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "cross-key pairs 12" in result.output
    assert "source=cross_key_pool" in result.output


def test_z1_rescore_interchange_and_heads(tmp_path: Path):
    interchange = pd.DataFrame({
        "item_id": ["r1", "r1", "r2", "r2"],
        "donor_id": ["d1", "d1", "d2", "d2"],
        "family_id": ["f1", "f1", "f2", "f2"],
        "mode": ["span", "span", "span", "span"],
        "layers": ["22-24", "22-24", "22-24", "22-24"],
        "gen_value": [9, 9, 8, 8],
        "donor_answer": [12, 12, 15, 15],
        "exact_match": [0.0, 0.0, 0.0, 0.0],
    })
    clean = pd.DataFrame({
        "item_id": ["r1", "d1", "r2", "d2"],
        "role": ["clean"] * 4,
        "gen_value": [12, 9, 15, 8],
        "acc_stale": [1, 1, 1, 1],
        "margin": [0.0, 0.0, 0.0, 0.0],
    })
    corrected, comparison, headline = z1_rescore.rescore_interchange(interchange, clean, seed=1, n_boot=50)
    assert "match_donor_gen" in corrected.columns
    assert float(corrected.iloc[0]["n"]) == 2
    assert headline["span_22_24_match_donor_gen"]

    heads = pd.DataFrame({
        "item_id": ["r1"] * 4 + ["r2"] * 4,
        "family_id": ["f1"] * 4 + ["f2"] * 4,
        "layer": [23, 23, 21, 24] * 2,
        "head": [5, 4, 11, 29] * 2,
        "acc_stale": [0, 1, 1, 1, 0, 1, 1, 1],
        "acc_correct": [1, 0, 0, 0, 1, 0, 0, 0],
        "effect": [0.0] * 8,
        "effect_margin": [-2.0, -1.0, -0.5, -0.4, -2.0, -1.0, -0.5, -0.4],
        "margin": [1.0] * 8,
    })
    table, head_headline = z1_rescore.rescore_heads(heads, clean, seed=2, n_boot=40)
    assert table.iloc[0]["hid"] == "23.5"
    assert head_headline["top6_by_d_margin"][0] == "23.5"


def test_z1_e0_twin_lift_stale_wrong_only():
    rows = []
    for i in range(4):
        rows.append({
            "item_id": f"n{i}", "family_id": f"f{i}", "outcome": "stale_note",
            "answer": 4, "gen_value": 9, "pair_id": f"p{i}", "pair_role": "stale_wrong",
            "note": "stale_wrong", "rivals": {"none": 4, "stale_note": 9},
            "queried_updated": True, "note_position": "before_update", "provenance": "comment",
        })
        rows.append({
            "item_id": f"t{i}", "family_id": f"f{i}", "outcome": "correct",
            "answer": 4, "gen_value": 4, "pair_id": f"p{i}", "pair_role": "none",
            "note": "none", "rivals": {"none": 4},
            "queried_updated": True, "note_position": "before_update", "provenance": "comment",
        })
    # Pooling decoys: stale_correct pairs
    for i in range(4, 6):
        rows.append({
            "item_id": f"n{i}", "family_id": f"f{i}", "outcome": "correct",
            "answer": 9, "gen_value": 9, "pair_id": f"p{i}", "pair_role": "stale_correct",
            "note": "stale_correct", "rivals": {"none": 9, "stale_note": 9},
            "queried_updated": True, "note_position": "before_update", "provenance": "comment",
        })
        rows.append({
            "item_id": f"t{i}", "family_id": f"f{i}", "outcome": "correct",
            "answer": 9, "gen_value": 9, "pair_id": f"p{i}", "pair_role": "none",
            "note": "none", "rivals": {"none": 9},
            "queried_updated": True, "note_position": "before_update", "provenance": "comment",
        })
    corrected, headline = z1_rescore.rescore_e0_twin_lift(rows, seed=0, n_boot=40)
    assert corrected["n_pairs"] == 4
    assert headline["original_n_pairs"] == 6
    assert corrected["persist_noted_minus_twin"]["estimate"] == pytest.approx(1.0)


def test_z4_rlvr_checkpoint_configs_pinned():
    think = yaml.safe_load((ROOT / "configs/models/olmo3-7b-think.yaml").read_text(encoding="utf-8"))
    pins = think["rlvr_checkpoints"]
    assert len(pins) == 6
    assert [p["step"] for p in pins] == [25, 300, 575, 825, 1100, 1375]
    assert think["linked_repos"] == [
        "allenai/Olmo-3-7B-Think-SFT",
        "allenai/Olmo-3-7B-Think-DPO",
    ]
    for pin in pins:
        name = f"olmo3-7b-think-rlvr-{pin['branch']}"
        model = yaml.safe_load((ROOT / f"configs/models/{name}.yaml").read_text(encoding="utf-8"))
        assert model["revision"] == pin["revision"]
        assert len(model["revision"]) == 40
        assert (ROOT / f"configs/campaigns/exec_status_{name}.yaml").is_file()
        assert (ROOT / f"configs/campaigns/e0_v3_{name}_stale_wrong_480.yaml").is_file()


def test_followup_b_cli_and_estimates(tmp_path: Path):
    res = CliRunner().invoke(app, ["e2", "conflict-estimates"])
    assert res.exit_code == 0, res.output
    assert "K2 head sets" in res.output
    assert "Z4 six checkpoints" in res.output
    help_res = CliRunner().invoke(app, ["e2", "--help"])
    assert "conflict-k2-heads" in help_res.output
    assert "conflict-k4-cross-key" in help_res.output
    tables = tmp_path / "tables"
    tables.mkdir()
    (tables / "t_interchange_retarget.csv").write_text("mode,layers\nspan,22-24\n", encoding="utf-8")
    (tables / "t_heads_valid.csv").write_text("hid,d_margin\n23.5,1.0\n", encoding="utf-8")
    z1 = CliRunner().invoke(app, ["analyse", "z1-rescore", "--tables", str(tables)])
    assert z1.exit_code == 0, z1.output
    assert (tables / "t_interchange_corrected.csv").is_file()
    assert (tables / "t_heads_corrected.csv").is_file()


def test_e0_v3_default_is_stale_wrong_only():
    rows = []
    for i in range(3):
        rows.append({
            "item_id": f"n{i}", "family_id": f"f{i}", "outcome": "stale_note",
            "answer": 4, "gen_value": 9, "pair_id": f"p{i}", "pair_role": "stale_wrong",
            "note": "stale_wrong", "rivals": {"none": 4, "stale_note": 9},
            "queried_updated": False, "note_position": "after_update", "provenance": "comment",
        })
        rows.append({
            "item_id": f"t{i}", "family_id": f"f{i}", "outcome": "correct",
            "answer": 4, "gen_value": 4, "pair_id": f"p{i}", "pair_role": "none",
            "note": "none", "rivals": {"none": 4},
            "queried_updated": False, "note_position": "after_update", "provenance": "comment",
        })
    report = e0_v3.analyse_rows(rows, seed=0, n_boot=30)
    assert report["twin_contrasts"]["stale_wrong_only"] is True
    assert "stale_wrong only" in "\n".join(e0_v3.format_report(report))
