"""Triad builder (runbook S2.5): structure, digit counts, answers, rejection logging, rates, CLI and sealed output."""
from __future__ import annotations

import json
import random
import re
import zlib

import pytest
from gen_common import cfg
from typer.testing import CliRunner

from rc.analysis.sealed import SEALED_DIR, read_ledger
from rc.cli import app
from rc.gen.factors import sample_cell
from rc.gen.items import generate_items, item_rows
from rc.gen.oracle import Oracle, run
from rc.gen.render import line_diff, render_program
from rc.gen.rivals import DONORS
from rc.gen.schema import OPERATORS, Triad
from rc.gen.splits import read_zstd_jsonl, sample_families, value_ok_for
from rc.gen.templates import REGISTRY, get_template
from rc.gen.templates.base import MAX_WRITTEN, literals_ok, written_literal
from rc.gen.triads import MAX_DRAWS, RejectionStats, TriadBuilder, operators_for

NUMBER = re.compile(r"\d+")


@pytest.fixture(scope="module")
def oracle():
    with Oracle() as o:
        yield o


def build_triads(oracle, tok, split, per_template, seed, stats=None, log=None):
    config = cfg()
    rng = random.Random(seed)
    builder = TriadBuilder(oracle, tok, config, "test-commit")
    triads = []
    for template_id in sorted(REGISTRY):
        family = template_id.split(".")[0]
        made = 0
        while made < per_template:
            spec = sample_families(split, 1, rng, config, family)[0]
            if spec.template_id != template_id:
                continue
            built = builder.build(spec, split, rng, stats, log)
            if built is not None:
                triads.append(built)
            made += 1
    return triads


# ---- numbers that differ inside a triad have one digit count ----------------------------------------------------


@pytest.mark.parametrize("template_id", sorted(REGISTRY))
@pytest.mark.parametrize("value_form", ["computed", "written"])
def test_numbers_that_differ_inside_a_triad_have_the_same_digit_count(template_id, value_form):
    """Written values, starts, increments and the R3 grids: positionally differing numbers have equal length."""
    config = cfg()
    rng = random.Random(zlib.crc32(f"{template_id}:{value_form}".encode()))
    tpl = get_template(template_id)
    family = template_id.split(".")[0]
    checked = 0
    for i in range(150):
        spec = sample_families("dev", 1, rng, config, family)[0].model_copy(
            update={"template_id": template_id, "value_form": value_form}
        )
        recipient = sample_cell(family, rng, config, "dev", spec=spec, recipient=True, value_ok=value_ok_for("dev"))
        donors = tpl.donor_cells(recipient, rng, value_ok_for("dev"))
        base = render_program(recipient)
        assert literals_ok(recipient)
        for name, cell in donors.items():
            other = render_program(cell)
            for number, a, b in line_diff(base, other):
                na, nb = NUMBER.findall(a), NUMBER.findall(b)
                assert len(na) == len(nb), (name, a, b)
                for x, y in zip(na, nb, strict=True):
                    assert len(x) == len(y), (template_id, value_form, name, number, a, b)
                checked += 1
    assert checked > 100


def test_written_literals_stay_at_two_digits():
    config = cfg()
    rng = random.Random(11)
    for _ in range(300):
        spec = sample_families("train", 1, rng, config)[0].model_copy(update={"value_form": "written"})
        spec = spec.model_copy(update={"template_id": spec.template_id})
        r = sample_cell(spec.template_id.split(".")[0], rng, config, "train", spec=spec, recipient=True)
        assert 20 <= written_literal(r) <= MAX_WRITTEN and r.start + r.inc <= MAX_WRITTEN
        for d in get_template(spec.template_id).donor_cells(r, rng).values():
            assert d.start + d.inc <= MAX_WRITTEN


# ---- structure ----------------------------------------------------------------------------------------------------


def test_triad_structure_dev(oracle, qwen_tok):
    triads = build_triads(oracle, qwen_tok, "dev", 3, seed=5)
    assert len(triads) >= 2 * len(REGISTRY)
    for built in triads:
        t = built.triad
        r, (d1, d2, d3) = t.recipient.cell, (t.donors[d].cell for d in DONORS)
        assert r.target != r.queried
        assert d1.target == d2.target == d3.target == r.queried
        assert d1.start + d1.inc == d2.start + d2.inc and d1.inc != d2.inc
        assert d3.inc == d1.inc and d3.start != d1.start
        assert not {d1.start, d2.start, d3.start} & {r.start}
        assert not {d1.inc, d2.inc, d3.inc} & {r.inc}
        assert len({t.family_id, *(i.family_id for i in (t.recipient, *t.donors.values()))}) == 1
        programs = [t.recipient.program, *(t.donors[d].program for d in DONORS)]
        assert len({tuple(sorted(p.lines.items())) for p in programs}) == 1
        assert len({len(p.text.splitlines()) for p in programs}) == 1
        assert {i.cell.operator for i in (t.recipient, *t.donors.values())} == {t.operator}
        assert t.operator in t.valid_operators and t.operator in operators_for("dev", cfg())
        assert t.token_aligned and t.tokenizer_revision == "1cfa9a7208912126459214e8b04321603b3df60c"
        differing = {n for d in DONORS for n, _, _ in line_diff(programs[0], t.donors[d].program)}
        lines = programs[0].lines
        allowed = {lines["init"], lines["update"], *(n for tag, n in lines.items() if tag.startswith("data"))}
        assert differing <= allowed, (t.recipient.cell.template_id, differing, allowed)


def test_answers_are_the_oracles_and_rivals_cover_every_operator(oracle, qwen_tok):
    for built in build_triads(oracle, qwen_tok, "dev", 2, seed=6):
        t = built.triad
        members = {"R": t.recipient, **t.donors}
        for role, item in members.items():
            assert item.program.answer == run(item.program, item.item_id).answer
        assert set(t.rivals) == set(OPERATORS)
        for op in OPERATORS:
            assert {"value", "instruction", "binding", "none", "donor_copy", "prior"} <= set(t.rivals[op])
            for rival, per_donor in t.rivals[op].items():
                assert set(per_donor) == set(DONORS), rival
        # the value rival is the donor's own answer, and none is the recipient's own answer
        assert {d: t.rivals[t.operator]["value"][d] for d in DONORS} == {d: t.donors[d].program.answer for d in DONORS}
        assert set(t.rivals[t.operator]["none"].values()) == {t.recipient.program.answer}
        ids = [i.item_id for i in members.values()]
        assert len(set(ids)) == 4
        assert Triad.model_validate_json(t.model_dump_json()) == t


def test_traces_are_recorded_for_every_member_and_match_the_answers(oracle, qwen_tok):
    config = cfg()
    rng = random.Random(8)
    builder = TriadBuilder(oracle, qwen_tok, config, "c", trace=True)
    spec = sample_families("dev", 1, rng, config, "R1")[0]
    built = builder.build(spec, "dev", rng)
    assert built is not None and len(built.traces) == 4
    t = built.triad
    assert [tr.item_id for tr in built.traces] == [t.recipient.item_id, *(t.donors[d].item_id for d in DONORS)]
    assert [tr.answer for tr in built.traces] == [t.recipient.program.answer, *(t.donors[d].program.answer for d in DONORS)]
    donor_trace = built.traces[1]
    assert donor_trace.update_target == t.donors["D1"].cell.target
    assert t.recipient.trace_path == "traces.parquet"


def test_train_triads_use_training_operators_and_drop_v_minus_c(oracle, qwen_tok):
    """donor_copy is the donor under v - c, so on v - c it equals value: that operator can never be usable."""
    config = cfg()
    triads = build_triads(oracle, qwen_tok, "train", 2, seed=9)
    assert triads
    for built in triads:
        t = built.triad
        assert t.operator in config["operators"]["train"] and t.operator == "v+c"
        assert "v-c" not in t.valid_operators


def test_held_out_operators_only_for_dev_triads(oracle, qwen_tok):
    heldout = set(cfg()["operators"]["heldout"])
    for built in build_triads(oracle, qwen_tok, "dev", 2, seed=10):
        assert built.triad.operator in heldout


# ---- rejection logging and rates -----------------------------------------------------------------------------------


def test_rejections_are_logged_with_reasons_and_failures_after_fifty_draws(oracle, qwen_tok, monkeypatch):
    import rc.gen.triads as triads_mod

    monkeypatch.setattr(triads_mod, "check_operator", lambda predictions: "collision:value=binding")
    config = cfg()
    rng = random.Random(1)
    builder = TriadBuilder(oracle, qwen_tok, config, "c")
    spec = sample_families("dev", 1, rng, config, "R1")[0]
    stats, log = RejectionStats(), []
    assert builder.build(spec, "dev", rng, stats, log, max_draws=MAX_DRAWS) is None
    rejected = [r for r in log if r["stage"] == "distinct"]
    assert len(rejected) == MAX_DRAWS == stats.attempts[spec.template_id]
    assert {r["reason"] for r in rejected} == {"collision:value=binding"}
    assert log[-1]["stage"] == "failure" and "50 draws" in log[-1]["reason"]
    assert stats.failures[spec.template_id] == 1 and stats.rate(spec.template_id) == 1.0
    assert all(set(r["operator_reasons"]) == set(OPERATORS) for r in rejected)


def test_rejection_stats_rate_and_table():
    stats = RejectionStats()
    from rc.gen.triads import Draw

    def draw(ok, reason, stage):
        return Draw("R1.object_attr", "f", "dev", ok, reason, stage, "v*3" if ok else None, {"v//5": "x"}, {})

    for d in (draw(False, "collision:a=b", "distinct"), draw(False, "signature:value", "distinct"),
              draw(False, "align:line3:D1", "align"), draw(True, None, "accepted")):
        stats.add(d, 6)
    row = stats.table()[0]
    assert stats.rate("R1.object_attr") == 0.75
    assert (row["collision"], row["signature"], row["align"], row["draws"], row["accepted"]) == (1, 1, 1, 4, 1)
    assert row["operator_combo_rejection_rate"] == round(4 / 24, 4)


def test_every_template_rejects_under_fifty_percent_of_dev_draws(oracle, qwen_tok):
    stats, log = RejectionStats(), []
    triads = build_triads(oracle, qwen_tok, "dev", 14, seed=31, stats=stats, log=log)
    assert len(triads) >= 0.9 * 14 * len(REGISTRY)
    for template_id in REGISTRY:
        assert stats.attempts[template_id] >= 14
        assert stats.rate(template_id) < 0.5, (template_id, stats.table())
    assert all("reason" in r for r in log)


# ---- items, CLI and sealed output --------------------------------------------------------------------------------


def test_item_rows_carry_answer_rivals_and_triad_fields(oracle, qwen_tok):
    built = build_triads(oracle, qwen_tok, "dev", 1, seed=12)[0]
    rows = item_rows(built.triad)
    assert [r["role"] for r in rows] == ["R", *DONORS]
    for row in rows:
        assert isinstance(row["program"]["answer"], int) and row["triad_id"] == built.triad.triad_id
        assert row["rivals"] == built.triad.rivals[built.triad.operator]
        assert row["generator_commit"] == "test-commit"
    assert rows[0]["token_aligned"] is True and rows[0]["positions"]["pos_read"] > 0


def test_cli_gen_items_writes_items_rivals_rejections_and_manifest(tmp_path, qwen_tok):
    out = tmp_path / "dev"
    result = CliRunner().invoke(
        app,
        ["gen", "items", "--config", "configs/gen/tier1.yaml", "--out", str(out), "--split", "dev",
         "--families", "3", "--per-family", "2", "--seed", "4"],
    )
    assert result.exit_code == 0, result.output
    assert "rate" in result.output and "R" in result.output
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["tokenizer_revision"] == "1cfa9a7208912126459214e8b04321603b3df60c" and manifest["end_utc"]
    assert manifest["seeds"] == [4]
    rows = read_zstd_jsonl(out / "items.jsonl.zst")
    triads = read_zstd_jsonl(out / "triads.jsonl.zst")
    assert len(rows) == 4 * len(triads) and len(triads) >= 4
    for row in rows:
        assert isinstance(row["program"]["answer"], int) and row["rivals"] and row["split"] == "dev"
    for triad in triads:
        assert set(triad["rivals"]) == set(OPERATORS) and triad["token_aligned"] is True
    rates = json.loads((out / "rejection_rates.json").read_text())
    assert rates["templates"] and all(t["rejection_rate"] < 0.5 for t in rates["templates"])
    assert (out / "rejections.jsonl").exists() and (out / "traces.parquet").exists()
    import pandas as pd

    frame = pd.read_parquet(out / "traces.parquet")
    assert set(frame["item_id"]) == {r["item_id"] for r in rows}


def test_test_split_goes_to_the_sealed_store_with_ledger_hashes(tmp_path, qwen_tok):
    root = tmp_path / "repo"
    out = tmp_path / "out"
    result = generate_items(
        cfg(), "test", tok=qwen_tok, out_dir=out, n_families=2, per_family=1, seed=2, commit="c", traces=False, root=root
    )
    assert result.triads and not out.exists()
    sealed = sorted(p.name for p in (root / SEALED_DIR).iterdir())
    assert sealed == ["items.jsonl.zst", "rejection_rates.json", "rejections.jsonl", "triads.jsonl.zst"]
    ledger = {e["file"]: e["sha256"] for e in read_ledger(root) if e["event"] == "sealed_write"}
    assert len(ledger) == 4
    from rc.common.hashing import sha256_file

    for name in sealed:
        assert ledger[(SEALED_DIR / name).as_posix()] == sha256_file(root / SEALED_DIR / name)
    assert {r["split"] for r in read_zstd_jsonl(root / SEALED_DIR / "items.jsonl.zst")} == {"test"}


def test_the_cli_refuses_an_unknown_split(tmp_path):
    result = CliRunner().invoke(
        app, ["gen", "items", "--config", "configs/gen/tier1.yaml", "--out", str(tmp_path / "x"), "--split", "val"]
    )
    assert result.exit_code != 0
