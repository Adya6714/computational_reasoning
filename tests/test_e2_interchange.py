"""E2 interchange (runbook S7.2 to S7.7): triad schema, distinctness, selection, labels, site rule, estimate."""
from __future__ import annotations

import json
import subprocess
import sys

import e2_fixture as fx
import numpy as np
import pandas as pd
import pytest
import yaml

from rc.exp import e2_interchange as e2

NEEDLE = "test_" + "sealed"


def run_py(text: str) -> int:
    return int(subprocess.run([sys.executable, "-c", text], capture_output=True, text=True, check=True).stdout)


def edit(text: str, line: int, new: str) -> str:
    lines = text.splitlines()
    lines[line - 1] = new
    return "\n".join(lines) + "\n"


# --- fixture ---------------------------------------------------------------------------------------------------


def test_committed_fixture_matches_builder():
    assert fx.DEV_PATH.read_text() == "".join(t.model_dump_json() + "\n" for t in fx.dev_triads())
    assert fx.TRAIN_PATH.read_text() == "".join(t.model_dump_json() + "\n" for t in fx.train_triads())
    preds = [e2._predictions(t) for t in fx.dev_triads() + fx.train_triads()]
    assert all(e2.rejection_reason(p) is None for p in preds)


def test_family_zero_reproduces_the_design_worked_example():
    t_map = {x.operator: x for x in fx.dev_triads() if x.family_id == "fam00"}
    p = e2._predictions(t_map["v*3"])
    assert p["value"] == [225, 225, 207] and p["instruction"] == [195, 186, 195]
    assert p["binding"] == [165] * 3 and p["none"] == [120] * 3
    c = fx.control_predictions(0, "v*3")
    assert c["unrelated"]["value"] == [255] * 3 and c["unrelated"]["binding"] == [210] * 3
    assert c["reverse"] == dict(value=[120], instruction=[150], binding=[150], none=[225])
    q = e2._predictions(t_map["v+100"])
    assert (q["value"][0], q["instruction"][0], q["binding"][0], q["none"][0]) == (175, 165, 155, 140)


@pytest.mark.parametrize("triad", fx.dev_triads()[:4], ids=lambda t: e2.make_unit_id(t.triad_id, t.operator))
def test_fixture_predictions_come_from_executing_rival_edits(triad):
    """Runbook S2.2: every rival is an edit to the recipient, executed; none is the recipient itself."""
    rec = triad.recipient.program
    upd, read = rec.lines["update"], rec.lines["read"]
    preds = e2._predictions(triad)
    assert [run_py(rec.text)] * 3 == preds["none"]
    for i, d in enumerate(e2.DONORS):
        donor = triad.donors[d].program
        donor_v = run_py(edit(donor.text, read + 1, "x = v"))
        inc = donor.text.splitlines()[upd - 1].split("+= ")[1]
        r_inc = rec.text.splitlines()[upd - 1].split("+= ")[1]
        assert run_py(edit(rec.text, read, f"v = {donor_v}")) == preds["value"][i]
        assert run_py(edit(rec.text, upd, f'box["A"] += {inc}')) == preds["instruction"][i]
        assert run_py(edit(rec.text, upd, f'box["A"] += {r_inc}')) == preds["binding"][i]
    f_idx = int(triad.triad_id.removeprefix("wex"))
    cpreds = fx.control_predictions(f_idx, triad.operator)
    cprogs = fx.control_programs(f_idx, triad.operator)
    assert [run_py(cprogs["unrelated"].text)] * 3 == cpreds["unrelated"]["none"]
    assert [run_py(cprogs["snapshot"].text)] * 3 == cpreds["snapshot"]["none"]
    assert [run_py(triad.donors["D1"].program.text)] == cpreds["reverse"]["none"]


# --- schema, distinctness, IO, selection -------------------------------------------------------------------------


def test_rejection_reason_flags_collisions_and_broken_signatures():
    good = e2._predictions(fx.dev_triads()[0])
    assert e2.rejection_reason(good) is None
    assert e2.rejection_reason({**good, "binding": [225, 225, 225]}) == "collision:value=binding"
    assert e2.rejection_reason({**good, "value": [225, 228, 207]}) == "signature:value"
    assert e2.rejection_reason({**good, "instruction": [195, 186, 198]}) == "signature:instruction"
    assert e2.rejection_reason({**good, "binding": [165, 165, 168]}) == "signature:binding"
    assert e2.rejection_reason({**good, "none": [120, 120, 121]}) == "signature:none"


@pytest.mark.parametrize("name", ["triads.jsonl", "triads.jsonl.zst"])
def test_triads_round_trip_and_never_overwrite(tmp_path, name):
    triads = fx.dev_triads()
    path = e2.write_triads(triads, tmp_path / name)
    assert e2.read_triads(path) == triads
    with pytest.raises(FileExistsError):
        e2.write_triads(triads, path)


def test_units_train_operators_write_named_das_file(tmp_path):
    from typer.testing import CliRunner

    from rc.cli import app

    src = tmp_path / "train_triads.jsonl"
    src.write_text("".join(t.model_dump_json() + "\n" for t in fx.train_triads()), encoding="utf-8")
    out = tmp_path / "e2_units"
    res = CliRunner().invoke(app, [
        "e2", "units", "--triads", str(src), "--split", "train", "--per-family", "1", "--pick", "2",
        "--operators", "train", "--name", "triads_e2_train.jsonl.zst", "--out", str(out),
    ])
    assert res.exit_code == 0, res.output
    path = out / "triads_e2_train.jsonl.zst"
    assert path.is_file()
    assert not (out / "triads_e2.jsonl.zst").exists()
    import zstandard

    raw = zstandard.ZstdDecompressor().decompress(path.read_bytes()).decode("utf-8")
    chosen = [json.loads(line) for line in raw.splitlines() if line.strip()]
    assert chosen
    assert all(t["split"] == "train" and t["operator"] in e2.TRAIN_OPERATORS for t in chosen)
    assert e2.resolve_unit_operators("train") == e2.TRAIN_OPERATORS
    assert e2.units_output_name(None, "train") == "triads_e2_train.jsonl.zst"
    assert e2.units_output_name(None, "heldout") == e2.UNITS_NAME


def test_units_reads_generated_triads_beside_items(tmp_path):
    import json

    import zstandard
    from typer.testing import CliRunner

    from rc.cli import app
    from rc.gen.items import item_rows, triad_row

    triads = fx.train_triads()[:4]
    items = [row for t in triads for row in item_rows(t)]
    raw_items = "".join(json.dumps(r) + "\n" for r in items).encode()
    raw_triads = "".join(json.dumps(triad_row(t)) + "\n" for t in triads).encode()
    (tmp_path / "items.jsonl.zst").write_bytes(zstandard.ZstdCompressor().compress(raw_items))
    (tmp_path / "triads.jsonl.zst").write_bytes(zstandard.ZstdCompressor().compress(raw_triads))
    loaded = e2.read_triads(tmp_path / "triads.jsonl.zst")
    assert [t.triad_id for t in loaded] == [t.triad_id for t in triads]
    assert loaded[0].recipient.item_id == triads[0].recipient.item_id
    out = tmp_path / "units"
    res = CliRunner().invoke(app, [
        "e2", "units", "--triads", str(tmp_path / "triads.jsonl.zst"), "--split", "train",
        "--per-family", "1", "--pick", "1", "--operators", "train",
        "--name", "triads_e2_train.jsonl.zst", "--out", str(out),
    ])
    assert res.exit_code == 0, res.output
    written = out / "triads_e2_train.jsonl.zst"
    assert written.is_file()
    raw_out = zstandard.ZstdDecompressor().decompress(written.read_bytes()).decode("utf-8")
    chosen = [json.loads(line) for line in raw_out.splitlines() if line.strip()]
    assert chosen and all(t["operator"] in e2.TRAIN_OPERATORS for t in chosen)


def _write_generated(folder, triads, items_name, triads_name):
    import zstandard

    from rc.gen.items import item_rows, triad_row

    items = [row for t in triads for row in item_rows(t)]
    raw_items = "".join(json.dumps(r) + "\n" for r in items).encode()
    raw_triads = "".join(json.dumps(triad_row(t)) + "\n" for t in triads).encode()
    (folder / items_name).write_bytes(zstandard.ZstdCompressor().compress(raw_items))
    (folder / triads_name).write_bytes(zstandard.ZstdCompressor().compress(raw_triads))
    return items


def test_generated_triads_use_prefixed_sibling_items_not_unprefixed(tmp_path):
    triads = fx.train_triads()[:4]
    folder = tmp_path / "sealed_style"
    folder.mkdir()
    _write_generated(folder, triads, "short_v2_items.jsonl.zst", "short_v2_triads.jsonl.zst")
    decoy = fx.train_triads()[:2]
    decoy_items = []
    import zstandard

    from rc.gen.items import item_rows

    for t in decoy:
        for row in item_rows(t):
            row = dict(row)
            row["item_id"] = "decoy-" + str(row["item_id"])
            decoy_items.append(row)

    (folder / "items.jsonl.zst").write_bytes(
        zstandard.ZstdCompressor().compress("".join(json.dumps(r) + "\n" for r in decoy_items).encode())
    )
    (folder / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in decoy_items), encoding="utf-8")
    loaded = e2.read_triads(folder / "short_v2_triads.jsonl.zst")
    assert [t.triad_id for t in loaded] == [t.triad_id for t in triads]
    assert [t.recipient.item_id for t in loaded] == [t.recipient.item_id for t in triads]
    assert all(not t.recipient.item_id.startswith("decoy-") for t in loaded)

    missing = tmp_path / "missing_prefixed"
    missing.mkdir()
    _write_generated(missing, triads, "items.jsonl.zst", "short_v2_triads.jsonl.zst")
    with pytest.raises(ValueError, match="short_v2_items"):
        e2.read_triads(missing / "short_v2_triads.jsonl.zst")


def _test_pool(n_families: int, n_triads: int, split: str = "test"):
    pool = []
    for f in range(n_families):
        base = fx.triad(1, "v*3", split)
        for k in range(n_triads):
            pool.append(base.model_copy(update={"triad_id": f"t{f:02d}_{k}", "family_id": f"fam{f:02d}"}))
    return pool


def test_select_test_units_matches_dev_selection_count_and_families():
    cfg = yaml.safe_load((e2.ROOT / "configs/campaigns/e2_test.yaml").read_text(encoding="utf-8"))
    assert cfg["per_family"] == 3 and cfg["pick"] == 1
    pool = _test_pool(100, 5)
    chosen, report = e2.select_test_units(pool, {**cfg, "seed": cfg.get("seed", 0)})
    assert report["n_units"] == len(chosen) == 300
    assert report["n_families"] == 100
    assert report["families_short"] == []
    assert {t.family_id for t in chosen} == {f"fam{f:02d}" for f in range(100)}
    assert all(t.split == "test" and t.operator == t.recipient.cell.operator for t in chosen)
    assert all(t.operator in e2.HELDOUT_OPERATORS for t in chosen)
    per_family = pd.Series([t.family_id for t in chosen]).value_counts()
    assert set(per_family) == {cfg["per_family"]}
    assert report["units_per_family"] == {f"fam{f:02d}": cfg["per_family"] for f in range(100)}
    small, small_report = e2.select_test_units(_test_pool(4, 5), cfg)
    assert small_report["n_units"] == len(small) == 4 * 3
    assert small_report["n_families"] == 4
    header = (e2.ROOT / "configs/campaigns/e2_test.yaml").read_text(encoding="utf-8")
    assert "--families 100 --per-family 5" in header
    assert cfg["filter_recipients"] is True
    assert cfg["prompt_id"] == "P1b"


def test_select_triads_takes_per_family_triads_with_pick_passing_heldout_operators():
    pool = [fx.triad(f, op, "dev") for f in range(12) for op in e2.HELDOUT_OPERATORS + e2.TRAIN_OPERATORS]
    pool += [fx.triad(f, "v*3", "train") for f in range(3)]
    chosen, report = e2.select_triads(pool, "dev", per_family=1, pick=2, seed=0)
    assert all(t.split == "dev" and t.operator in e2.HELDOUT_OPERATORS for t in chosen)
    assert all(t.operator == t.recipient.cell.operator for t in chosen)
    assert all(e2.rejection_reason(e2._predictions(t)) is None for t in chosen)
    per_family = pd.Series([t.family_id for t in chosen]).value_counts()
    assert set(per_family) == {1}
    assert report["pick"] == 1
    assert report["n_units"] == len(chosen) and report["rejections"]
    assert report["units_per_family"] == {t.family_id: 1 for t in chosen}
    again, _ = e2.select_triads(list(reversed(pool)), "dev", per_family=1, pick=2, seed=0)
    assert [e2.make_unit_id(t.triad_id, t.operator) for t in again] == \
           [e2.make_unit_id(t.triad_id, t.operator) for t in chosen]
    _, short = e2.select_triads(pool, "dev", per_family=8, pick=2)
    assert short["families_short"]
    assert all(n < 8 for n in short["units_per_family"].values())


def test_select_triads_keeps_the_rendered_operator_and_one_unit_per_triad():
    """The old view copied a held-out operator onto a program rendered with another operator."""
    from rc.gen.templates.base import OPERATOR_LINES

    rendered = fx.triad(0, "v*3", "dev")
    view = rendered.model_copy(update={"operator": "v+100"})
    assert view.operator != view.recipient.cell.operator
    assert OPERATOR_LINES["v*3"] in view.recipient.program.text
    assert OPERATOR_LINES["v+100"] not in view.recipient.program.text
    assert e2._predictions(view)["none"] != e2._predictions(rendered)["none"]

    pool = [fx.triad(f, "v*3", "dev") for f in range(6)]
    chosen, report = e2.select_triads(pool, "dev", per_family=1, pick=2, seed=0)
    assert chosen and report["n_units"] == len(chosen)
    assert all(t.operator == t.recipient.cell.operator == "v*3" for t in chosen)
    assert all(OPERATOR_LINES[t.operator] in t.recipient.program.text for t in chosen)
    assert len({(t.family_id, t.triad_id, t.operator) for t in chosen}) == len(chosen)
    # A copied operator view is not a candidate, even when pick asks for two operators.
    rejected, reject_report = e2.select_triads([view], "dev", per_family=1, pick=2, seed=0)
    assert rejected == []
    assert reject_report["rejections"].get("operator_mismatch", 0) == 1

    train_pool = [fx.triad(f, op, "train") for f in range(4) for op in e2.TRAIN_OPERATORS]
    train_pool += [fx.triad(f, "v*3", "train") for f in range(4)]
    train_chosen, _ = e2.select_triads(
        train_pool, "train", per_family=2, pick=2, operators=e2.TRAIN_OPERATORS, seed=0,
    )
    assert train_chosen
    assert all(t.operator == t.recipient.cell.operator and t.operator in e2.TRAIN_OPERATORS for t in train_chosen)
    assert all(t.operator != "v*3" for t in train_chosen)


def test_clean_label_invariant_rejects_the_old_operator_view():
    import pandas as pd

    rendered = fx.triad(1, "v*3", "dev")
    view = rendered.model_copy(update={"operator": "v+100"})
    uid = e2.make_unit_id(view.triad_id, view.operator)
    none = e2._predictions(rendered)["none"]
    rows = []
    for i, donor in enumerate(e2.DONORS):
        rows.append(dict(
            unit_id=uid, intervention="clean", condition="clean", seed=-1, donor=donor, donor_idx=i,
            kind="none", layer=-1, position="none", rank=-1,
            gen_value=none[i], tf_value=none[i],
            tf_logp=json.dumps({k: 0.0 for k in e2.RIVALS}),
        ))
    labels = e2.label_table(pd.DataFrame(rows), {uid: view})
    assert list(labels["gen_label"]) != ["none"]
    with pytest.raises(RuntimeError, match=uid):
        e2.assert_clean_gen_labels_none(labels)

    matched_id = e2.make_unit_id(rendered.triad_id, rendered.operator)
    matched_rows = [dict(r, unit_id=matched_id) for r in rows]
    matched = e2.label_table(pd.DataFrame(matched_rows), {matched_id: rendered})
    assert list(matched["gen_label"]) == ["none"]
    e2.assert_clean_gen_labels_none(matched)


# --- labels, evaluation and the site rule ------------------------------------------------------------------------


def synthetic_rows(triads, iv_meta, outcome):
    """Long rows where ``outcome(triad, condition, seed)`` names the rival every donor answers."""
    rows = []
    conds = [("targeted", -1), ("self_swap", -1), ("sham", -1), ("non_candidate", -1)]
    conds += [("random", s) for s in range(5)]
    for t in triads:
        uid = e2.make_unit_id(t.triad_id, t.operator)
        preds = e2._predictions(t)
        for cond, seed in conds:
            rival = outcome(t, cond, seed)
            for i, d in enumerate(e2.DONORS):
                v = preds[rival][i] if rival else 999
                lp = {k: (0.0 if k == rival else -5.0) for k in e2.RIVALS}
                rows.append(dict(unit_id=uid, family_id=t.family_id, **iv_meta, condition=cond, seed=seed,
                                 donor=d, donor_idx=i, gen_value=v, tf_value=v, tf_logp=json.dumps(lp)))
        f_idx = int(t.triad_id.removeprefix("wex"))
        cpreds = fx.control_predictions(f_idx, t.operator)
        for i, d in enumerate(e2.DONORS):
            v = cpreds["unrelated"]["value"][i]
            rows.append(dict(unit_id=uid, family_id=t.family_id, **iv_meta, condition="unrelated", seed=-1,
                             donor=d, donor_idx=i, gen_value=v, tf_value=v, tf_logp="{}"))
    return pd.DataFrame(rows)


def iv_meta(kind="resid", layer=3, position="pos_read", rank=-1):
    fam = f"das{rank}" if kind == "das" else kind
    return dict(intervention=f"L{layer}.{position}.{fam}", kind=kind, layer=layer, position=position, rank=rank)


def _by_id(triads):
    return {e2.make_unit_id(t.triad_id, t.operator): t for t in triads}


def _cpreds_by_id(triads):
    """Control predictions keyed by unit_id (for label_table)."""
    cpreds: dict[str, dict[str, dict[str, list[int]]]] = {}
    for t in triads:
        uid = e2.make_unit_id(t.triad_id, t.operator)
        f_idx = int(t.triad_id.removeprefix("wex"))
        cpreds[uid] = fx.control_predictions(f_idx, t.operator)
    return cpreds


def test_labels_and_evaluation_find_value_transfer_over_controls():
    triads = fx.dev_triads()
    by_id = _by_id(triads)
    rows = synthetic_rows(triads, iv_meta(), lambda t, c, s: "value" if c == "targeted" else "none")
    labels = e2.label_table(rows, by_id, _cpreds_by_id(triads))
    tgt = labels[labels["condition"] == "targeted"]
    assert set(tgt["gen_label"]) == {"value"} and set(tgt["tf_label"]) == {"value"}
    assert (tgt["margin_value"] == 5.0).all()
    unrel = labels[labels["condition"] == "unrelated"]
    assert all(json.loads(m)["value"] and not json.loads(m)["binding"] for m in unrel["gen_matches"])
    ev = e2.evaluate(labels, n_boot=500)
    row = ev[ev["pattern"] == "value"].iloc[0]
    assert row["share"] == 1.0 and row["control_share"] == 0.0 and row["eligible"]
    assert row["lo"] > 0 and row["n_families"] == 6
    assert not ev[ev["pattern"] != "value"]["eligible"].any()
    pcs = e2.prediction_control_shares(labels)
    assert pcs.set_index("key").loc["value", "gen_share"] == 1.0


def test_random_median_and_strongest_control():
    triads = fx.dev_triads()
    by_id = _by_id(triads)

    def outcome(t, c, s):
        if c == "targeted":
            return "value"
        if c == "random":
            return "value" if s < 3 else "none"   # 3 of 5 seeds transfer: median 1
        return "none"

    ev = e2.evaluate(e2.label_table(synthetic_rows(triads, iv_meta(), outcome), by_id), n_boot=500)
    row = ev[ev["pattern"] == "value"].iloc[0]
    assert row["share_random"] == 1.0 and row["strongest_control"] == "random"
    assert row["advantage"] == 0.0 and not row["eligible"]


def test_unparsed_answers_are_unmatched_and_count_against_the_share():
    triads = fx.dev_triads()
    by_id = _by_id(triads)
    rows = synthetic_rows(triads, iv_meta(), lambda t, c, s: "value" if c == "targeted" else "none")
    uid = e2.make_unit_id(triads[0].triad_id, triads[0].operator)
    first = rows.index[(rows["unit_id"] == uid) & (rows["condition"] == "targeted")][0]
    rows.loc[first, "gen_value"] = None
    labels = e2.label_table(rows, by_id)
    assert (labels["gen_label"] == "unmatched").sum() == 1
    ev = e2.evaluate(labels, n_boot=200)
    share = ev[ev["pattern"] == "value"]["share"].iloc[0]
    assert share == pytest.approx(np.mean([0.5] + [1.0] * 5))


def test_choose_site_rule_and_ties():
    triads = fx.dev_triads()
    by_id = _by_id(triads)
    frames = [synthetic_rows(triads, iv_meta(k, L, "pos_read", r), lambda t, c, s: "value" if c == "targeted" else "none")
              for k, L, r in (("resid", 5, -1), ("das", 5, 16), ("resid", 3, -1), ("mlp", 3, -1), ("das", 3, 1))]
    ev = e2.evaluate(e2.label_table(pd.concat(frames, ignore_index=True), by_id), n_boot=200)
    choice = e2.choose_site(ev, e2.DEFAULTS["tie_order"], n_secondary=2)
    assert choice["outcome"] == "site"
    assert choice["primary"]["intervention"] == "L3.pos_read.das1"
    assert [s["intervention"] for s in choice["secondary"]] == ["L3.pos_read.resid", "L3.pos_read.mlp"]
    assert all(s["exploratory"] for s in choice["secondary"])
    none = synthetic_rows(triads, iv_meta(), lambda t, c, s: "value")
    ev2 = e2.evaluate(e2.label_table(none, by_id), n_boot=200)
    assert e2.choose_site(ev2, e2.DEFAULTS["tie_order"]) == dict(outcome="none_beats_control", primary=None,
                                                                  secondary=[])


def test_too_few_families_gives_no_interval_and_no_site():
    triads = fx.dev_triads()[:4]
    by_id = _by_id(triads)
    rows = synthetic_rows(triads, iv_meta(), lambda t, c, s: "value" if c == "targeted" else "none")
    ev = e2.evaluate(e2.label_table(rows, by_id), n_boot=200)
    assert ev["lo"].isna().all() and not ev["eligible"].any()


def test_top_sites_orders_by_share_then_layer():
    scores = pd.DataFrame([
        dict(layer=4, position="pos_read", kind="mlp", best_pattern="value", best_share=0.5),
        dict(layer=2, position="pos_update", kind="attn", best_pattern="binding", best_share=0.5),
        dict(layer=2, position="pos_update", kind="resid", best_pattern="value", best_share=0.5),
        dict(layer=0, position="pos_read", kind="resid", best_pattern="value", best_share=0.9),
    ])
    got = [(s["layer"], s["kind"]) for s in e2.top_sites(scores, 3)]
    assert got == [(0, "resid"), (2, "resid"), (2, "attn")]


# --- prereg writing, cost estimate, sealed guard -------------------------------------------------------------------


def test_write_prereg_sites_copies_das_basis_and_refuses_when_frozen(tmp_path, monkeypatch):
    run = tmp_path / "run"
    (run / "das").mkdir(parents=True)
    basis = run / "das" / "L3.pos_read.das1.npy"
    np.save(basis, np.eye(8, 1, dtype=np.float32))
    sites = dict(primary=dict(intervention="L3.pos_read.das1", kind="das", layer=3, position="pos_read", rank=1,
                              das_basis=dict(file=basis.as_posix(), sha256=e2.sha256_file(basis))), secondary=[])
    (run / "sites.yaml").write_text(yaml.safe_dump(sites))
    root = tmp_path / "repo"
    monkeypatch.setattr(e2, "frozen_by", lambda rel: [])
    path = e2.write_prereg_sites(run, root=root)
    written = yaml.safe_load(path.read_text())
    assert written["primary"]["das_basis"]["file"] == "prereg/das/L3.pos_read.das1.npy"
    iv = e2.frozen_intervention(written, root=root)
    assert iv.id == "L3.pos_read.das1" and tuple(iv.R.shape) == (8, 1)
    np.save(root / "prereg" / "das" / "L3.pos_read.das1.npy", np.zeros((8, 1), dtype=np.float32))
    with pytest.raises(RuntimeError, match="sha256"):
        e2.frozen_intervention(written, root=root)
    monkeypatch.setattr(e2, "frozen_by", lambda rel: ["G1"])
    with pytest.raises(RuntimeError, match="frozen"):
        e2.write_prereg_sites(run, root=root)


def test_estimate_counts_and_rupees():
    cfg = e2.merge_config(yaml.safe_load(open(e2.ROOT / "configs/campaigns/e2_dev_sweep.yaml")))
    est = e2.estimate(cfg, n_layers=36)
    sweep = est["stages"]["sweep"]
    U, P, K = 120, 3, 3
    prep_passes = U * (7 + P + 1)
    assert sweep["passes"] == prep_passes + U * 36 * P * K * 2
    assert sweep["wall_hours"] == pytest.approx(sweep["gpu_hours"] / 3, abs=1e-3)
    assert est["rupees_with_gst"] == pytest.approx(est["rupees_before_gst"] * 1.18, abs=1)
    small = e2.estimate(cfg, n_layers=6)
    assert small["stages"]["sweep"]["passes"] < sweep["passes"]
    assert small["stages"]["test"] == est["stages"]["test"]


def test_e2_files_never_name_the_sealed_folder():
    for rel in ("rc/exp/e2_interchange.py", "configs/campaigns/e2_test.yaml", "configs/campaigns/e2_dev_sweep.yaml"):
        assert NEEDLE not in (e2.ROOT / rel).read_text()
