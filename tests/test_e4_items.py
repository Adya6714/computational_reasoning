"""E4 item converter: train-only filter, validate_items, no overlap with dev/test families."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from rc.cli import app
from rc.exp.e4_train import dense_fractions, expand_grid, fractions_for_run, resolve_config, validate_items
from rc.gen.e4_items import TRAIN_OPERATORS, convert_row, convert_rows, generate_e4_items
from rc.gen.factors import load_config
from rc.gen.items import generate_items
from rc.gen.render import git_commit
from rc.gen.schema import Item
from rc.gen.splits import split_of_family

ROOT = Path(__file__).resolve().parents[1]
E4_QWEN = ROOT / "configs" / "campaigns" / "e4_qwen.yaml"
MODEL = ROOT / "configs" / "models" / "qwen3-4b.yaml"


@pytest.fixture(scope="module")
def train_store(tmp_path_factory: pytest.TempPathFactory):
    from rc.gen.align import load_tokenizer, tokenizer_spec

    out = tmp_path_factory.mktemp("train")
    hf_id, revision = tokenizer_spec(str(MODEL))
    result = generate_items(
        load_config(),
        "train",
        tok=load_tokenizer(str(MODEL)),
        out_dir=out,
        n_families=4,
        per_family=2,
        seed=0,
        commit=git_commit(),
        traces=False,
        tokenizer_revision=revision,
    )
    assert result.files.get("items") is not None
    return result


def test_converted_items_validate_and_match_oracle(train_store):
    rows = []
    items_path = train_store.files["items"]
    import zstandard

    raw = zstandard.ZstdDecompressor().decompress(items_path.read_bytes()).decode("utf-8")
    for line in raw.splitlines():
        if line.strip():
            rows.append(json.loads(line))
    converted = convert_rows(rows)
    assert converted, "expected at least one kept train item"
    validate_items([
        {k: it[k] for k in ("id", "context", "question", "answer", "options", "entity", "entities")}
        for it in converted
    ])
    for it, raw_row in zip(
        [c for c in (convert_row(r) for r in rows) if c is not None],
        [r for r in rows if convert_row(r) is not None],
    ):
        item = Item.model_validate(
            raw_row if "program" in raw_row else {k: raw_row[k] for k in raw_row if k not in ("role", "triad_id", "rivals")}
        )
        assert it["oracle"] == item.program.answer
        assert it["answer"].strip() == str(item.program.answer)
        assert it["entity"] == item.cell.queried
        assert it["entities"] == list(item.cell.keys)
        assert it["match_key"] == item.family_id
        assert item.cell.operator in TRAIN_OPERATORS
        assert item.cell.note in ("none", "stale_wrong")
        assert split_of_family(it["match_key"]) == "train"


def test_zero_overlap_with_dev_and_test_families(train_store):
    from rc.gen.splits import read_zstd_jsonl

    rows = read_zstd_jsonl(train_store.files["items"])
    converted = convert_rows(rows)
    for it in converted:
        assert split_of_family(it["match_key"]) == "train"
        assert "dev" not in it["match_key"] and "test" not in it["id"]


def test_train_operators_constant():
    assert TRAIN_OPERATORS == frozenset({"v-c", "v+c"})


def test_refuses_dev_path(tmp_path):
    bad = tmp_path / "dev" / "items.jsonl"
    bad.parent.mkdir(parents=True)
    bad.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-train"):
        generate_e4_items(bad, tmp_path / "train" / "e4_items.jsonl")


def test_cli_dry_run_and_write(train_store, tmp_path):
    runner = CliRunner()
    dry = runner.invoke(app, ["gen", "e4-items", "--dry-run", "--items", str(train_store.files["items"])])
    assert dry.exit_code == 0, dry.output
    assert "Rs 0" in dry.output
    out = tmp_path / "train" / "e4_items.jsonl"
    res = runner.invoke(
        app,
        ["gen", "e4-items", "--split", "train", "--items", str(train_store.files["items"]), "--out", str(out)],
    )
    assert res.exit_code == 0, res.output
    assert out.is_file()
    items = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    validate_items(items)


def test_e4_qwen_grid_is_thirty_three_runs():
    cfg = resolve_config(yaml.safe_load(E4_QWEN.read_text(encoding="utf-8")))
    runs = expand_grid(cfg)
    assert len(runs) == 33
    dense = cfg["checkpoint_dense"]
    assert dense["data_arm"] == "BIND" and dense["module_arm"] == "FULL" and int(dense["seed"]) == 0
    assert float(dense["every"]) == 0.02
    assert fractions_for_run(cfg, "BIND", "FULL", 0) == dense_fractions(0.02)
    assert fractions_for_run(cfg, "BIND", "FULL", 1) == list(cfg["checkpoint_fractions"])
    full = [r for r in runs if r.get("block") == "full" or r["module_arm"] == "FULL"]
    restricted = [r for r in runs if r["module_arm"] in ("QK", "OV", "MLP")]
    assert len(full) == 15
    assert len(restricted) == 18
    assert {r["data_arm"] for r in restricted} == {"BIND", "NEUTRAL"}
    assert {r["seed"] for r in restricted} == {0, 1, 2}
    assert {r["seed"] for r in full} == {0, 1, 2, 3, 4}
    # Method-1 needs BIND and NEUTRAL paired within each restricted arm and seed.
    for module in ("QK", "OV", "MLP"):
        for seed in (0, 1, 2):
            arms = {r["data_arm"] for r in restricted if r["module_arm"] == module and r["seed"] == seed}
            assert arms == {"BIND", "NEUTRAL"}
    # Launched list equals the grid (not the 3x4x5 = 60 cartesian product).
    assert len(runs) != len(cfg["data_arms"]) * len(cfg["module_arms"]) * len(cfg["seeds"])


def test_e4_train_dry_run_prints_thirty_three():
    runner = CliRunner()
    res = runner.invoke(app, ["e4", "train", "--config", str(E4_QWEN), "--dry-run"])
    assert res.exit_code == 0, res.output
    assert "33 runs" in res.output
    assert "GPU hours" in res.output or "hours" in res.output.lower()
    assert "Rs" in res.output
