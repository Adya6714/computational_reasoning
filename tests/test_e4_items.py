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


def test_e4_qwen_grid_run_order():
    cfg = resolve_config(yaml.safe_load(E4_QWEN.read_text(encoding="utf-8")))
    runs = expand_grid(cfg)
    names = [f"{r['data_arm']}-{r['module_arm']}-s{r['seed']}" for r in runs]
    expected_full = []
    for seed in (0, 1, 2):
        expected_full.append(f"BIND-FULL-s{seed}")
        expected_full.append(f"NEUTRAL-FULL-s{seed}")
    for seed in (0, 1, 2):
        expected_full.append(f"SHUF-FULL-s{seed}")
    for seed in (3, 4):
        expected_full.append(f"BIND-FULL-s{seed}")
        expected_full.append(f"NEUTRAL-FULL-s{seed}")
        expected_full.append(f"SHUF-FULL-s{seed}")
    expected_restricted = []
    for data in ("BIND", "NEUTRAL"):
        for module in ("QK", "OV", "MLP"):
            for seed in (0, 1, 2):
                expected_restricted.append(f"{data}-{module}-s{seed}")
    assert names == expected_full + expected_restricted
    assert len(names) == 33
    assert len(set(names)) == 33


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


@pytest.fixture(scope="module")
def dev_store(tmp_path_factory: pytest.TempPathFactory):
    from rc.gen.align import load_tokenizer, tokenizer_spec

    out = tmp_path_factory.mktemp("dev_gate_src")
    hf_id, revision = tokenizer_spec(str(MODEL))
    cfg = yaml.safe_load((ROOT / "configs" / "gen" / "tier1_short_v2.yaml").read_text(encoding="utf-8"))
    result = generate_items(
        cfg,
        "dev",
        tok=load_tokenizer(str(MODEL)),
        out_dir=out,
        n_families=8,
        per_family=6,
        seed=303,
        commit=git_commit(),
        traces=False,
        tokenizer_revision=revision,
    )
    assert result.files.get("items") is not None
    return result


def test_dev_gate_items_are_cue_free_capped_and_disjoint(dev_store, tmp_path):
    from rc.gen.e4_items import convert_rows, generate_e4_items
    from rc.gen.splits import read_zstd_jsonl

    rows = read_zstd_jsonl(dev_store.files["items"])
    converted = convert_rows(rows, split="dev")
    assert converted, "expected kept dev gate candidates"
    families = sorted({it["match_key"] for it in converted})
    held = families[:1]
    units_path = tmp_path / "dev_v2" / "e2_units" / "triads_e2.jsonl"
    units_path.parent.mkdir(parents=True)
    units_path.write_text("".join(json.dumps({"family_id": fid}) + "\n" for fid in held), encoding="utf-8")
    out = tmp_path / "dev_v2" / "e4_gate_items.jsonl"
    n = min(12, max(1, len([it for it in converted if it["match_key"] not in set(held)])))
    result = generate_e4_items(
        dev_store.files["items"], out, split="dev", n=n, seed=303, e2_units=units_path,
    )
    assert result["n_out"] == n
    items = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    validate_items(items)
    gate_families = {it["match_key"] for it in items}
    assert gate_families.isdisjoint(set(held))
    for it in items:
        assert "[CUE:" not in it["context"]
        assert split_of_family(it["match_key"]) == "dev"
        assert set(it) >= {"id", "context", "question", "answer", "options", "entity", "entities", "match_key"}
    again = generate_e4_items(
        dev_store.files["items"], tmp_path / "dev_v2" / "e4_gate_items_b.jsonl",
        split="dev", n=n, seed=303, e2_units=units_path,
    )
    assert [it["id"] for it in again["items"]] == [it["id"] for it in result["items"]]
    train_out = tmp_path / "train_v2" / "e4_gate_items.jsonl"
    with pytest.raises(ValueError, match="training"):
        generate_e4_items(dev_store.files["items"], train_out, split="dev", n=n, seed=303, e2_units=units_path)
    with pytest.raises(ValueError, match="--n"):
        generate_e4_items(dev_store.files["items"], out, split="dev", seed=303, e2_units=units_path)


def test_cli_dev_gate_requires_n_and_writes(dev_store, tmp_path):
    from rc.gen.e4_items import convert_rows
    from rc.gen.splits import read_zstd_jsonl

    rows = read_zstd_jsonl(dev_store.files["items"])
    converted = convert_rows(rows, split="dev")
    families = sorted({it["match_key"] for it in converted})
    units_path = tmp_path / "units.jsonl"
    units_path.write_text(json.dumps({"family_id": families[0]}) + "\n", encoding="utf-8")
    runner = CliRunner()
    missing_n = runner.invoke(
        app,
        ["gen", "e4-items", "--split", "dev", "--items", str(dev_store.files["items"]),
         "--out", str(tmp_path / "dev_v2" / "e4_gate_items.jsonl")],
    )
    assert missing_n.exit_code != 0
    n = min(8, len([it for it in converted if it["match_key"] != families[0]]))
    out = tmp_path / "dev_v2" / "e4_gate_items.jsonl"
    res = runner.invoke(
        app,
        ["gen", "e4-items", "--split", "dev", "--n", str(n), "--seed", "303",
         "--items", str(dev_store.files["items"]), "--e2-units", str(units_path), "--out", str(out)],
    )
    assert res.exit_code == 0, res.output
    items = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(items) == n
    validate_items(items)


def test_e4_qwen_eval_items_path_and_header_commands():
    text = E4_QWEN.read_text(encoding="utf-8")
    cfg = yaml.safe_load(text)
    assert cfg["eval_items"] == "../../store/dev_v2/e4_gate_items.jsonl"
    assert "store/train_v2/e4_items.jsonl" in cfg["items"]
    assert "--split dev" in text
    assert "e4_gate_items.jsonl" in text
    assert "--n 500" in text


def test_trainer_uses_eval_items_for_base_and_per_arm_gates(tmp_path, monkeypatch):
    from rc.exp import e4_train as e4

    train_items = [
        {
            "id": "train-1",
            "context": "a = 1",
            "question": "What does this program print? Reply with the integer only.",
            "answer": " 1",
            "options": ["1", "2", "3"],
            "entity": "A",
            "entities": ["A", "B", "C"],
        },
        {
            "id": "train-2",
            "context": "a = 2",
            "question": "What does this program print? Reply with the integer only.",
            "answer": " 2",
            "options": ["1", "2", "3"],
            "entity": "B",
            "entities": ["A", "B", "C"],
        },
    ]
    gate_items = [
        {
            "id": "gate-1",
            "context": "b = 3",
            "question": "What does this program print? Reply with the integer only.",
            "answer": " 3",
            "options": ["1", "2", "3"],
            "entity": "C",
            "entities": ["A", "B", "C"],
        }
    ]
    train_path = tmp_path / "train_v2" / "e4_items.jsonl"
    gate_path = tmp_path / "dev_v2" / "e4_gate_items.jsonl"
    train_path.parent.mkdir()
    gate_path.parent.mkdir()
    train_path.write_text("".join(json.dumps(it) + "\n" for it in train_items), encoding="utf-8")
    gate_path.write_text("".join(json.dumps(it) + "\n" for it in gate_items), encoding="utf-8")

    seen: list[list[str]] = []

    class Dummy:
        model = object()
        tok = object()
        cfg = type("C", (), {"device": "cpu"})()

    def fake_eval(model, tok, items, max_new_tokens=4, device="cpu", prompt_id="P1"):
        seen.append([it["id"] for it in items])
        return {
            "n": len(items),
            "parse_rate": 1.0,
            "accuracy": 1.0,
            "outputs": [{"id": it["id"], "text": it["answer"], "parsed": it["answer"].strip(), "correct": True} for it in items],
        }

    monkeypatch.setattr(e4, "_load_base", lambda cfg: Dummy())
    plan = e4.ArmPlan("FULL", 16, 32.0, [], {}, [], 1, 1)
    monkeypatch.setattr(e4, "plan_for", lambda loaded, cfg, arms=None: {"FULL": plan})
    monkeypatch.setattr(e4, "format_plan", lambda plans: "plan")
    monkeypatch.setattr(e4, "build_arm", lambda items, arm, tok, seed=0, prompt_id="P1": [dict(it, prompt="p") for it in items])
    monkeypatch.setattr(e4, "cue_stats", lambda rows, tok: {"cue_correct_rate": None, "cue_correct_count": None, "cue_total": 0})
    monkeypatch.setattr(e4, "train_run", lambda *a, **k: (object(), {"steps": 1, "checkpoints": []}))
    monkeypatch.setattr(e4, "evaluate_clean", fake_eval)
    monkeypatch.setattr(e4, "e4_run_complete", lambda run_dir: False)
    monkeypatch.setattr(e4, "write_e4_metrics", lambda run_dir, rec: None)
    monkeypatch.setattr(e4, "fractions_for_run", lambda cfg, d, m, s: [1.0])

    cfg = {
        "items": str(train_path),
        "eval_items": str(gate_path),
        "gate": {"max_new_tokens": 8, "min_parse_rate": 0.98, "max_clean_acc_delta_points": 2.0},
        "grid": {"full": {"data_arms": ["BIND"], "module_arms": ["FULL"], "seeds": [0]}},
        "lora": {"dropout": 0.0},
        "train": {"max_steps": 1},
        "prompt_id": "P1",
        "seeds": [0],
        "data_arms": ["BIND"],
        "module_arms": ["FULL"],
        "checkpoint_fractions": [1.0],
    }
    out = tmp_path / "out"
    out.mkdir()
    summary = e4.run_campaign(cfg, out, echo=lambda _line: None)
    assert seen, "evaluate_clean was not called"
    assert all(ids == ["gate-1"] for ids in seen)
    assert all("train-1" not in ids and "train-2" not in ids for ids in seen)
    assert len(seen) == 2  # base plus one arm
    assert summary["runs"][0]["eval"]["outputs"][0]["id"] == "gate-1"
