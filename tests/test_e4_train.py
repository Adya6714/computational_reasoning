"""E4 training: checkpoints with sha256, gate check, determinism and the ``rc e4`` CLI on Pythia-70M."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from rc.common.hashing import sha256_file
from rc.exp import e4_train as e4

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "configs" / "campaigns" / "e4_smoke.yaml"
PYTHIA = "EleutherAI/pythia-70m-deduped"
PYTHIA_REV = "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c"


def pythia_cached() -> bool:
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(PYTHIA, "config.json", revision=PYTHIA_REV), str)


needs_pythia = pytest.mark.skipif(not pythia_cached(), reason="Pythia-70M not in the local Hugging Face cache")


@pytest.fixture(scope="module")
def cfg():
    return e4.resolve_config(yaml.safe_load(SMOKE.read_text()))


def _train(cfg, data_arm, module_arm, out):
    loaded = e4._load_base(cfg)
    plan = e4.plan_for(loaded, cfg, arms=[module_arm])[module_arm]
    rows = e4.build_arm(cfg["items"], data_arm, loaded.tok, seed=0)
    model, rec = e4.train_run(loaded, rows, plan, cfg["train"], cfg["checkpoint_fractions"], out, seed=0)
    return loaded, model, rec


@pytest.fixture(scope="module")
def full_run(cfg, tmp_path_factory):
    out = tmp_path_factory.mktemp("bind_full")
    loaded, model, rec = _train(cfg, "BIND", "FULL", out)
    return out, loaded, model, rec


def test_smoke_config_has_runbook_defaults(cfg):
    assert cfg["lora"]["rank"] == 16 and cfg["lora"]["alpha"] == 32
    assert cfg["train"]["lr"] == 1e-4 and cfg["train"]["epochs"] == 3 and cfg["train"]["batch_size"] == 16
    assert cfg["train"]["weight_decay"] == 0.01
    assert cfg["train"]["warmup_fraction"] == 0.03
    assert cfg["train"]["grad_clip"] == 1.0
    assert cfg["train"]["max_steps"] == 10
    assert cfg["checkpoint_fractions"] == [0.0, 0.10, 0.25, 0.50, 1.0]
    assert cfg["gate"]["min_parse_rate"] == 0.98 and cfg["gate"]["max_clean_acc_delta_points"] == 2.0
    assert cfg["determinism"]["steps"] == 50
    assert len(cfg["items"]) == 20


def test_lr_schedule_warmup_then_cosine():
    # 100 steps with 3% warmup -> 3 linear warmup steps reaching 1.0, then cosine decay to 0.
    assert e4._lr_factor(0, 100, 3) == pytest.approx(1 / 3)
    assert e4._lr_factor(1, 100, 3) == pytest.approx(2 / 3)
    assert e4._lr_factor(2, 100, 3) == pytest.approx(1.0)
    assert e4._lr_factor(3, 100, 3) == pytest.approx(1.0)
    assert 0.4 < e4._lr_factor(51, 100, 3) < 0.6
    assert e4._lr_factor(99, 100, 3) < 0.01


def test_checkpoint_steps_and_total_steps():
    assert e4.checkpoint_steps(10, [0, 0.1, 0.25, 0.5, 1.0]) == {0: [0.0], 1: [0.1], 3: [0.25], 5: [0.5], 10: [1.0]}
    assert e4.checkpoint_steps(2, [0, 0.1, 0.25, 0.5, 1.0]) == {0: [0.0, 0.1], 1: [0.25, 0.5], 2: [1.0]}
    assert e4.total_steps(20, 16, 3) == 6
    assert e4.total_steps(20, 16, 3, max_steps=10) == 10
    with pytest.raises(ValueError):
        e4.checkpoint_steps(10, [1.5])


def test_parse_answer():
    opts = ["A", "B"]
    assert e4.parse_answer(" A", opts) == "A"
    assert e4.parse_answer(" B) no", opts) == "B"
    assert e4.parse_answer("\nA.", opts) == "A"
    assert e4.parse_answer(" Alpha", opts) is None
    assert e4.parse_answer(" (A)", opts) is None
    assert e4.parse_answer("", opts) is None


def test_collated_batch_lands_on_model_device():
    import torch

    ids, mask, labels = e4._collate([([1, 2, 3], [4]), ([5], [6, 7])], pad_id=0)
    assert ids.device.type == "cpu"
    cpu_model = torch.nn.Linear(2, 2)
    moved = e4.batch_on_model_device(ids, mask, labels, cpu_model)
    want = next(cpu_model.parameters()).device
    assert all(t.device == want for t in moved)

    meta_model = torch.nn.Linear(2, 2).to("meta")
    meta_batch = e4.batch_on_model_device(*e4._collate([([1, 2], [3])], pad_id=0), meta_model)
    meta_dev = next(meta_model.parameters()).device
    assert meta_dev.type == "meta"
    assert all(t.device == meta_dev for t in meta_batch)

    class _Param:
        device = torch.device("meta")

    class _Mock:
        def parameters(self):
            yield _Param()

    mocked = e4.batch_on_model_device(*e4._collate([([8], [9])], pad_id=0), _Mock())
    assert all(t.device.type == "meta" for t in mocked)


def test_evaluate_clean_parse_rate_is_integer_format():
    import torch

    class Tok:
        pad_token_id = 0
        eos_token_id = 0

        def __call__(self, text, add_special_tokens=False):
            return type("E", (), {"input_ids": [1, 2, 3]})()

        def decode(self, ids, skip_special_tokens=True):
            return self._reply

    class Model(torch.nn.Linear):
        def __init__(self, reply):
            super().__init__(2, 2)
            self.reply = reply

        def generate(self, input_ids, attention_mask, max_new_tokens, do_sample, pad_token_id):
            assert input_ids.device == next(self.parameters()).device
            assert attention_mask.device == input_ids.device
            extra = torch.zeros((1, 1), dtype=input_ids.dtype, device=input_ids.device)
            return torch.cat([input_ids, extra], dim=1)

    items = [{
        "id": "g1",
        "context": "a = 1",
        "question": "What does this program print?",
        "answer": " 40",
        "options": ["40", "41", "42"],
        "entity": "A",
        "entities": ["A", "B", "C"],
    }]

    def run(reply):
        tok = Tok()
        tok._reply = reply
        model = Model(reply)
        return e4.evaluate_clean(model, tok, items, prompt_id="P1")

    outside = run("137")
    assert outside["outputs"][0]["parsed"] == "137"
    assert outside["parse_rate"] == 1.0
    assert outside["outputs"][0]["correct"] is False
    assert outside["accuracy"] == 0.0
    assert outside["outputs"][0]["in_options"] is False
    assert outside["in_options_rate"] == 0.0

    prose = run("Let's walk")
    assert prose["outputs"][0]["parsed"] is None
    assert prose["parse_rate"] == 0.0
    assert prose["accuracy"] == 0.0

    hit = run(" 40")
    assert hit["parse_rate"] == 1.0
    assert hit["accuracy"] == 1.0
    assert hit["in_options_rate"] == 1.0
    assert hit["outputs"][0]["correct"] is True


@pytest.mark.parametrize(
    "parse,acc,base,passed",
    [
        (1.00, 0.50, 0.50, True),
        (0.98, 0.52, 0.50, True),
        (0.97, 0.50, 0.50, False),
        (1.00, 0.53, 0.50, True),   # one-sided: gain > 2 points passes
        (1.00, 0.65, 0.50, True),   # larger clean gain passes
        (1.00, 0.47, 0.50, False),  # drop > 2 points fails
        (1.00, 0.48, 0.50, True),   # drop <= 2 points passes
    ],
)
def test_gate_check_thresholds(parse, acc, base, passed):
    g = e4.gate_check({"parse_rate": parse, "accuracy": acc}, {"parse_rate": 1.0, "accuracy": base})
    assert g["passed"] is passed
    assert g["delta_points"] == pytest.approx((acc - base) * 100)


@needs_pythia
def test_checkpoints_at_fractions_with_sha256(full_run):
    out, _, _, rec = full_run
    assert rec["steps"] == 10 and len(rec["losses"]) == 10
    assert (rec["optimizer"], rec["weight_decay"], rec["warmup_fraction"], rec["grad_clip"], rec["lr_schedule"]) == (
        "AdamW", 0.01, 0.03, 1.0, "linear_warmup_cosine"
    )
    assert rec["trainable_params"] == 786432
    assert [c["step"] for c in rec["checkpoints"]] == [0, 1, 3, 5, 10]
    listed = json.loads((out / "checkpoints.json").read_text())
    assert listed == rec["checkpoints"]
    for c in rec["checkpoints"]:
        d = Path(c["path"])
        assert d.name == f"step_{c['step']:05d}"
        assert {"adapter_model.safetensors", "adapter_config.json", "e4_arm.json"} <= set(c["files"])
        for name, digest in c["files"].items():
            assert sha256_file(d / name) == digest
        assert c["adapter_sha256"] == c["files"]["adapter_model.safetensors"]
    assert len({c["adapter_sha256"] for c in rec["checkpoints"]}) == 5
    assert rec["losses"][-1] < rec["losses"][0]


@needs_pythia
def test_step0_checkpoint_is_the_base_model_and_final_reloads(cfg, full_run):
    import torch
    from peft import PeftModel

    _, loaded, model, rec = full_run
    ids = torch.tensor([loaded.tok(e4.render_clean(cfg["items"][0])).input_ids])
    base = e4._load_base(cfg).model
    with torch.no_grad():
        ref = base(input_ids=ids).logits
        step0 = PeftModel.from_pretrained(e4._load_base(cfg).model, rec["checkpoints"][0]["path"]).eval()
        assert torch.equal(step0(input_ids=ids).logits, ref)
        final = PeftModel.from_pretrained(e4._load_base(cfg).model, rec["checkpoints"][-1]["path"]).eval()
        trained = model(input_ids=ids).logits
        assert torch.allclose(final(input_ids=ids).logits, trained, atol=1e-5)
        assert not torch.allclose(trained, ref, atol=1e-4)


@needs_pythia
def test_qk_arm_keeps_v_rows_zero_after_training(cfg, tmp_path):
    _, model, rec = _train(cfg, "SHUF", "QK", tmp_path)
    assert rec["trainable_params"] == 783360
    plan = json.loads((Path(rec["checkpoints"][-1]["path"]) / "e4_arm.json").read_text())
    assert plan["kept_parts"] == {"attention.query_key_value": ["q", "k"]}
    n = 0
    for name, mod in model.named_modules():
        if name.endswith("attention.query_key_value") and hasattr(mod, "lora_B"):
            w = mod.lora_B["default"].weight
            rows = e4.fused_row_mask("gpt_neox", "attention.query_key_value", w.shape[0], 8, ["q", "k"])
            assert w[~rows].abs().max().item() == 0.0
            assert w[rows].abs().max().item() > 0.0
            n += 1
    assert n == 6


@needs_pythia
def test_gate_check_on_trained_arm(cfg, full_run):
    _, loaded, model, _ = full_run
    base_eval = e4.evaluate_clean(e4._load_base(cfg).model, loaded.tok, cfg["items"])
    arm_eval = e4.evaluate_clean(model, loaded.tok, cfg["items"])
    assert arm_eval["n"] == 20 and len(arm_eval["outputs"]) == 20
    g = e4.gate_check(arm_eval, base_eval)
    print(f"base parse {base_eval['parse_rate']:.3f} acc {base_eval['accuracy']:.3f}; "
          f"BIND-FULL parse {g['parse_rate']:.3f} acc {g['clean_accuracy']:.3f} passed={g['passed']}")
    assert set(g) >= {"parse_rate", "clean_accuracy", "base_clean_accuracy", "delta_points", "passed"}


@needs_pythia
def test_determinism_two_runs_match(cfg, tmp_path):
    result = e4.determinism_check(cfg, tmp_path, steps=10)
    assert result["match"], result
    assert result["adapter_sha256"][0] == result["adapter_sha256"][1]
    assert json.loads((tmp_path / "determinism.json").read_text()) == result


@needs_pythia
def test_cli_params_train_determinism(tmp_path):
    from typer.testing import CliRunner

    from rc.cli import app

    runner = CliRunner()
    res = runner.invoke(app, ["e4", "params", "--config", str(SMOKE), "--out", str(tmp_path / "params")])
    assert res.exit_code == 0, res.output
    assert "783,360" in res.output and "786,432" in res.output and "798,720" in res.output

    out = tmp_path / "train"
    res = runner.invoke(app, ["e4", "train", "--config", str(SMOKE), "--out", str(out)])
    assert res.exit_code == 0, res.output
    print(res.output)
    summary = json.loads((out / "summary.json").read_text())
    names = {r["name"] for r in summary["runs"]}
    assert names == {f"{d}-{m}-s0" for d in e4.DATA_ARMS for m in e4.MODULE_ARMS}
    for r in summary["runs"]:
        assert [c["step"] for c in r["checkpoints"]] == [0, 1, 3, 5, 10]
        assert r["gate"]["passed"] == (r["gate"]["parse_ok"] and r["gate"]["accuracy_ok"])
    assert summary["gates_total"] == 12
    toks = {k: v["prompt_tokens_total"] for k, v in summary["data_arms"].items()}
    assert toks["BIND-s0"] == toks["NEUTRAL-s0"]
    assert 0.0 < summary["data_arms"]["SHUF-s0"]["cue_correct_rate"] < 1.0
    assert "realised correct-cue rate" in res.output
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["end_utc"] is not None and manifest["seeds"] == [0]

    res = runner.invoke(app, ["e4", "determinism", "--config", str(SMOKE), "--out", str(tmp_path / "det"),
                              "--steps", "10"])
    assert res.exit_code == 0, res.output
    assert "MATCH" in res.output
