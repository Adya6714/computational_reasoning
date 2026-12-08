"""Post-training label shares, CMAP cost, adapter flag, and a Pythia-70M CPU smoke test."""
from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from rc.analysis import post_training as pt
from rc.analysis.triad_rule import LABELS
from rc.cli import app
from rc.exp import e2_interchange as e2

FAMILIES = [f"f{i:02d}" for i in range(6)]


def grid(arm, seed, pattern, families=FAMILIES, per=2, direction="within"):
    rows = []
    for fam in families:
        for u in range(per):
            label = pattern if isinstance(pattern, str) else pattern(fam, u)
            rows.append(dict(arm=arm, seed=seed, family_id=fam, unit_id=f"{fam}.{u}", label=label,
                             direction=direction))
    return rows


def half_value(_fam, u):
    return "value" if u == 0 else "none"


def none_or_unmatched(_fam, u):
    return "none" if u == 0 else "unmatched"


def call(rows, **kwargs):
    settings = dict(n_boot=200, seed=0, min_families=5, margin=pt.PROPOSED_MARGIN)
    settings.update(kwargs)
    return pt.summarize(rows, **settings)["hypothesis"]


def test_family_mean_share_weights_families_equally_and_keeps_unmatched():
    labels = ["value", "value", "value", "none"]
    families = ["a", "a", "a", "b"]
    assert pt.family_mean_share(labels, families, "value") == pytest.approx(0.5)
    dist = pt.label_distribution(["value", "unmatched"], ["a", "a"])
    assert dist["shares"]["value"] == pytest.approx(0.5)
    assert dist["shares"]["unmatched"] == pytest.approx(0.5)
    assert abs(sum(dist["shares"].values()) - 1) < 1e-9
    assert set(dist["shares"]) == set(LABELS)


def test_hpt1_same_pattern_stronger_on_bind_only():
    rows = (
        grid("base", None, half_value)
        + grid("BIND", 0, "value")
        + grid("SHUF", 0, half_value)
        + grid("NEUTRAL", 0, half_value)
    )
    got = call(rows)
    assert got["supported"] == "H-PT1"
    assert got["H-PT1"] and not got["H-PT2"] and not got["H-PT3"]
    assert got["blocked_by"] == []
    wide = call(rows, margin=0.6)
    assert wide["supported"] == "H-PT3"


def test_hpt2_pattern_switch_tied_to_bind():
    rows = (
        grid("base", None, "none")
        + grid("BIND", 0, "value")
        + grid("SHUF", 0, "none")
        + grid("NEUTRAL", 0, "none")
    )
    got = call(rows)
    assert got["supported"] == "H-PT2"
    assert got["detail"]["base_primary"] == "none"
    assert got["detail"]["bind_primary"] == "value"


def test_hpt3_when_every_label_matches_base():
    rows = grid("base", None, "none") + grid("BIND", 0, "none")
    got = call(rows)
    assert got["supported"] == "H-PT3"
    assert not got["H-PT1"] and not got["H-PT2"]


def test_shift_shared_with_shuf_is_inconclusive():
    rows = (
        grid("base", None, "none")
        + grid("BIND", 0, "value")
        + grid("SHUF", 0, "value")
        + grid("NEUTRAL", 0, "none")
    )
    assert call(rows)["supported"] == "inconclusive"


def test_stronger_none_and_format_collapse_are_not_hpt1():
    stronger_none = (
        grid("base", None, none_or_unmatched)
        + grid("BIND", 0, "none")
        + grid("SHUF", 0, none_or_unmatched)
        + grid("NEUTRAL", 0, none_or_unmatched)
    )
    assert call(stronger_none)["supported"] == "inconclusive"
    collapsed = (
        grid("base", None, "none")
        + grid("BIND", 0, "unmatched")
        + grid("SHUF", 0, "none")
        + grid("NEUTRAL", 0, "none")
    )
    assert call(collapsed)["supported"] == "inconclusive"


def test_too_few_families_and_missing_shuf_do_not_support():
    small = (
        grid("base", None, half_value, families=FAMILIES[:3])
        + grid("BIND", 0, "value", families=FAMILIES[:3])
        + grid("SHUF", 0, half_value, families=FAMILIES[:3])
        + grid("NEUTRAL", 0, half_value, families=FAMILIES[:3])
    )
    assert call(small)["supported"] == "inconclusive"
    missing = grid("base", None, half_value) + grid("BIND", 0, "value") + grid("NEUTRAL", 0, half_value)
    assert call(missing)["supported"] == "inconclusive"


def test_two_seeds_require_the_paired_seed_interval():
    rows = []
    for seed in (0, 1):
        rows += grid("BIND", seed, "value") + grid("SHUF", seed, half_value) + grid("NEUTRAL", seed, half_value)
    rows += grid("base", None, half_value)
    assert call(rows)["supported"] == "H-PT1"
    rows += grid("BIND", 2, half_value) + grid("SHUF", 2, half_value) + grid("NEUTRAL", 2, half_value)
    assert call(rows)["supported"] == "inconclusive"


def test_cmap_direction_does_not_change_the_within_verdict():
    rows = grid("base", None, "none") + grid("BIND", 0, "none")
    rows += grid("BIND", 0, "value", direction="base_into_trained")
    got = pt.summarize(rows, n_boot=50, min_families=5)
    assert got["hypothesis"]["supported"] == "H-PT3"
    assert "base_into_trained" in got["by_direction"]
    assert "BIND-s0" in got["by_direction"]["base_into_trained"]["distributions"]


def test_records_round_trip_and_reject_bad_rows(tmp_path):
    path = tmp_path / "labels.jsonl"
    pt.dump_records(path, grid("base", None, "value", families=["f00"], per=1))
    assert pt.load_records([path])[0]["seed"] is None
    with pytest.raises(FileExistsError):
        pt.dump_records(path, grid("base", None, "value", families=["f00"], per=1))
    with pytest.raises(ValueError):
        pt.normalize(dict(arm="BIND", seed=None, family_id="f", unit_id="u", label="value"))
    with pytest.raises(ValueError):
        pt.summarize(grid("base", None, "value") + grid("base", None, "value"), n_boot=10)


def test_from_e2_rows_keeps_targeted_free_generation_labels():
    rows = [
        dict(condition="targeted", gen_label="value", family_id="f", unit_id="u"),
        dict(condition="clean", gen_label="none", family_id="f", unit_id="u"),
    ]
    tagged = pt.from_e2_rows(rows, arm="SHUF", seed=3)
    assert tagged == [dict(arm="SHUF", seed=3, family_id="f", unit_id="u", label="value", direction="within")]


def test_trained_minus_base_interval_is_above_zero():
    rows = grid("base", None, "none") + grid("BIND", 0, "instruction")
    summary = pt.summarize(rows, n_boot=200, min_families=5)
    diff = summary["by_direction"]["within"]["trained_minus_base"]["BIND-s0"]["instruction"]
    assert diff["estimate"] == pytest.approx(1.0)
    assert diff["interval_ok"] and diff["lo"] > 0


def test_load_model_routes_adapter(monkeypatch):
    seen = {}

    def load_cfg(name, **overrides):
        return {"name": name, **overrides}

    def load(cfg, local_files_only=False):
        seen["load"] = local_files_only
        return "base"

    def load_adapter(cfg, path, local_files_only=False):
        seen["adapter"] = (path, local_files_only)
        return "tuned"

    monkeypatch.setattr("rc.run.model.load_cfg", load_cfg)
    monkeypatch.setattr("rc.run.model.load", load)
    monkeypatch.setattr("rc.run.model.load_adapter", load_adapter)
    assert e2.load_model({"model": "pythia-70m-deduped", "local_files_only": True}) == "base"
    assert seen["load"] is True
    assert e2.load_model({"model": "pythia-70m-deduped", "adapter": "ckpt", "local_files_only": True}) == "tuned"
    assert seen["adapter"] == ("ckpt", True)


def test_every_e2_command_accepts_adapter():
    for name in ("units", "sweep", "localize", "write-sites", "test", "estimate", "cmap"):
        result = CliRunner().invoke(e2.app, [name, "--help"])
        assert result.exit_code == 0, result.output
        assert "--adapter" in result.output


def test_cmap_cost_scales_with_units_and_adds_gst():
    cfg = e2.merge_config({"cost": {"n_test_units": 10}})
    one = e2.estimate_cmap(cfg)
    two = e2.estimate_cmap(cfg, n_units=20)
    assert one["stages"]["cmap"]["passes"] >= 2 * 10 * 4
    assert two["stages"]["cmap"]["passes"] == 2 * one["stages"]["cmap"]["passes"]
    assert one["assumptions"]["n_directions"] == 2
    assert one["assumptions"]["one_checkpoint"] is True
    assert one["rupees_with_gst"] == pytest.approx(one["rupees_before_gst"] * 1.18, abs=1)


def test_cmap_and_sweep_dry_run_do_not_load_a_model(tmp_path, monkeypatch):
    def boom(cfg):
        raise AssertionError("model loaded")

    monkeypatch.setattr(e2, "load_model", boom)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    cfg = tmp_path / "c.yaml"
    cfg.write_text("experiment: e2\nmodel: pythia-70m-deduped\ndevice: cpu\ncost:\n  n_test_units: 4\n")
    dry = CliRunner().invoke(e2.app, ["cmap", "--config", str(cfg), "--out", str(tmp_path / "o"),
                                      "--adapter", str(adapter), "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert "cmap" in dry.output and "Rs" in dry.output
    assert "one E4 checkpoint" in dry.output
    assert not (tmp_path / "o").exists()
    sweep = CliRunner().invoke(
        e2.app, ["sweep", "--config", str(e2.ROOT / "configs" / "campaigns" / "e2_smoke.yaml"),
                 "--out", str(tmp_path / "sweep"), "--adapter", str(adapter), "--dry-run"],
    )
    assert sweep.exit_code == 0, sweep.output
    assert "one E4 checkpoint" in sweep.output


def test_analyse_post_training_dry_run_is_free(tmp_path):
    path = tmp_path / "labels.jsonl"
    pt.dump_records(path, grid("base", None, "none") + grid("BIND", 0, "none"))
    dry = CliRunner().invoke(app, ["analyse", "post-training", "--labels", str(path), "--out", str(tmp_path / "o"),
                                   "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert "gpu_hours=0.00" in dry.output
    assert not (tmp_path / "o").exists()
    scored = CliRunner().invoke(app, ["analyse", "post-training", "--labels", str(path), "--out", str(tmp_path / "out")])
    assert scored.exit_code == 0, scored.output
    assert "supported: H-PT3" in scored.output
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["hypothesis"]["supported"] == "H-PT3"
    assert summary["status"] == "proposed"


def _pythia():
    from rc.run import model

    try:
        return model.load("pythia-70m-deduped", local_files_only=True)
    except OSError as exc:
        pytest.skip(f"pythia-70m-deduped is not in the local cache: {exc}")


def test_cmap_pythia_smoke_labels_match_the_triad_rule(tmp_path):
    """One worked-example triad, one site, both patch directions, on a real Pythia-70M forward."""
    import e2_fixture as fx
    import torch
    from peft import LoraConfig, get_peft_model

    from rc.analysis.triad_rule import label_triad
    from rc.run import hooks, model

    base = _pythia()
    raw = _pythia()
    peft_model = get_peft_model(
        raw.model, LoraConfig(r=4, lora_alpha=8, target_modules=["query_key_value"], task_type="CAUSAL_LM"),
    )
    for name, param in peft_model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.ones_(param)
    adapter = tmp_path / "adapter"
    peft_model.save_pretrained(adapter)
    trained = model.load_adapter("pythia-70m-deduped", adapter, local_files_only=True)
    triad = fx.dev_triads()[0]
    iv = e2.Intervention("resid", 0, "pos_pre_answer")
    summary = e2.run_cmap(
        base, trained, [triad], iv, tmp_path / "cmap", arm="BIND", seed=0, adapter=str(adapter),
        max_new_tokens=4, log=lambda _s: None,
    )
    assert set(summary["directions"]) == set(e2.CMAP_DIRECTIONS)
    assert all(block["n_aligned"] == 1 for block in summary["directions"].values())
    preds = e2._predictions(triad)
    records = pt.load_records([tmp_path / "cmap" / "labels.jsonl"])
    assert len(records) == 2
    for record in records:
        assert record["label"] in LABELS
        assert record["label"] == label_triad(record["gen_values"], preds)
        assert record["arm"] == "BIND" and record["seed"] == 0
        assert record["direction"] in e2.CMAP_DIRECTIONS
    hooks.assert_no_hooks(base.model)
    hooks.assert_no_hooks(trained.model)
