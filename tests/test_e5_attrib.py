"""E5A: LoRA delta split by group, exact weight switching, triad selection, cost estimate, Pythia CPU smoke."""
from __future__ import annotations

import itertools
import json
import math
from collections import Counter

import pytest

torch = pytest.importorskip("torch")
from e5_common import SMOKE_TRIADS, predictions, smoke_triads, tiny_lora_run, write_jsonl  # noqa: E402
from peft import get_peft_model  # noqa: E402
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, Qwen3Config, Qwen3ForCausalLM  # noqa: E402
from typer.testing import CliRunner  # noqa: E402

from rc.analysis.triad_rule import WORKED_EXAMPLE_PRED  # noqa: E402
from rc.exp import e5_attrib as e5  # noqa: E402
from rc.exp.e4_train import detect_arch, fused_row_mask, lora_config, plan_arms  # noqa: E402
from rc.gen.schema import FactorCell  # noqa: E402

PYTHIA = "pythia-70m-deduped"
PYTHIA_REV = "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c"


def pythia_cached() -> bool:
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache("EleutherAI/pythia-70m-deduped", "config.json", revision=PYTHIA_REV), str)


needs_pythia = pytest.mark.skipif(not pythia_cached(), reason="Pythia-70M not in the local Hugging Face cache")


def tiny(kind):
    torch.manual_seed(0)
    if kind == "neox":
        cfg = GPTNeoXConfig(vocab_size=128, hidden_size=64, num_attention_heads=4, intermediate_size=256,
                            num_hidden_layers=2, max_position_embeddings=64)
        return GPTNeoXForCausalLM(cfg).eval()
    cfg = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=64)
    return Qwen3ForCausalLM(cfg).eval()


def random_lora(model, seed=0):
    arch = detect_arch(model)
    plan = plan_arms(model, arms=["FULL"], rank=2, alpha=4)["FULL"]
    pm = get_peft_model(model, lora_config(plan, arch.layers_path))
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator=g))
    return pm, arch


# ---------------------------------------------------------------- unit tests (no checkpoint download)


@pytest.mark.parametrize("kind", ["neox", "qwen3"])
def test_pieces_sum_to_peft_delta_and_split_fused_rows(kind):
    pm, arch = random_lora(tiny(kind))
    pieces = e5.lora_pieces(pm, arch.family, arch.n_heads)
    by_param: dict = {}
    for p in pieces:
        by_param.setdefault(p.param, []).append(p)
    lora_mods = {n.removeprefix(e5.PEFT_PREFIX) + ".weight": m for n, m in pm.named_modules() if hasattr(m, "lora_A")
                 and "default" in m.lora_A}
    assert set(by_param) == set(lora_mods)
    for param, ps in by_param.items():
        total = sum(p.delta() for p in ps)
        assert torch.allclose(total, lora_mods[param].get_delta_weight("default").float(), atol=1e-6)
        assert all(p.layer is not None for p in ps)
    groups = Counter(p.group for p in pieces)
    assert groups["other"] == 0
    if kind == "neox":
        qkv = [p for p in pieces if p.param.endswith("query_key_value.weight") and p.layer == 0]
        assert sorted(p.group for p in qkv) == ["OV", "QK"]
        qk = next(p for p in qkv if p.group == "QK")
        v_rows = fused_row_mask("gpt_neox", "attention.query_key_value", qk.B.shape[0], arch.n_heads, ["v"])
        assert torch.all(qk.B[v_rows] == 0) and torch.any(qk.B[~v_rows] != 0)
        assert groups == {"QK": 2, "OV": 4, "MLP": 4}
    else:
        assert groups == {"QK": 4, "OV": 4, "MLP": 6}


def test_delta_switch_applies_and_restores_exactly():
    model = tiny("neox")
    original = {k: v.clone() for k, v in model.state_dict().items()}
    pm, arch = random_lora(tiny("neox"))
    pieces = e5.lora_pieces(pm, arch.family, arch.n_heads)
    switch = e5.DeltaSwitch(model, pieces)
    switch.apply(lambda p: p.group == "MLP")
    sd = model.state_dict()
    changed = {k for k in sd if not torch.equal(sd[k], original[k])}
    assert changed and all("mlp" in k for k in changed)
    switch.restore()
    assert all(torch.equal(v, original[k]) for k, v in model.state_dict().items())


def test_test_side_predictions_reproduce_the_worked_example():
    from test_templates_r1 import CASES, REFERENCE

    cells = {name: FactorCell(**{**REFERENCE, **change}) for name, (change, _) in CASES.items()}
    preds = predictions(cells["recipient"], {d: cells[d] for d in ("D1", "D2", "D3")})
    assert {k: tuple(v) for k, v in preds.items()} == WORKED_EXAMPLE_PRED


def test_smoke_triad_fixture_is_current():
    loaded = e5.read_triads(SMOKE_TRIADS)
    raw = smoke_triads()
    normalised = [e5._normalise_triad(r) for r in raw]
    assert len(loaded) == len(normalised)
    for a, b in zip(loaded, normalised):
        assert a["triad_id"] == b["triad_id"]
        assert a["operator"] == b["operator"]
        assert a["predictions"] == b["predictions"]


def test_select_triads_counts_every_exclusion():
    recs = [e5._normalise_triad(r) for r in smoke_triads(4)]
    recs[1] = {**recs[1], "operator": "v-c"}
    recs[2] = {**recs[2], "predictions": {**recs[2]["predictions"], "binding": recs[2]["predictions"]["value"]}}
    kept, wf = e5.select_triads(recs, ["v*3", "v+100"], "value")
    assert [r["triad_id"] for r in kept] == ["smoke-000", "smoke-003"]
    assert wf == Counter(loaded=4, training_operator=1, not_diagnostic=1, selected=2)


def test_heldout_operators_default_to_generator_config():
    cfg = e5.resolve_config({})
    assert e5.heldout_operators(cfg) == ["v*3", "v+100", "v//5", "max(v,c)"]


def test_stitch_selection():
    P = e5.DeltaPiece
    pieces = [P("w", layer, g, None, None, 1.0) for layer in (0, 1, 2) for g in ("QK", "MLP")] + [
        P("u", None, "other", None, None, 1.0)]

    def chosen(mode, layer, group="all"):
        sel = e5._stitch_select(mode, layer, group)
        return sorted((p.layer if p.layer is not None else -1, p.group) for p in pieces if sel(p))

    assert chosen("single", 1) == [(1, "MLP"), (1, "QK")]
    assert chosen("drop", 1) == [(-1, "other"), (0, "MLP"), (0, "QK"), (2, "MLP"), (2, "QK")]
    assert chosen("prefix", 1, "QK") == [(0, "QK"), (1, "QK")]


def test_estimate_counts_without_loading_weights():
    cfg = {"triads": None, "check_tuned": True, "free_generation": True,
           "stitch": {"modes": ["single", "drop"], "groups": ["all"]},
           "cost": {"sec_per_seq": 0.04, "sec_per_decode_step": 0.01, "gen_steps": 4, "rupees_per_gpu_hour": 84.0,
                    "gst": 0.18},
           "dry_run": {"n_checkpoints": 60, "n_triads": 240, "n_layers": 36}}
    est = e5.estimate(cfg)
    assert est["evals_per_checkpoint"] == {"tuned_check": 1, "group_subsets": 15, "stitching": 72}
    assert est["seqs_per_triad"] == 6 and est["decode_steps_per_triad"] == 4
    assert est["total"]["evals"] == 1 + 60 * 88
    assert est["total"]["sequences"] == (1 + 60 * 88) * 240 * 6
    hours = (est["total"]["sequences"] * 0.04 + (1 + 60 * 88) * 240 * 4 * 0.01) / 3600
    assert est["total"]["gpu_hours"] == pytest.approx(hours)
    assert est["total"]["rupees_with_gst"] == pytest.approx(hours * 84 * 1.18)
    print(e5.format_estimate(est))


def test_stitch_fractions_limit_stitching_to_chosen_checkpoints():
    cfg = e5.resolve_config({"stitch": {"fractions": [1.0]}})

    def ckpt(fractions):
        return e5.Checkpoint("BIND-FULL-s0", "BIND", "FULL", 0, 9, fractions, "p", None)

    assert e5.stitches(cfg, ckpt([1.0])) and not e5.stitches(cfg, ckpt([0.5]))
    assert e5.stitches(e5.resolve_config({}), ckpt([0.5]))
    est = e5.estimate({"stitch": {"modes": ["single"], "fractions": [1.0]}, "cost": {"sec_per_seq": 0.04},
                       "dry_run": {"n_checkpoints": 60, "n_stitch_checkpoints": 15, "n_triads": 240, "n_layers": 36}})
    assert est["table"]["group_subsets"]["evals"] == 60 * 15
    assert est["table"]["stitching"]["evals"] == 15 * 36


# ---------------------------------------------------------------- model-backed (Pythia tokenizer and weights)

TINY_SEED = 0


def tiny_loaded():
    """A random 3-layer GPT-NeoX in float64 with Pythia's tokenizer: exact arithmetic, seconds per run."""
    from transformers import AutoTokenizer

    from rc.run.model import ModelCfg, wrap

    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m-deduped", revision=PYTHIA_REV, local_files_only=True)
    torch.manual_seed(TINY_SEED)
    cfg = GPTNeoXConfig(vocab_size=50304, hidden_size=64, num_attention_heads=4, intermediate_size=256,
                        num_hidden_layers=3, max_position_embeddings=1024)
    model = GPTNeoXForCausalLM(cfg).eval().to(torch.float64)
    mc = ModelCfg(name="tiny-neox", hf_id="tiny", revision="0" * 40, tokenizer_revision=PYTHIA_REV,
                  dtype="float64", max_new_tokens=3)
    return wrap(model, tok, mc)


def _cfg(tmp_path, **kw):
    triads = tmp_path / "triads.jsonl"
    write_jsonl(triads, smoke_triads(4))
    return {"model": PYTHIA, "local_files_only": True, "triads": str(triads), "e4_out": str(tmp_path / "e4"),
            "site": {"layer": 1, "kind": "resid", "position": "pos_read"}, "max_new_tokens": 3, **kw}


def _check_attribution(rec):
    for m in e5.METRICS:
        a = rec["attribution"][m]
        if math.isnan(a["total_gain"]):
            continue
        assert sum(g["shapley"] for g in a["groups"].values()) == pytest.approx(a["total_gain"], abs=1e-9)
        assert a["tuned_gain"] == pytest.approx(a["total_gain"] + a["residual_gain"])
        assert a["groups"]["other"]["shapley"] == 0.0 and a["groups"]["other"]["delta_l2"] == 0.0


@needs_pythia
@pytest.mark.parametrize("kind", ["resid", "attn", "mlp"])
def test_cached_instrument_matches_uncached_scoring_and_generation(kind):
    """Scoring and greedy decoding from the patched prompt's KV cache equal rc.run.score and rc.run.generate
    re-running the whole patched prompt."""
    from rc.run.generate import greedy, parse_int
    from rc.run.hooks import assert_no_hooks
    from rc.run.score import continuation_logprobs, rival_ids

    base = tiny_loaded()
    site = e5.Site(1, kind, "pos_read")
    wf: Counter = Counter()
    recs = [e5._normalise_triad(r) for r in smoke_triads(4)]
    triads = e5.prepare(base.tok, recs, site, wf)
    inst = e5.Instrument(triads, site, "value", free_generation=True, max_new_tokens=4)
    for t in triads:
        got = inst.run_triad(base, t)
        src = inst._donor_states(base, t)
        for i in range(3):
            values = sorted({p[i] for p in t.predictions.values()})
            ids = rival_ids(base.tok, {str(v): v for v in values})
            with torch.no_grad(), inst._patch(base, t.position, src[[i] * len(values)]):
                ref = continuation_logprobs(base, t.recipient, [ids[str(v)] for v in values]).tolist()
            assert [got["logprobs"][(i, v)] for v in values] == pytest.approx(ref, rel=1e-6)
            with inst._patch(base, t.position, src[[i]]):
                tokens = greedy(base, t.recipient, 4)
            assert got["answer_tokens"][i] == tokens
            assert got["answers"][i] == parse_int(base.tok.decode(tokens, skip_special_tokens=True))
    assert_no_hooks(base.model)


@needs_pythia
@pytest.mark.parametrize("plant,group", [("mlp1", "MLP"), ("v0", "OV"), ("q2", "QK")])
def test_planted_delta_is_attributed_to_its_group_and_layer(tmp_path, plant, group):
    """The toy-track check on a real HF architecture: a delta planted in one group and layer (including
    the q or v rows of the fused query_key_value) gets share 1, and stitching finds its layer."""
    base = tiny_loaded()
    layer = int(plant[-1])

    def keep(name, rows):
        if f".layers.{layer}." not in name:
            return None
        if plant.startswith("mlp"):
            return torch.ones(rows, dtype=torch.bool) if name.endswith("dense_h_to_4h") else None
        if not name.endswith("query_key_value"):
            return None
        return fused_row_mask("gpt_neox", "attention.query_key_value", rows, base.n_heads, [plant[0]])

    tiny_lora_run(tmp_path / "e4", tiny_loaded(), plant=keep, steps=(2,))
    cfg = _cfg(tmp_path, free_generation=False, stitch={"modes": ["single", "drop", "prefix"], "groups": ["all"]})
    original = {k: v.clone() for k, v in base.model.state_dict().items()}
    summary = e5.run_campaign(cfg, tmp_path / "out", echo=print, base=base)
    assert all(torch.equal(v, original[k]) for k, v in base.model.state_dict().items())
    rec = json.loads((tmp_path / "out" / summary["checkpoints"][0]["result"]).read_text())
    _check_attribution(rec)
    a = rec["attribution"]["tf_margin"]
    assert a["total_gain"] != 0.0
    assert abs(a["residual_gain"]) <= 1e-6 * max(1.0, abs(a["total_gain"]))
    assert a["groups"][group]["share"] == pytest.approx(1.0)
    assert a["groups"][group]["rescue"] == a["total_gain"] == a["groups"][group]["removal"]
    for g in set(e5.GROUPS) - {group}:
        assert a["groups"][g]["shapley"] == 0.0 and a["groups"][g]["delta_l2"] == 0.0
    stitch = rec["stitch"]["all"]
    assert [r["tf_margin"] for r in stitch["single"]] == [a["total_gain"] if i == layer else 0.0 for i in range(3)]
    assert [r["tf_margin"] for r in stitch["drop"]] == [0.0 if i == layer else a["total_gain"] for i in range(3)]
    assert [r["tf_margin"] for r in stitch["prefix"]] == [a["total_gain"] if i >= layer else 0.0 for i in range(3)]


@needs_pythia
def test_pythia_70m_cpu_smoke(tmp_path):
    """Real Pythia-70M weights on CPU, a tiny rank-2 LoRA in E4's checkpoint layout, free generation on."""
    from rc.run.hooks import assert_no_hooks
    from rc.run.model import load

    pythia = load(PYTHIA, local_files_only=True)
    tiny_lora_run(tmp_path / "e4", load(PYTHIA, local_files_only=True), scale=0.05)
    tiny_lora_run(tmp_path / "e4", load(PYTHIA, local_files_only=True), run="BIND-QK-s0", steps=(2,))
    cfg = _cfg(tmp_path, site={"layer": 3, "kind": "resid", "position": "pos_read"},
               stitch={"modes": ["single"], "groups": ["all"]})
    original = {k: v.clone() for k, v in pythia.model.state_dict().items()}
    out = tmp_path / "out"
    summary = e5.run_campaign(cfg, out, echo=print, base=pythia)

    assert pythia.model.state_dict().keys() == original.keys()
    assert all(torch.equal(v, original[k]) for k, v in pythia.model.state_dict().items())
    assert_no_hooks(pythia.model)
    assert summary["waterfall"]["loaded"] == 4 and summary["waterfall"]["scored"] >= 1
    assert [(r["run"], r["step"], r["zero_delta"]) for r in summary["checkpoints"]] == [
        ("BIND-FULL-s0", 0, True), ("BIND-FULL-s0", 2, False)]
    assert summary["n_seqs"] > 0 and summary["sec_per_seq_measured"] > 0
    rec = json.loads((out / summary["checkpoints"][1]["result"]).read_text())
    assert set(rec["subsets"]) == {"+".join(sorted(s)) or "none" for r in range(5)
                                   for s in itertools.combinations(e5.GROUPS, r)}
    _check_attribution(rec)
    a = rec["attribution"]["tf_margin"]
    print("pythia tf_margin:", {k: a[k] for k in ("total_gain", "tuned_gain", "residual_gain")},
          {g: round(v["share"], 3) for g, v in a["groups"].items()})
    assert a["total_gain"] != 0.0 and all(a["groups"][g]["delta_l2"] > 0 for g in ("QK", "OV", "MLP"))
    assert [r["layer"] for r in rec["stitch"]["all"]["single"]] == list(range(6))
    assert set(rec["tuned"]["labels"]) <= {"value", "instruction", "binding", "none", "unmatched"}
    zero = json.loads((out / summary["checkpoints"][0]["result"]).read_text())
    assert zero["n_seqs"] == 0 and zero["attribution"]["tf_margin"]["total_gain"] == 0.0


@needs_pythia
def test_cli_dry_run_reads_checkpoints_and_triads(tmp_path):
    from rc.cli import app

    tiny_lora_run(tmp_path / "e4", tiny_loaded())
    cfg = _cfg(tmp_path, cost={"sec_per_seq": 0.01})
    path = tmp_path / "e5.yaml"
    path.write_text(json.dumps(cfg))
    res = CliRunner().invoke(app, ["e5", "attrib", "--config", str(path), "--out", str(tmp_path / "dry"), "--dry-run"])
    assert res.exit_code == 0, res.output
    est = json.loads((tmp_path / "dry" / "estimate.json").read_text())
    assert est["n_checkpoints"] == 1 and est["n_triads"] == 4 and est["n_layers"] == 6
    assert est["total"]["evals"] == 1 + (1 + 15 + 12)
    assert "total" in res.output and (tmp_path / "dry" / "manifest.json").exists()


@needs_pythia
def test_sha_mismatch_is_refused(tmp_path):
    run_dir = tiny_lora_run(tmp_path / "e4", tiny_loaded(), steps=(2,))
    (run_dir / "checkpoints" / "step_00002" / "e4_arm.json").write_text("{}")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        e5.discover(e5.resolve_config(_cfg(tmp_path)))

