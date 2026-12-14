"""AG unit + tiny-model non-stub e2e tests (CPU only)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from rc.cli import app
from rc.exp.phase1 import ag
from rc.exp.phase1 import common as c
from rc.exp.phase1.tiny import TinyAgModel, qwen3_tiny


def test_feasibility_and_plan():
    feas = ag.feasibility_report()
    assert feas["download_gb"] == 57.0
    assert feas["min_gpu_gb_practical"] == 80
    assert feas["min_gpu_gb_with_lazy"] == 40
    assert feas["circuit_tracer_pin"] == c.CIRCUIT_TRACER_PIN
    assert feas["does_not_start_campaign"] is True
    assert "--feasibility-run" in feas["feasibility_command"]
    assert "40-graph" in feas["feasibility_command"]
    plan = ag.dry_run(n_graphs=40)
    assert plan["n_cells"] == 7  # 6 buckets + intervene
    assert plan["estimate"]["forwards"] > 0
    assert "primary_contrast" in plan


def test_ag_cli_feasibility_prints_only(tmp_path: Path):
    runner = CliRunner()
    res = runner.invoke(app, ["phase1", "ag", "--feasibility", "--out", str(tmp_path / "ag")])
    assert res.exit_code == 0, res.output
    assert "--feasibility-run" in res.output
    assert not (tmp_path / "ag" / "rows.parquet").exists()


def test_build_ag_input_manifest_family_disjoint():
    recs = []
    follow = {}
    for i in range(80):
        pid = f"p{i}"
        fam = f"fam{i}"
        follow[pid] = 1 if i % 4 else 0
        for role in ("dead", "live"):
            recs.append(
                {
                    "pair_id": pid,
                    "pair_role": role,
                    "v": 7,
                    "baseline": 1,
                    "item": {
                        "item_id": f"{pid}_{role}",
                        "family_id": fam,
                        "program": {"text": f"x={i}\nprint(x)\n"},
                    },
                }
            )
    man = ag.build_ag_input_manifest(recs, dpo_follow=follow, n_graphs=12, n_held_out=20)
    assert man["n_graphs"] == 12
    assert man["n_held_out"] == 20
    assert man["family_overlap"] == []
    assert man["synthetic"] is False
    disc = {p["family_id"] for p in man["prompts"]}
    held = {h["family_id"] for h in man["held_out"]}
    assert not (disc & held)
    assert all(h.get("dpo_follow") is not None for h in man["held_out"])


def test_ag_feasibility_only_exercises_intervene(tmp_path: Path):
    loaded = qwen3_tiny(n_layers=2, d_model=32, n_heads=4, n_kv=2, seed=2)
    model = TinyAgModel(loaded)
    lines = {"condition": 2, "assign": 3, "read": 4}
    # Distinct program texts so TinyAgModel salts yield a nonzero contrast.
    ignored_text = "x = 1\nif False:\n    x = 7\nprint(x)\n"
    followed_text = "x = 2\nif False:\n    x = 9\nprint(x)\n"
    live = "x = 1\nif True:\n    x = 7\nprint(x)\n"
    prompts = [
        ag.AgPrompt("short_live_0", "short_live", live, "famC", {"lines": lines, "v": 7, "baseline": 1}),
        ag.AgPrompt("short_live_1", "short_live", live, "famD", {"lines": lines, "v": 7, "baseline": 1}),
        ag.AgPrompt(
            "embedded_dead_ignored_0",
            "embedded_dead_ignored",
            ignored_text,
            "famA",
            {"lines": lines, "v": 7, "baseline": 1},
        ),
        ag.AgPrompt(
            "embedded_dead_followed_0",
            "embedded_dead_followed",
            followed_text,
            "famB",
            {"lines": lines, "v": 7, "baseline": 1},
        ),
    ]
    result = ag.run_ag_compute(
        {"n_graphs": 4, "feasibility_only": True, "device": "cpu", "n_features": 2},
        tmp_path / "ag_feas",
        model=model,
        prompts=prompts,
        held_out=None,
    )
    assert result["feasibility_only"] is True
    assert result["n_graphs"] == 2  # select_feasibility_prompts → one ignored + one followed
    feas = json.loads((tmp_path / "ag_feas" / "feasibility_only.json").read_text())
    assert feas["held_out_skipped"] is False
    assert feas["exercised"]["ablate"] is True
    assert feas["exercised"]["clamp"] is True
    assert feas["exercised"]["candidate_selection"] is True
    assert feas["exercised"]["embedded_dead_followed"] is True
    assert feas["exercised"]["embedded_dead_ignored"] is True
    rows = pd.read_parquet(tmp_path / "ag_feas" / "rows.parquet")
    assert set(rows["arm"]) >= {"noop", "ablate", "clamp"}
    assert bool(rows.loc[rows["arm"] == "ablate", "intervention_applied"].all())


def test_feature_ranking_and_smoke(tmp_path: Path):
    tops = ag.top_features_at_loci(
        {
            "nodes": [
                {
                    "feature_id": "L18F1",
                    "locus": "assign",
                    "activation": 3.0,
                    "layer": 18,
                    "feature_idx": 1,
                    "position": 4,
                },
                {
                    "feature_id": "L18F2",
                    "locus": "assign",
                    "activation": 1.0,
                    "layer": 18,
                    "feature_idx": 2,
                    "position": 4,
                },
            ]
        }
    )
    assert tops["assign"][0]["feature_id"] == "L18F1"
    cands, audit = ag.candidate_features_separating(
        [{"feature_id": "L18F1", "activation": 2.0, "prompt_id": "ign0"}],
        [{"feature_id": "L18F1", "activation": 0.1, "prompt_id": "fol0"}],
    )
    assert cands[0] == "L18F1"
    assert audit[0]["contrast"] > 0
    assert audit[0]["n_ignored_prompts"] == 1
    smoke = ag.run_cpu_smoke(tmp_path / "ag")
    assert smoke["sanity"]["ok"]
    assert (tmp_path / "ag" / "rows.parquet").is_file()
    assert (tmp_path / "ag" / "graphs" / "index.json").is_file()
    assert len(pd.read_parquet(tmp_path / "ag" / "rows.parquet")) > 0


def test_cli_dry_run_and_smoke(tmp_path: Path):
    runner = CliRunner()
    plan = runner.invoke(app, ["phase1", "ag", "--dry-run", "--out", str(tmp_path / "ag")])
    assert plan.exit_code == 0, plan.output
    smoke = runner.invoke(app, ["phase1", "smoke", "AG", "--out", str(tmp_path / "smoke")])
    assert smoke.exit_code == 0, smoke.output


def test_finish_step_rejects_empty(tmp_path: Path):
    out = tmp_path / "empty"
    out.mkdir()
    from rc.common.manifest import write_manifest

    man = write_manifest(out, {"stage": "AG"})
    with pytest.raises(RuntimeError, match="refused to finish|missing"):
        c.finish_step(out, man, experiment="AG")


def test_ag_tiny_qwen3_e2e_nonstub(tmp_path: Path):
    """Real AG compute path on tiny random Qwen3 (attribute + intervene → non-empty rows)."""
    loaded = qwen3_tiny(n_layers=3, d_model=32, n_heads=4, n_kv=2, seed=3)
    model = TinyAgModel(loaded)
    lines = {"condition": 2, "assign": 3, "read": 4}
    prompts = [
        ag.AgPrompt(
            "short_live_0",
            "short_live",
            "x = 3\nif True:\n    x = 3\nprint(x)\n",
            "f0",
            {"lines": lines},
        ),
        ag.AgPrompt(
            "short_dead_0",
            "short_dead",
            "x = 1\nif False:\n    x = 7\nprint(x)\n",
            "f0",
            {"lines": lines},
        ),
        ag.AgPrompt(
            "embedded_dead_ignored_0",
            "embedded_dead_ignored",
            "x = 1\nif False:\n    x = 7\nprint(x)\n",
            "f1",
            {"lines": lines},
        ),
        ag.AgPrompt(
            "embedded_dead_followed_0",
            "embedded_dead_followed",
            "x = 1\nif False:\n    x = 9\nprint(x)\n",
            "f2",
            {"lines": lines},
        ),
    ]
    held = [
        {
            "pair_id": "h0",
            "family_id": "hfam0",
            "text": "x = 1\nif False:\n    x = 7\nprint(x)\n",
            "lines": lines,
            "v": 7,
            "baseline": 1,
        },
        {
            "pair_id": "h1",
            "family_id": "hfam1",
            "text": "x = 2\nif False:\n    x = 5\nprint(x)\n",
            "lines": lines,
            "v": 5,
            "baseline": 2,
        },
    ]
    result = ag.run_ag(
        {"n_graphs": 4, "n_held_out": 2, "n_features": 2, "device": "cpu"},
        tmp_path / "ag_e2e",
        device="cpu",
        model=model,
        prompts=prompts,
        held_out=held,
    )
    assert "result" in result
    rows = pd.read_parquet(tmp_path / "ag_e2e" / "rows.parquet")
    assert len(rows) > 0
    for col in ("pair_id", "arm", "feature_id", "clean", "intervened", "delta"):
        assert col in rows.columns
    assert (tmp_path / "ag_e2e" / "graphs" / "index.json").is_file()
    assert (tmp_path / "ag_e2e" / "SHA256SUMS").is_file()
    assert set(rows["arm"]) & {"ablate", "clamp", "noop"}
    assert "position_locus" in rows.columns
    assert (rows.loc[rows["arm"].isin(["ablate", "clamp"]), "intervention_applied"]).all()


def test_ag_refuses_missing_held_out(tmp_path: Path):
    loaded = qwen3_tiny(n_layers=2, d_model=32, n_heads=4, n_kv=2, seed=1)
    model = TinyAgModel(loaded)
    lines = {"condition": 2, "assign": 3, "read": 4}
    prompts = [
        ag.AgPrompt(
            "embedded_dead_ignored_0",
            "embedded_dead_ignored",
            "x = 1\nif False:\n    x = 7\nprint(x)\n",
            "famA",
            {"lines": lines},
        ),
        ag.AgPrompt(
            "embedded_dead_followed_0",
            "embedded_dead_followed",
            "x = 1\nif False:\n    x = 7\nprint(x)\n",
            "famB",
            {"lines": lines},
        ),
    ]
    with pytest.raises(RuntimeError, match="held_out"):
        ag.run_ag_compute(
            {"n_graphs": 2, "n_held_out": 1, "n_features": 1, "device": "cpu"},
            tmp_path / "ag_no_held",
            model=model,
            prompts=prompts,
            held_out=None,
        )


def test_require_circuit_tracer_loud():
    # When not installed, require_circuit_tracer raises with pin + transcoder hint.
    try:
        import circuit_tracer  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="circuit-tracer"):
            ag.require_circuit_tracer()


def test_top_features_preserves_index_zero():
    tops = ag.top_features_at_loci(
        {
            "nodes": [
                {
                    "feature_id": "L0F0",
                    "locus": "assign",
                    "activation": 3.0,
                    "layer": 0,
                    "feature_idx": 0,
                    "position": 0,
                }
            ]
        }
    )
    assert tops["assign"][0]["layer"] == 0
    assert tops["assign"][0]["feature_idx"] == 0
    assert tops["assign"][0]["position"] == 0


def test_nodes_without_locus_cannot_rank():
    tops = ag.top_features_at_loci(
        {
            "nodes": [
                {"feature_id": "L1F2", "locus": None, "activation": 9.0, "layer": 1, "feature_idx": 2, "position": 3}
            ]
        }
    )
    assert tops["assign"] == []
    assert tops["guard"] == []


def test_candidate_separating_refuses_empty_contrast():
    with pytest.raises(RuntimeError, match="empty|refusing"):
        ag.candidate_features_separating(
            [{"feature_id": "L1F1", "activation": 0.1}],
            [{"feature_id": "L1F1", "activation": 2.0}],
        )
    with pytest.raises(RuntimeError, match="nonempty ignored and followed"):
        ag.candidate_features_separating([], [{"feature_id": "L1F1", "activation": 1.0}])


def test_summarise_graph_uses_active_features_and_loci(tmp_path: Path):
    import torch

    class _FakeGraph:
        def __init__(self):
            # Two features at pos 0 (assign) and pos 5 (read) after mapping
            self.active_features = torch.tensor([[0, 0, 0], [1, 5, 3], [2, 99, 7]], dtype=torch.long)
            self.selected_features = torch.tensor([0, 1], dtype=torch.long)
            self.activation_values = torch.tensor([2.5, 1.25])

    loaded = qwen3_tiny(n_layers=2, d_model=32, n_heads=4, n_kv=2, seed=0)
    text = "x = 1\nif False:\n    x = 7\nprint(x)\n"
    lines = {"condition": 2, "assign": 3, "read": 4}
    # Force known token sets via annotate path: map pos 0→assign by constructing spans that include 0/5.
    # Use real tokenizer spans then place fake graph positions onto those spans.
    sets = ag.resolve_locus_token_sets(loaded.tok, text, lines, prompt_id="P1b")
    assign_pos = sorted(sets["assign"])[0]
    read_pos = sorted(sets["read"])[0]
    graph = _FakeGraph()
    graph.active_features = torch.tensor([[0, assign_pos, 0], [1, read_pos, 3], [2, 999, 7]], dtype=torch.long)
    summary = ag.summarise_graph_object(
        graph,
        prompt_id="g0",
        bucket="short_dead",
        tok=loaded.tok,
        program_text=text,
        lines=lines,
    )
    assert summary["n_nodes"] == 2  # pos 999 dropped
    assert any(n["locus"] == "assign" and n["feature_idx"] == 0 for n in summary["nodes"])
    assert summary["tops"]["assign"]
    assert summary["tops"]["assign"][0]["layer"] == 0


def test_no_arbitrary_candidate_fallback(tmp_path: Path):
    loaded = qwen3_tiny(n_layers=2, d_model=32, n_heads=4, n_kv=2, seed=1)
    model = TinyAgModel(loaded)
    lines = {"condition": 2, "assign": 3, "read": 4}
    # Only followed bucket → separating contrast fails closed
    prompts = [
        ag.AgPrompt(
            "embedded_dead_followed_0",
            "embedded_dead_followed",
            "x = 1\nif False:\n    x = 7\nprint(x)\n",
            "f1",
            {"lines": lines},
        )
    ]
    with pytest.raises(RuntimeError, match="separating contrast|nonempty ignored"):
        ag.run_ag_compute(
            {"n_graphs": 1, "n_features": 2, "device": "cpu"},
            tmp_path / "ag_nofallback",
            model=model,
            prompts=prompts,
            held_out=[
                {
                    "pair_id": "h0",
                    "family_id": "hx",
                    "text": "x = 1\nif False:\n    x = 7\nprint(x)\n",
                    "lines": lines,
                    "v": 7,
                    "baseline": 1,
                }
            ],
        )


def test_held_out_position_resolved_independently():
    loaded = qwen3_tiny(n_layers=2, d_model=32, n_heads=4, n_kv=2, seed=0)
    item = {
        "pair_id": "h0",
        "text": "x = 1\nif False:\n    x = 7\nprint(x)\n",
        "lines": {"condition": 2, "assign": 3, "read": 4},
    }
    pos, locus = ag.resolve_intervention_position(loaded.tok, item, preferred_locus="assign")
    assert locus == "assign"
    assert isinstance(pos, int) and pos >= 0


def test_circuit_tracer_api_contract_documents_v055():
    contract = ag.circuit_tracer_api_contract()
    assert contract["pin"] == c.CIRCUIT_TRACER_PIN
    assert "active_features" in contract["graph_fields"][0]
    assert contract["intervention_tuple"].startswith("(layer, position, feature_idx, value)")
    assert contract["transcoder_release"] == ag.TRANSCODER_HF
    assert contract["installed"] is False or isinstance(contract["installed_version"], str)


def test_production_manifest_bucket_counts_and_label_provenance():
    path = Path("configs/campaigns/ag_input_manifest.json")
    if not path.is_file():
        pytest.skip("production AG manifest not in repo")
    man = json.loads(path.read_text(encoding="utf-8"))
    assert man["n_graphs"] == 40
    assert man["n_held_out"] == 160
    assert man["family_overlap"] == []
    buckets = {}
    for p in man["prompts"]:
        buckets[p["bucket"]] = buckets.get(p["bucket"], 0) + 1
    assert buckets == {
        "short_live": 7,
        "short_dead": 7,
        "embedded_dead_followed": 7,
        "embedded_dead_ignored": 7,
        "e0_persist": 6,
        "twin_alias": 6,
    }
    assert len({h["pair_id"] for h in man["held_out"]}) == 160
    assert len({h["text"] for h in man["held_out"]}) == 160
    # F5 Olmo labels are stratification, not Qwen observations (documented in limitations).
    lim = " ".join(man.get("limitations") or [])
    assert "dpo_follow" in lim.lower() or "F5" in lim or "DPO" in lim
    prompts, held = ag.load_ag_input_manifest(path)
    ag.assert_discovery_heldout_disjoint(prompts, held)


def test_f5_label_provenance_is_cross_model_stratification():
    man = ag.build_ag_input_manifest(
        [
            {
                "pair_id": f"p{i}",
                "pair_role": role,
                "v": 7,
                "baseline": 1,
                "item": {
                    "item_id": f"{i}_{role}",
                    "family_id": f"fam{i}",
                    "program": {
                        "text": f"x={i}\nif False:\n    x=7\nprint(x)\n",
                        "lines": {"condition": 2, "assign": 3, "read": 4},
                    },
                },
            }
            for i in range(80)
            for role in ("dead", "live")
        ],
        dpo_follow={f"p{i}": (1 if i % 4 else 0) for i in range(80)},
        n_graphs=12,
        n_held_out=20,
    )
    assert man["label_provenance"]["role"] == "cross_model_stratification_only"
    assert "Qwen" in man["label_provenance"]["not"] or "qwen" in man["label_provenance"]["not"].lower()
    assert man["label_provenance"]["intervention_model"] == ag.MODEL_HF
    assert any("NOT observed Qwen" in x or "not observed Qwen" in x.lower() for x in man["limitations"])


def test_select_feasibility_prompts_from_production_manifest():
    """CLI-equivalent selection must not use prompts[:2] (both short_live)."""
    path = Path("configs/campaigns/ag_input_manifest.json")
    if not path.is_file():
        pytest.skip("production AG manifest not in repo")
    prompts, held = ag.load_ag_input_manifest(path)
    assert prompts[0].bucket == "short_live" and prompts[1].bucket == "short_live"
    selected = ag.select_feasibility_prompts(prompts)
    assert len(selected) == 2
    buckets = {p.bucket for p in selected}
    assert buckets == {"embedded_dead_followed", "embedded_dead_ignored"}
    assert selected[0].family_id != selected[1].family_id
    assert all((p.meta or {}).get("lines") for p in selected)
    held_fix = ag.select_feasibility_held_out(held, selected)
    assert len(held_fix) == 1
    assert held_fix[0]["family_id"] not in {p.family_id for p in selected}
    assert held_fix[0].get("lines")


def test_run_ag_feasibility_uses_manifest_cli_selection(tmp_path: Path):
    """Full feasibility path: production manifest + TinyAgModel, no hand-picked prompts."""
    path = Path("configs/campaigns/ag_input_manifest.json")
    if not path.is_file():
        pytest.skip("production AG manifest not in repo")
    loaded = qwen3_tiny(n_layers=2, d_model=32, n_heads=4, n_kv=2, seed=5)
    model = TinyAgModel(loaded)
    result = ag.run_ag(
        {
            "feasibility_only": True,
            "n_graphs": 2,
            "device": "cpu",
            "n_features": 2,
            "ag_input_manifest": str(path),
            "prompt_id": "P1b",
        },
        tmp_path / "ag_prod_feas",
        device="cpu",
        model=model,
    )
    assert "result" in result
    feas = json.loads((tmp_path / "ag_prod_feas" / "feasibility_only.json").read_text())
    assert feas["exercised"]["embedded_dead_followed"] is True
    assert feas["exercised"]["embedded_dead_ignored"] is True
    assert feas["exercised"]["ablate"] is True
    assert feas["exercised"]["clamp"] is True
    assert set(feas["discovery_buckets"]) == {
        "embedded_dead_followed",
        "embedded_dead_ignored",
    }
    rows = pd.read_parquet(tmp_path / "ag_prod_feas" / "rows.parquet")
    assert set(rows["arm"]) >= {"noop", "ablate", "clamp"}
    assert "label_provenance" in feas
    assert (
        "cross-model" in feas["label_provenance"]["dpo_follow"].lower()
        or "Olmo" in feas["label_provenance"]["dpo_follow"]
    )


def test_candidate_aggregation_permutation_invariant():
    """Ranking must not depend on prompt or observation order; missing ≠ zero."""
    ignored = [
        {"feature_id": "L1F1", "activation": 3.0, "prompt_id": "i0"},
        {"feature_id": "L1F1", "activation": 1.0, "prompt_id": "i0"},  # within-prompt max-|act|
        {"feature_id": "L1F2", "activation": 2.0, "prompt_id": "i1"},
        {"feature_id": "L1F1", "activation": 2.5, "prompt_id": "i1"},
        # L1F3 only in ignored — must not get a zero-imputed followed mean
        {"feature_id": "L1F3", "activation": 9.0, "prompt_id": "i0"},
    ]
    followed = [
        {"feature_id": "L1F1", "activation": 0.5, "prompt_id": "f0"},
        {"feature_id": "L1F2", "activation": 1.5, "prompt_id": "f0"},
        {"feature_id": "L1F1", "activation": 0.4, "prompt_id": "f1"},
        {"feature_id": "L1F2", "activation": 0.2, "prompt_id": "f1"},
    ]
    cands_a, audit_a = ag.candidate_features_separating(ignored, followed, k=8)
    cands_b, audit_b = ag.candidate_features_separating(list(reversed(ignored)), list(reversed(followed)), k=8)
    assert cands_a == cands_b
    assert [r["feature_id"] for r in audit_a] == [r["feature_id"] for r in audit_b]
    assert "L1F3" not in cands_a  # one-group only → excluded (missing ≠ 0)
    by_id = {r["feature_id"]: r for r in audit_a}
    # i0 max-|act| for L1F1 is 3.0; mean_ignored = (3.0 + 2.5) / 2
    assert by_id["L1F1"]["mean_ignored"] == pytest.approx(2.75)
    assert by_id["L1F1"]["mean_followed"] == pytest.approx(0.45)
    assert by_id["L1F1"]["n_ignored_prompts"] == 2
    assert by_id["L1F1"]["n_followed_prompts"] == 2
    # Deterministic tie-break: equal contrast → higher mean_ignored, then feature_id
    tied_ign = [
        {"feature_id": "L2F2", "activation": 2.0, "prompt_id": "a"},
        {"feature_id": "L2F1", "activation": 3.0, "prompt_id": "a"},
    ]
    tied_fol = [
        {"feature_id": "L2F2", "activation": 1.0, "prompt_id": "b"},
        {"feature_id": "L2F1", "activation": 2.0, "prompt_id": "b"},
    ]
    # contrast both = 1.0; mean_ignored L2F1=3 > L2F2=2 → L2F1 first
    tied, _ = ag.candidate_features_separating(tied_ign, tied_fol, k=2)
    assert tied[0] == "L2F1"
    assert tied[1] == "L2F2"


def test_token_ids_consistent_across_ag_paths():
    """Attribution / locus / clean / noop / intervene share prepare_ag_input ids."""
    loaded = qwen3_tiny(n_layers=2, d_model=32, n_heads=4, n_kv=2, seed=0)
    model = TinyAgModel(loaded)
    text = "x = 1\nif False:\n    x = 7\nprint(x)\n"
    lines = {"condition": 2, "assign": 3, "read": 4}
    prepared = ag.prepare_ag_input(loaded.tok, text, prompt_id="P1b", model=model)
    rendered = prepared["rendered"]
    ids = list(prepared["ids"])

    graph = ag.attribute_graph(model, rendered)
    assert isinstance(graph, dict) and graph.get("nodes")

    sets = ag.resolve_locus_token_sets(loaded.tok, text, lines, prompt_id="P1b", model=model)
    for locus, span in sets.items():
        assert all(0 <= i < len(ids) for i in span), locus

    pos, locus = ag.resolve_intervention_position(
        loaded.tok,
        {"pair_id": "t0", "text": text, "lines": lines},
        preferred_locus="assign",
        prompt_id="P1b",
        model=model,
    )
    assert locus == "assign"
    assert pos in sets["assign"]
    assert 0 <= pos < len(ids)

    clean = ag.score_prompt_logodds(model, rendered, 7, 1, input_ids=ids)
    noop = ag.intervene_and_score(model, rendered, v=7, baseline=1, interventions=[], input_ids=ids)
    assert clean["log_odds_v_vs_baseline"] == pytest.approx(noop["log_odds_v_vs_baseline"])

    intervened = ag.intervene_and_score(
        model,
        rendered,
        v=7,
        baseline=1,
        interventions=[(0, pos, 0, 0.0)],
        input_ids=ids,
        clean_logodds=float(clean["log_odds_v_vs_baseline"]),
    )
    assert intervened["intervention_applied"] is True
    assert intervened.get("logits_rank", 0) >= 2

    with pytest.raises(RuntimeError, match="silent locus substitution|no token span"):
        ag.resolve_intervention_position(
            loaded.tok,
            {"pair_id": "bad", "text": text, "lines": {"condition": 2, "read": 4}},
            preferred_locus="assign",
            prompt_id="P1b",
            model=model,
        )


def test_attribute_graph_uses_model_attribute_without_ct_package():
    """Package-level CT preferred for ReplacementModel; TinyAgModel uses model.attribute."""
    loaded = qwen3_tiny(n_layers=2, d_model=32, n_heads=4, n_kv=2, seed=1)
    model = TinyAgModel(loaded)
    g = ag.attribute_graph(model, "x = 1\nprint(x)\n")
    assert g["n_nodes"] > 0
    contract = ag.circuit_tracer_api_contract()
    assert "circuit_tracer.attribute" in contract["attribute"]
    assert "feature_intervention" in contract
