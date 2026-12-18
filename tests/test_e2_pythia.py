"""E2 on Pythia-70M (CPU, float32) with the worked-example fixture: positions, engine parity, controls, pipeline."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

import e2_fixture as fx  # noqa: E402
import yaml  # noqa: E402

from rc.exp import e2_interchange as e2  # noqa: E402
from rc.run import generate, hooks, model, score  # noqa: E402

PYTHIA = "pythia-70m-deduped"


@pytest.fixture(scope="module")
def L():
    try:
        return model.load(PYTHIA, local_files_only=True)
    except OSError as e:
        pytest.skip(f"{PYTHIA} not in the local Hugging Face cache: {e}")


@pytest.fixture(scope="module")
def triad_fix():
    return fx.dev_triads()[0]


@pytest.fixture(scope="module")
def prep(L, triad_fix):
    f_idx = int(triad_fix.triad_id.removeprefix("wex"))
    return e2.prepare(
        L, triad_fix, range(L.n_layers),
        control_programs=fx.control_programs(f_idx, triad_fix.operator),
        control_predictions=fx.control_predictions(f_idx, triad_fix.operator),
    )


def test_positions_point_at_line_ends_and_the_query(L, triad_fix):
    ids, pos = e2.program_positions(L.tok, triad_fix.recipient.program)
    assert L.tok.decode(ids[pos["pos_update"]]).strip() == "15"
    assert L.tok.decode(ids[pos["pos_read"]]).strip().endswith("]")
    assert "32" in L.tok.decode(ids[pos["pos_note_1"]])
    assert pos["pos_pre_answer"] == len(ids) - 1
    assert pos["pos_init"] < pos["pos_snap"] < pos["pos_note_1"] < pos["pos_update"] < pos["pos_read"]


@pytest.mark.parametrize("kind", ["resid", "attn", "mlp", "das"])
def test_engine_matches_full_forward_scoring_and_generation(L, prep, triad_fix, kind):
    """Prefix cache + patched suffix + cached continuation is exact against rc.run.score and rc.run.generate."""
    R = hooks.random_subspaces(L.d_model, 4, [1])[0] if kind == "das" else None
    iv = e2.Intervention(kind, 2, "pos_update", 4 if kind == "das" else None, R)
    rec = prep.ids["recipient"]
    p = prep.pos["recipient"]["pos_update"]
    engine = e2.Engine(L, max_new_tokens=6)
    reqs = [e2.Request(prep.vec(d, iv.site, 2, "pos_update"), e2.pattern_table(triad_fix, i))
            for i, d in enumerate(e2.DONORS)]
    got = engine.run(rec, p, reqs, lambda v, g0, ng: iv.patch(L, [0], v))[0]
    for req, res in zip(reqs, got):
        table = req.table
        conts = [score.rival_ids(L.tok, {str(v): v})[str(v)] for v in table.values()]
        with torch.no_grad(), iv.patch(L, [p], req.vec[None]):
            want = score.continuation_logprobs(L, rec, conts)
        assert torch.allclose(torch.tensor([res.logp[k] for k in table]), want, atol=1e-4)
        with iv.patch(L, [p], req.vec[None]):
            toks = generate.greedy(L, rec, 6)
        assert res.text == L.tok.decode(toks, skip_special_tokens=True)
    hooks.assert_no_hooks(L.model)


def test_self_swap_sham_and_own_source_random_reproduce_the_clean_run(L, prep, triad_fix):
    engine = e2.Engine(L)
    clean = {r["donor"]: r for r in e2.clean_rows(engine, prep)}
    iv = e2.Intervention("resid", 3, "pos_read")
    rows = e2.run_conditions(engine, prep, iv, ["self_swap", "sham"], n_seeds=4)
    own = prep.vec("recipient", "resid", 3, "pos_read")
    rec, p = prep.ids["recipient"], prep.pos["recipient"]["pos_read"]
    reqs = [e2.Request(own, e2.pattern_table(triad_fix, i)) for i in range(3)]
    rand = engine.run(rec, p, reqs, lambda v, g0, ng: iv.random(L, [0], v, ng, g0), groups=4)
    for r in rows:
        assert r["gen_text"] == clean[r["donor"]]["gen_text"]
        assert r["tf_value"] == clean[r["donor"]]["tf_value"]
    for group in rand:
        assert [x.text for x in group] == [clean[d]["gen_text"] for d in e2.DONORS]
    hooks.assert_no_hooks(L.model)


def test_every_condition_runs_with_its_own_programs_and_positions(L, prep, triad_fix):
    engine = e2.Engine(L)
    rows = e2.run_conditions(engine, prep, e2.Intervention("mlp", 1, "pos_update"), n_seeds=3)
    by = {}
    for r in rows:
        by.setdefault(r["condition"], []).append(r)
    assert set(by) == set(e2.CONDITIONS)
    assert len(by["random"]) == 9 and {r["seed"] for r in by["random"]} == {0, 1, 2}
    assert {r["position_used"] for r in by["non_candidate"]} == {"pos_note_1"}
    assert [r["donor"] for r in by["reverse"]] == ["R"]
    assert set(yaml.safe_load(by["unrelated"][0]["tf_logp"])) == set(prep.control_predictions["unrelated"])
    hooks.assert_no_hooks(L.model)


def test_pipeline_sweep_localize_and_site_proposal(L, tmp_path):
    cfg = e2.merge_config(dict(
        experiment=e2.PREFLIGHT_EXPERIMENT, seed=0, top_k=1, random_seeds=2, max_new_tokens=4,
        filter_recipients=False, test_only={"bypass_recipient_filter": True},
        das=dict(top_sites=1, ranks=[1], epochs=1, lr=1e-2, batch_size=8),
    ))
    dev = fx.dev_triads(operators=("v*3",))
    train = fx.train_triads(n_families=2, operators=("v-c",))
    paths = e2.run_sweep(L, cfg, dev, tmp_path / "sw", shard=(0, 3), log=lambda s: None)
    assert len(paths) == len(dev)
    again = e2.run_sweep(L, cfg, dev, tmp_path / "sw", shard=(0, 3), log=lambda s: None)
    assert [p.stat().st_mtime for p in again] == [p.stat().st_mtime for p in paths]
    sites = e2.run_localize(L, cfg, dev, train, [tmp_path / "sw"], tmp_path / "loc", log=lambda s: None)
    assert sites["status"] == "proposed" and sites["outcome"] in ("site", "none_beats_control")
    loc = tmp_path / "loc"
    for name in ("labels.parquet", "evaluations.parquet", "prediction_controls.parquet", "sites.yaml", "plan.yaml"):
        assert (loc / name).exists(), name
    plan = yaml.safe_load((loc / "plan.yaml").read_text())
    assert len(plan["interventions"]) == 2 and plan["interventions"][1].endswith("das1")
    import pandas as pd

    labels = pd.read_parquet(loc / "labels.parquet")
    assert set(labels["condition"]) == {"clean", *e2.CONDITIONS}
    shares = pd.read_parquet(loc / "prediction_controls.parquet")
    assert len(shares) > 0 and set(shares["condition"]) <= set(e2.PREDICTION_CONTROLS)
    assert set(labels["unit_id"]) == {e2.make_unit_id(t.triad_id, t.operator) for t in dev}
    hooks.assert_no_hooks(L.model)
