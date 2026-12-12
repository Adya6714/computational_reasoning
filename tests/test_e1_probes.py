"""E1 probes on synthetic activations: a value planted linearly at layer 3 is found there and controls stay at chance."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from rc.exp.e1_probes import (
    CONDITIONS,
    ProbeConfig,
    ProbeData,
    digits,
    group_folds,
    load_cache,
    minimal_pairs,
    run_probes,
    write_outputs,
)

PLANT_LAYER = 3
PLANT_POSITION = "query"
POSITIONS = ("assign", "query")
MARGIN = 0.12


def make_data(n_families=40, per_family=10, n_layers=5, d_model=32, n_values=20, seed=0) -> ProbeData:
    """Noise activations with the value planted at (layer 3, query) as a linear map of its one-hot plus one
    direction per decimal digit scaled by that digit.

    Items come in minimal pairs within a family whose values differ. Tokens are filler, so the bag-of-tokens and
    position-only baselines carry no information about the value.
    """
    rng = np.random.default_rng(seed)
    n = n_families * per_family
    values = np.concatenate([rng.choice(n_values, size=2, replace=False) for _ in range(n // 2)])
    stale = np.array([rng.choice([v for v in range(n_values) if v != x]) for x in values])
    first = rng.random(n) < 0.5
    candidates = [[int(v), int(s)] if f else [int(s), int(v)] for v, s, f in zip(values, stale, first)]
    lengths = rng.integers(10, 17, size=n)
    items = pd.DataFrame({
        "item_id": [f"i{i:04d}" for i in range(n)],
        "family_id": np.repeat([f"f{k:02d}" for k in range(n_families)], per_family),
        "pair_id": np.repeat([f"p{k:03d}" for k in range(n // 2)], 2),
        "value": values,
        "candidates": candidates,
        "source_line": rng.integers(1, 8, size=n),
        "target_idx": (~first).astype(int),
        "tokens": [rng.integers(100, 200, size=m).tolist() for m in lengths],
        "token_index": [[int(m) - 4, int(m) - 1] for m in lengths],
    })
    acts = rng.normal(size=(n, n_layers, len(POSITIONS), d_model))
    embed = rng.normal(size=(n_values, d_model))
    digit_dirs = rng.normal(size=(digits(values).shape[1], d_model))
    acts[:, PLANT_LAYER, POSITIONS.index(PLANT_POSITION)] += 2.0 * embed[values] + digits(values) @ digit_dirs
    return ProbeData(
        acts=acts, items=items, layers=list(range(n_layers)), positions=list(POSITIONS),
        acts_random=rng.normal(size=acts.shape),
    )


@pytest.fixture(scope="module")
def scores() -> pd.DataFrame:
    # n_jobs=1 avoids over-subscription under pytest-xdist; warm_start=False keeps MDL cold-started.
    return run_probes(
        make_data(),
        ProbeConfig(probes=("value", "digits"), seed=0, n_jobs=1, warm_start=False),
    )


def _row(scores, probe, condition, layer=PLANT_LAYER, position=PLANT_POSITION) -> pd.Series:
    sel = scores[(scores.probe == probe) & (scores.condition == condition)
                 & (scores.layer == layer) & (scores.position == position)]
    assert len(sel) == 1
    return sel.iloc[0]


def test_probe_finds_planted_layer(scores):
    for probe in ("value", "digits"):
        task = scores[(scores.probe == probe) & (scores.condition == "task")]
        for key in ("acc", "selectivity", "mdl_compression"):
            best = task.loc[task[key].idxmax()]
            assert (best.layer, best.position) == (PLANT_LAYER, PLANT_POSITION), (probe, key)
        planted = _row(scores, probe, "task")
        assert planted.acc > 0.8 and planted.mp_acc > 0.9 and planted.selectivity > 0.6, probe
        assert planted.logloss < planted.chance_logloss and planted.mdl_compression > 2, probe
        others = task[(task.layer != PLANT_LAYER) | (task.position != PLANT_POSITION)]
        assert (others.acc < others.chance_acc + MARGIN).all(), probe


def test_controls_stay_near_chance(scores):
    for probe in ("value", "digits"):
        planted = _row(scores, probe, "task")
        for condition in ("shuffled", "control_task", "random_init", "bow", "position_only"):
            layer = -1 if condition in ("bow", "position_only") else PLANT_LAYER
            row = _row(scores, probe, condition, layer=layer)
            assert row.acc < row.chance_acc + MARGIN, (probe, condition)
            assert abs(row.mp_acc - 0.5) < 0.15, (probe, condition)
            assert row.logloss > planted.logloss + 1.0, (probe, condition)
        control = _row(scores, probe, "control_task")
        assert control.mdl_compression < planted.mdl_compression / 2, probe


def test_score_table_covers_every_site_and_condition(scores):
    assert set(scores.condition) == set(CONDITIONS)
    per_layer = scores[scores.layer >= 0].groupby(["probe", "layer", "position"]).condition.nunique()
    assert len(per_layer) == 2 * 5 * 2 and (per_layer == 4).all()
    task = scores[scores.condition == "task"]
    assert task.selectivity.notna().all() and task.mdl_bits.notna().all()
    assert scores[scores.condition == "shuffled"].selectivity.isna().all()


def test_unplanted_probes_stay_at_chance():
    data = make_data(n_layers=4, seed=1)
    out = run_probes(data, ProbeConfig(probes=("source_line", "target"), seed=1, n_jobs=1))
    task = out[out.condition == "task"]
    assert (task.acc < task.chance_acc + MARGIN).all()
    assert (task.selectivity.abs() < 0.2).all()


def test_resolve_n_jobs_uses_all_cores_for_nonpositive():
    import os

    from rc.exp.e1_probes import resolve_n_jobs

    cpus = os.cpu_count() or 1
    assert resolve_n_jobs(1) == 1
    assert resolve_n_jobs(-1) == cpus
    assert resolve_n_jobs(-4) == cpus
    assert resolve_n_jobs(0) == cpus
    assert resolve_n_jobs(3) == 3


def test_progress_and_partial_resume(tmp_path, capsys):
    data = make_data(n_families=10, per_family=4, n_layers=4, d_model=8, n_values=6, seed=4)
    partial = tmp_path / "partial"
    cfg = ProbeConfig(probes=("digits",), seed=4, n_jobs=1, warm_start=False, resume_dir=str(partial), progress=True)
    first = run_probes(data, cfg)
    printed = capsys.readouterr().out
    assert "e1 probes:" in printed and "bundles done" in printed
    files = sorted(partial.glob("*.json"))
    assert files
    # Drop one bundle and resume; the missing bundle is recomputed and scores match.
    files[0].unlink()
    second = run_probes(data, cfg)
    cols = ["probe", "layer", "position", "condition", "acc", "logloss"]
    a = first[cols].sort_values(["probe", "layer", "position", "condition"]).reset_index(drop=True)
    b = second[cols].sort_values(["probe", "layer", "position", "condition"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_layer_filter_and_parallel_match_serial():
    data = make_data(n_families=12, per_family=4, n_layers=4, d_model=16, n_values=8, seed=2)
    layers = (1, 3)
    serial = run_probes(
        data, ProbeConfig(probes=("value",), seed=2, n_jobs=1, layers=layers, warm_start=False, max_iter=200),
    )
    parallel = run_probes(
        data, ProbeConfig(probes=("value",), seed=2, n_jobs=-4, layers=layers, warm_start=False, max_iter=200),
    )
    assert set(serial.layer.unique()) == {-1, 1, 3}
    cols = ["probe", "layer", "position", "condition", "acc", "logloss", "selectivity", "mdl_bits"]
    a = serial[cols].sort_values(["probe", "layer", "position", "condition"]).reset_index(drop=True)
    b = parallel[cols].sort_values(["probe", "layer", "position", "condition"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(a.drop(columns=["acc", "logloss", "selectivity", "mdl_bits"]),
                                  b.drop(columns=["acc", "logloss", "selectivity", "mdl_bits"]))
    for c in ("acc", "logloss", "selectivity", "mdl_bits"):
        assert np.allclose(a[c].to_numpy(dtype=float), b[c].to_numpy(dtype=float), equal_nan=True, atol=1e-9)


def test_control_repeats_config_and_closed_form_ridge():
    from sklearn.linear_model import RidgeCV

    from rc.exp.e1_probes import _ridge_closed_form

    data = make_data(n_families=10, per_family=4, n_layers=4, d_model=12, n_values=6, seed=3)
    one = run_probes(
        data, ProbeConfig(probes=("digits",), seed=3, n_jobs=1, control_repeats=1, warm_start=False),
    )
    two = run_probes(
        data, ProbeConfig(probes=("digits",), seed=3, n_jobs=1, control_repeats=2, warm_start=False),
    )
    assert len(one) == len(two)
    # control_repeats=1 keeps the historical RNG stream; repeats>1 averages new draws and may move control acc.
    ctrl1 = one[one.condition == "control_task"]["acc"].mean()
    ctrl2 = two[two.condition == "control_task"]["acc"].mean()
    assert 0.0 <= ctrl1 <= 1.0 and 0.0 <= ctrl2 <= 1.0

    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 16))
    y = rng.normal(size=(40, 2))
    pred, loo = _ridge_closed_form(x, y, x[:5], alpha=1.0)
    model = RidgeCV(alphas=[1.0], store_cv_results=True).fit(x, y)
    assert pred.shape == (5, 2)
    assert np.allclose(loo, model.cv_results_.reshape(40, 2).mean(axis=0), atol=1e-9)
    assert np.allclose(pred, model.predict(x[:5]), atol=1e-9)


def test_outputs_rank_planted_site_first(scores, tmp_path):
    parquet, sites = write_outputs(scores, tmp_path, top_k=10)
    back = pd.read_parquet(parquet)
    assert len(back) == len(scores) and list(back.columns) == list(scores.columns)
    doc = yaml.safe_load(sites.read_text())
    assert doc["rank_by"] == "selectivity" and set(doc["sites"]) == {"value", "digits"}
    for entries in doc["sites"].values():
        assert len(entries) == 10
        assert (entries[0]["layer"], entries[0]["position"]) == (PLANT_LAYER, PLANT_POSITION)
        sel = [e["selectivity"] for e in entries]
        assert sel == sorted(sel, reverse=True)


def test_folds_never_split_a_family():
    families = np.repeat(np.arange(12), 7)
    folds = group_folds(families, 5)
    assert len(folds) == 5
    seen = np.concatenate([te for _, te in folds])
    assert sorted(seen) == list(range(len(families)))
    for tr, te in folds:
        assert not set(families[tr]) & set(families[te])
    with pytest.raises(ValueError):
        group_folds(np.repeat(np.arange(4), 3), 5)


def test_minimal_pairs_and_digits():
    items = pd.DataFrame({"pair_id": ["a", "a", None, "b", "b", "b"]})
    own, other = minimal_pairs(items)
    assert sorted(zip(own.tolist(), other.tolist())) == [(0, 1), (1, 0), (3, 4), (3, 5), (4, 3), (4, 5), (5, 3), (5, 4)]
    assert digits([7, 42, 305]).tolist() == [[7, 0, 0], [2, 4, 0], [5, 0, 3]]


def test_cli_runs_from_cache_dirs(tmp_path):
    from rc.cli import app

    data = make_data(n_families=10, per_family=6, n_layers=4, d_model=8, n_values=6)
    for name, acts in (("cache", data.acts), ("cache_random", data.acts_random)):
        root = tmp_path / name
        root.mkdir()
        np.save(root / "acts.npy", acts)
        data.items.to_parquet(root / "items.parquet", index=False)
        (root / "meta.json").write_text(json.dumps({"layers": data.layers, "positions": data.positions}))
    loaded = load_cache(tmp_path / "cache", tmp_path / "cache_random")
    assert loaded.acts.shape == data.acts.shape and loaded.acts_random is not None
    config = tmp_path / "cfg.yaml"
    config.write_text(yaml.safe_dump({
        "seed": 3, "cache_dir": str(tmp_path / "cache"), "random_cache_dir": str(tmp_path / "cache_random"),
        "probes": ["value"], "top_k": 3,
    }))
    out = tmp_path / "out"
    result = CliRunner().invoke(app, ["e1", "probes", "--config", str(config), "--out", str(out)])
    assert result.exit_code == 0, result.output
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["seeds"] == [3] and manifest["end_utc"] is not None
    assert set(pd.read_parquet(out / "scores.parquet").condition) == set(CONDITIONS)
    assert len(yaml.safe_load((out / "candidate_sites.yaml").read_text())["sites"]["value"]) == 3
