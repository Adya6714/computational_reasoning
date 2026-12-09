"""One CPU end-to-end path on Pythia-70M: gen items -> E0 -> G0 check -> E1 -> E2 (2 triads) -> E5 tiny LoRA."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def pythia():
    pytest.importorskip("torch")
    from rc.run import model

    try:
        return model.load("pythia-70m-deduped", local_files_only=True)
    except OSError as e:
        pytest.skip(f"pythia-70m-deduped not in the local Hugging Face cache: {e}")


def test_pythia_pipeline_gen_e0_g0_e1_e2_e5(pythia, tmp_path, monkeypatch):
    from rc.exp import e0_competence as e0
    from rc.exp import e1_probes as e1
    from rc.exp import e2_interchange as e2
    from rc.exp import e5_attrib as e5
    from rc.gen.align import load_tokenizer
    from rc.gen.factors import load_config
    from rc.gen.items import generate_items
    from rc.gen.render import git_commit
    from rc.run import model as run_model
    from tests.e5_common import tiny_lora_run

    # --- 1. gen items (tiny: 1 family, 1 triad) ---------------------------------
    gen_out = tmp_path / "gen"
    cfg = load_config()
    tok = load_tokenizer(str(ROOT / "configs" / "models" / "qwen3-4b.yaml"))
    result = generate_items(
        cfg, "dev", tok=tok, out_dir=gen_out, n_families=3, per_family=1, seed=0,
        commit=git_commit(), family="R1", traces=False,
        tokenizer_revision="1cfa9a7208912126459214e8b04321603b3df60c",
    )
    assert result.files["items"].is_file()
    assert len(result.triads) >= 1

    # --- 2. E0 on generated recipients ----------------------------------------
    monkeypatch.setattr(e0, "load_model", lambda c, local_files_only=False: pythia)
    e0_cfg = yaml.safe_load((ROOT / "configs" / "campaigns" / "e0_round1.yaml").read_text())
    e0_cfg.update(model="pythia-70m-deduped", device="cpu", deterministic=False, requires_freeze=None)
    e0_out = tmp_path / "e0"
    summary = e0.run(e0_cfg, e0_out, gen_out, n=8, echo=lambda s: None)
    assert summary["items"] >= 1
    assert (e0_out / "cache" / "index.parquet").is_file()

    # --- 3. G0 check (evaluate only; Pythia is not expected to pass) -----------
    analysis = tmp_path / "G0"
    metrics = e0.analyse([e0_out], analysis)
    status, _rows = e0.check_gate("G0", metrics)
    assert status in ("pass", "fail", "incomplete")

    # --- 4. E1 on E0's cache logs ---------------------------------------------
    data = e1.load_cache(e0_out / "cache")
    assert data.acts.shape[0] == len(data.items) >= 1
    n_fam = int(data.items["family_id"].nunique())
    if n_fam >= 2:
        scores = e1.run_probes(data, e1.ProbeConfig(probes=("value",), n_folds=min(5, n_fam), top_k=2))
        assert len(scores) > 0
    else:
        # Still prove the cache layout is readable when a single family is all we have.
        assert set(e1.ITEM_COLUMNS) <= set(data.items.columns)

    # --- 5. E2 sweep on 2 triads ----------------------------------------------
    triads = e2.read_triads(ROOT / "tests" / "fixtures" / "e2_triads_dev.jsonl")[:2]
    assert len(triads) == 2
    e2_cfg = {**e2.DEFAULTS, "experiment": e2.PREFLIGHT_EXPERIMENT,
              "positions": ["pos_read"], "kinds": ["resid"],
              "max_new_tokens": 3, "max_rows": 8, "filter_recipients": False,
              "test_only": {"bypass_recipient_filter": True}}
    e2_out = tmp_path / "e2"
    paths = e2.run_sweep(pythia, e2_cfg, triads, e2_out, shard=(0, 1), log=lambda s: None)
    assert paths and all(p.is_file() for p in paths)

    # --- 6. E5 on a tiny LoRA -------------------------------------------------
    fresh = run_model.load("pythia-70m-deduped", local_files_only=True)
    e4_out = tmp_path / "e4"
    tiny_lora_run(e4_out, fresh, steps=(0, 2), scale=0.05)
    e5_cfg = e5.resolve_config({
        "model": "pythia-70m-deduped", "device": "cpu", "local_files_only": True,
        "e4_out": str(e4_out), "module_arms": ["FULL"],
        "triads": str(ROOT / "configs" / "campaigns" / "e5_smoke_triads.jsonl"),
        "site": {"layer": 1, "kind": "resid", "position": "pos_read"},
        "max_new_tokens": 3, "free_generation": False,
        "stitch": {"modes": ["single"], "groups": ["all"], "fractions": [1.0]},
        "check_tuned": False,
    })
    e5_out = tmp_path / "e5"
    e5.run_campaign(e5_cfg, e5_out, base_dir=ROOT, echo=lambda s: None,
                    base=run_model.load("pythia-70m-deduped", local_files_only=True))
    assert (e5_out / "summary.json").is_file()
    assert json.loads((e5_out / "summary.json").read_text())["n_seqs"] >= 0
