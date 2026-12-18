"""E2 test readiness: rendered operators, clean_rows filter, frozen DAS basis, dry-run size."""
from __future__ import annotations

import inspect
from pathlib import Path

import e2_fixture as fx
import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from rc.cli import app
from rc.common.hashing import sha256_file
from rc.exp import e2_interchange as e2


class _Tok:
    chat_template = None

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids = [ord(ch) % 997 for ch in text]
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return out


def test_test_and_dev_share_rendered_operator_filter_and_unstripped_rendering():
    test_cfg = yaml.safe_load((e2.ROOT / "configs/campaigns/e2_test.yaml").read_text(encoding="utf-8"))
    dev_cfg = yaml.safe_load((e2.ROOT / "configs/campaigns/e2_dev_sweep.yaml").read_text(encoding="utf-8"))
    assert test_cfg["filter_recipients"] is True
    assert dev_cfg["filter_recipients"] is True
    assert test_cfg["prompt_id"] == dev_cfg["prompt_id"] == "P1b"
    assert test_cfg["max_new_tokens"] == dev_cfg["max_new_tokens"] == 8
    assert inspect.getsource(e2.select_test_units).count("select_triads") == 1
    assert "filter_competent_recipients" in inspect.getsource(e2.run_test)
    assert "filter_competent_recipients" in inspect.getsource(e2.run_localize)
    assert "clean_rows_for_run" in inspect.getsource(e2.run_test)
    assert "clean_rows(" in inspect.getsource(e2.filter_competent_recipients)
    assert "check_kept_clean_labels" in inspect.getsource(e2.filter_competent_recipients)
    render_src = inspect.getsource(e2.program_positions)
    assert "render(tok, prog.text, prompt_id=prompt_id)" in render_src
    assert "train_das" not in inspect.getsource(e2.run_test)
    assert "train_das" not in inspect.getsource(e2.frozen_intervention)
    assert "train_das" not in inspect.getsource(e2.verify_test_das_from)

    triad = fx.triad(0, "v*3", "test")
    prog = triad.recipient.program
    assert prog.text.endswith("\n")
    seen: list[str] = []
    real_render = e2.render

    def capture(tok, program, prompt_id="P1"):
        text = real_render(tok, program, prompt_id=prompt_id)
        seen.append(text)
        return text

    e2.render = capture  # type: ignore[assignment]
    try:
        e2.program_positions(_Tok(), prog, prompt_id="P1b")
    finally:
        e2.render = real_render  # type: ignore[assignment]
    assert seen
    assert prog.text in seen[0]
    assert (prog.text + "\n```") in seen[0]


def test_test_dry_run_reports_planned_pool_and_does_not_open_sealed():
    res = CliRunner().invoke(app, [
        "e2", "test", "--config", "configs/campaigns/e2_test.yaml", "--freeze", "G1",
        "--out", "store/runs/e2_test", "--dry-run",
    ])
    assert res.exit_code == 0, res.output
    assert "100 families x 3 = 300" in res.output
    assert "cost.n_test_units=300" in res.output
    assert "never refits" in res.output
    assert '"n_test_units": 300' in res.output


def _das_cfg(train: Path) -> dict:
    cfg = e2.merge_config(yaml.safe_load((e2.ROOT / "configs/campaigns/e2_test.yaml").read_text(encoding="utf-8")))
    cfg["train_units"] = str(train)
    return cfg


def test_verify_test_das_from_matches_dev_fit_and_refuses_refit_or_mismatch(tmp_path):
    train = tmp_path / "train.jsonl"
    e2.write_triads(fx.train_triads()[:2], train)
    cfg = _das_cfg(train)
    revision = e2.pinned_model_revision(cfg)
    das = tmp_path / "loc" / "das"
    das.mkdir(parents=True)
    basis = np.eye(4, 1, dtype=np.float32)
    fit = das / "L3.pos_read.das1.npy"
    np.save(fit, basis)
    for rank in (4, 16):
        np.save(das / f"L3.pos_read.das{rank}.npy", np.zeros((4, rank), dtype=np.float32))
    e2.write_das_fit_meta(das, cfg, revision, [(3, "pos_read")])

    frozen = tmp_path / "prereg" / "das" / "L3.pos_read.das1.npy"
    frozen.parent.mkdir(parents=True)
    frozen.write_bytes(fit.read_bytes())
    sites = {
        "primary": {
            "intervention": "L3.pos_read.das1",
            "kind": "das",
            "layer": 3,
            "position": "pos_read",
            "rank": 1,
            "das_basis": {"file": str(frozen), "sha256": sha256_file(frozen)},
        }
    }
    iv = e2.Intervention("das", 3, "pos_read", 1)
    with pytest.raises(ValueError, match="refuses to refit"):
        e2.verify_test_das_from(None, cfg, sites, iv, root=tmp_path)
    got = e2.verify_test_das_from(das, cfg, sites, iv, root=tmp_path)
    assert got is not None and got["refit"] is False
    assert got["sha256"] == sha256_file(fit)

    np.save(fit, np.zeros((4, 1), dtype=np.float32))
    with pytest.raises(ValueError, match="sha256"):
        e2.verify_test_das_from(das, cfg, sites, iv, root=tmp_path)

    resid = e2.Intervention("resid", 3, "pos_read")
    assert e2.verify_test_das_from(None, cfg, {"primary": {"kind": "resid"}}, resid) is None


def test_frozen_das_site_without_basis_refuses_refit(tmp_path):
    sites = {"primary": {"kind": "das", "layer": 1, "position": "pos_read", "rank": 1, "das_basis": None}}
    with pytest.raises(RuntimeError, match="refusing to refit"):
        e2.frozen_intervention(sites, root=tmp_path)


def test_test_cli_exposes_das_from():
    res = CliRunner().invoke(app, ["e2", "test", "--help"])
    assert res.exit_code == 0, res.output
    assert "--das-from" in res.output
