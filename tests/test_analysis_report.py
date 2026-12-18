"""report.build writes docs/gates/<gate>.md with criteria, waterfall, red-team section and PI decision line."""
from __future__ import annotations

import json

import pytest
import yaml

from rc.analysis import report
from rc.common.manifest import ROOT

GATES = {
    "status": "proposed",
    "gates": {
        "G0": {
            "title": "Competence",
            "criteria": [
                {"id": "c1", "description": "Accuracy on dev", "metric": "acc", "op": ">=", "threshold": "e0.min_acc"},
                {"id": "c2", "metric": "margin", "op": ">", "threshold": 0.1, "stat": "lo"},
                {"id": "c3", "metric": "unmatched", "op": "<=", "threshold": "e0.max_unmatched"},
                {"id": "c4", "metric": "absent", "op": ">=", "threshold": 1},
            ],
            "red_team": ["Could a surface cue explain the result?"],
        },
        "G1": {"title": "Passing", "criteria": [{"id": "c1", "metric": "acc", "op": ">=", "threshold": 0.5}]},
    },
}
THRESHOLDS = {"status": "proposed", "e0": {"min_acc": 0.8, "max_unmatched": None}}


@pytest.fixture
def root(tmp_path):
    (tmp_path / "prereg").mkdir()
    (tmp_path / "prereg" / "gates.yaml").write_text(yaml.safe_dump(GATES))
    (tmp_path / "prereg" / "thresholds.yaml").write_text(yaml.safe_dump(THRESHOLDS))
    (tmp_path / "prereg" / "ledger.jsonl").write_text("")
    return tmp_path


def make_run(path, metrics, waterfall=None, notes=None):
    path.mkdir(parents=True)
    (path / "manifest.json").write_text(json.dumps({"git_commit": "a" * 40, "git_dirty": False,
                                                    "config_sha256": "b" * 64, "prereg_ledger_sha256": "c" * 64}))
    (path / "metrics.json").write_text(json.dumps(metrics))
    if waterfall:
        (path / "waterfall.json").write_text(json.dumps(waterfall))
    if notes:
        (path / "redteam.md").write_text(notes)
    return path


def test_build_report(root, tmp_path):
    r1 = make_run(tmp_path / "runs" / "r1", {"acc": 0.75, "margin": {"value": 0.3, "lo": 0.15, "hi": 0.45}},
                  waterfall=[["generated", 300], ["parsed", 240]], notes="Checked renamed identifiers.")
    r2 = make_run(tmp_path / "runs" / "r2", {"unmatched": 0.05})
    out = report.build("G0", [r1, r2], root=root)
    assert out == root / "docs" / "gates" / "G0.md"
    text = out.read_text()
    print(text)
    assert text.startswith("# Gate G0: Competence")
    assert "| c1 | Accuracy on dev | acc | >= e0.min_acc | 0.8 | 0.75 | fail |" in text
    assert "| c2 |  | margin (lo) | > 0.1 | 0.1 | 0.15 | pass |" in text
    assert "| c3 |  | unmatched | <= e0.max_unmatched |  | 0.05 | threshold not set |" in text
    assert "| c4 |  | absent | >= 1 | 1 |  | missing |" in text
    assert "Overall: **fail**" in text
    assert "| parsed | 240 | 60 | 80.0 | 80.0 |" in text
    assert "- Could a surface cue explain the result?" in text and "Checked renamed identifiers." in text
    assert "PI decision: ______ (go / no-go / revise). Signed: ______. Date: ______." in text
    assert "gates.yaml status: proposed" in text and "| r1 | aaaaaaaaaaaa |" in text
    assert "\u2014" not in text


def test_passing_gate_and_empty_sections(root, tmp_path):
    run = make_run(tmp_path / "r", {"acc": 0.9})
    text = report.build("G1", [run], root=root).read_text()
    assert "Overall: **pass**" in text
    assert "No waterfall.json" in text and "No red-team questions" in text


def test_unknown_gate_and_conflicting_metrics(root, tmp_path):
    a = make_run(tmp_path / "a", {"acc": 0.9})
    b = make_run(tmp_path / "b", {"acc": 0.8})
    with pytest.raises(KeyError):
        report.build("G9", [a], root=root)
    with pytest.raises(ValueError, match="differs"):
        report.build("G1", [a, b], root=root)
    with pytest.raises(FileNotFoundError):
        report.build("G1", [tmp_path / "nope"], root=root)


def test_unknown_threshold_key(root, tmp_path):
    with pytest.raises(ValueError, match="not found"):
        report.resolve_threshold("e0.nope", THRESHOLDS)


def test_repo_prereg_files_are_proposed_and_parse():
    for name in ("gates.yaml", "thresholds.yaml"):
        doc = yaml.safe_load((ROOT / "prereg" / name).read_text())
        assert doc["status"] == "proposed"
    assert "status: proposed" in (ROOT / "prereg" / "triad_rule.md").read_text().lower()
