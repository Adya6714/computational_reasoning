"""Build a gate report, docs/gates/<gate>.md, from a gates YAML, prereg/thresholds.yaml and run folders.

Each run folder may hold:

- ``manifest.json``: the run manifest, summarised in the runs table;
- ``metrics.json``: a mapping from metric name to a number, or to ``{"value", "lo", "hi"}``;
- ``waterfall.json``: the denominator waterfall (see rc.analysis.waterfall);
- ``tables.md``: the gate's own tables and figures, copied into a tables section;
- ``redteam.md``: red-team notes, copied into the red-team section.

A gate file (default ``prereg/gates.yaml``; campaigns may set ``gates_file``) has a title, a list of
criteria and an optional list of red-team questions.
Each criterion has an id, a metric, an op (>=, >, <=, <, ==), a threshold (a number, or a dotted key
into thresholds.yaml) and optionally ``stat: value | lo | hi`` (default value). The report ends with
a blank PI decision line for the PI to sign.
"""
from __future__ import annotations

import json
import operator
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from rc.analysis import waterfall
from rc.analysis.sealed import utc_now
from rc.common.hashing import sha256_file
from rc.common.manifest import ROOT

OPS = {">=": operator.ge, ">": operator.gt, "<=": operator.le, "<": operator.lt, "==": operator.eq}
STATS = ("value", "lo", "hi")
PASS, FAIL, MISSING, UNSET = "pass", "fail", "missing", "threshold not set"
DEFAULT_GATES_FILE = "prereg/gates.yaml"


def _yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else None
    return data if isinstance(data, dict) else {}


def gates_path(gates_file: str | Path | None = None, root: Path = ROOT) -> Path:
    """Resolve a gates YAML path; default ``prereg/gates.yaml`` under ``root``."""
    rel = Path(gates_file) if gates_file else Path(DEFAULT_GATES_FILE)
    return rel if rel.is_absolute() else Path(root) / rel


def resolve_threshold(value: Any, thresholds: Mapping[str, Any]) -> float | None:
    """A number is returned as is; a string is looked up as a dotted key in thresholds.yaml."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    node: Any = thresholds
    for part in str(value).split("."):
        if not isinstance(node, Mapping) or part not in node:
            raise ValueError(f"threshold key {value!r} not found in thresholds.yaml")
        node = node[part]
    return None if node is None else float(node)


def load_run(run_dir: str | Path) -> dict[str, Any]:
    d = Path(run_dir)
    if not d.is_dir():
        raise FileNotFoundError(f"run folder not found: {d}")

    def maybe_json(name: str) -> Any:
        p = d / name
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None

    def maybe_text(name: str) -> str | None:
        p = d / name
        return p.read_text(encoding="utf-8").strip() if p.is_file() else None

    wf = d / waterfall.FILENAME
    return dict(
        path=d,
        manifest=maybe_json("manifest.json"),
        metrics=maybe_json("metrics.json") or {},
        waterfall=waterfall.load(wf) if wf.is_file() else None,
        tables=maybe_text("tables.md"),
        redteam=maybe_text("redteam.md"),
    )


def merge_metrics(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Union of metrics across runs. The same metric with different values in two runs is an error."""
    out: dict[str, Any] = {}
    for run in runs:
        for k, v in run["metrics"].items():
            if k in out and out[k] != v:
                raise ValueError(f"metric {k!r} differs between runs")
            out[k] = v
    return out


def metric_value(metrics: Mapping[str, Any], name: str, stat: str = "value") -> float | None:
    if stat not in STATS:
        raise ValueError(f"stat must be one of {STATS}")
    v = metrics.get(name)
    if isinstance(v, Mapping):
        v = v.get(stat)
    elif stat != "value":
        v = None
    return None if v is None else float(v)


def evaluate(criterion: Mapping[str, Any], metrics: Mapping[str, Any], thresholds: Mapping[str, Any]) -> dict[str, Any]:
    op = criterion["op"]
    if op not in OPS:
        raise ValueError(f"criterion {criterion['id']}: op must be one of {sorted(OPS)}")
    stat = criterion.get("stat", "value")
    threshold = resolve_threshold(criterion.get("threshold"), thresholds)
    observed = metric_value(metrics, criterion["metric"], stat)
    if observed is None:
        status = MISSING
    elif threshold is None:
        status = UNSET
    else:
        status = PASS if OPS[op](observed, threshold) else FAIL
    return dict(id=str(criterion["id"]), description=str(criterion.get("description", "")),
                metric=criterion["metric"] if stat == "value" else f"{criterion['metric']} ({stat})",
                rule=f"{op} {criterion.get('threshold')}", threshold=threshold, observed=observed, status=status)


def overall(rows: Sequence[Mapping[str, Any]]) -> str:
    statuses = {r["status"] for r in rows}
    if not rows:
        return "incomplete (no criteria)"
    if FAIL in statuses:
        return "fail"
    if statuses == {PASS}:
        return "pass"
    return "incomplete"


def _fmt(x: float | None) -> str:
    return "" if x is None else f"{x:.4g}"


def render(gate: str, spec: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], runs: Sequence[Mapping[str, Any]],
           status: Mapping[str, Any], ledger_sha: str | None) -> str:
    lines = [f"# Gate {gate}: {spec.get('title', '')}".rstrip(": "), ""]
    lines.append(f"Generated {utc_now()} by rc.analysis.report. "
                 f"gates.yaml status: {status['gates']}. thresholds.yaml status: {status['thresholds']}. "
                 f"prereg/ledger.jsonl sha256: {ledger_sha or 'none'}.")
    if spec.get("description"):
        lines += ["", str(spec["description"]).strip()]

    lines += ["", "## Runs", "", "| Run folder | Git commit | Dirty | Config sha256 | Ledger sha256 |", "|---|---|---|---|---|"]
    for run in runs:
        m = run["manifest"] or {}
        lines.append(f"| {run['path'].name} | {str(m.get('git_commit', ''))[:12]} | {m.get('git_dirty', '')} | "
                     f"{str(m.get('config_sha256', ''))[:12]} | {str(m.get('prereg_ledger_sha256') or '')[:12]} |")

    lines += ["", "## Criteria", "", "| Criterion | Description | Metric | Rule | Threshold | Observed | Result |",
              "|---|---|---|---|---:|---:|---|"]
    for r in rows:
        lines.append(f"| {r['id']} | {r['description']} | {r['metric']} | {r['rule']} | {_fmt(r['threshold'])} | "
                     f"{_fmt(r['observed'])} | {r['status']} |")
    lines += ["", f"Overall: **{overall(rows)}**"]

    lines += ["", "## Denominator waterfall"]
    shown = False
    for run in runs:
        if run["waterfall"]:
            lines += ["", f"Run {run['path'].name}:", "", waterfall.to_markdown(run["waterfall"])]
            shown = True
    if not shown:
        lines += ["", "No waterfall.json in the run folders."]

    tables = [(run["path"].name, str(run["tables"])) for run in runs if run.get("tables")]
    if tables:
        lines += ["", "## Tables"]
        for name, text in tables:
            lines += ["", f"From {name}:", "", text]

    lines += ["", "## Red team"]
    questions = spec.get("red_team") or []
    if questions:
        lines += ["", "Questions to answer before the PI signs:", ""] + [f"- {q}" for q in questions]
    notes = [(run["path"].name, run["redteam"]) for run in runs if run["redteam"]]
    for name, text in notes:
        lines += ["", f"Notes from run {name}:", "", text]
    if not questions and not notes:
        lines += ["", "No red-team questions in gates.yaml and no redteam.md in the run folders."]

    lines += ["", "## PI decision", "", "PI decision: ______ (go / no-go / revise). Signed: ______. Date: ______.", ""]
    return "\n".join(lines)


def build(
    gate: str,
    run_dirs: Sequence[str | Path],
    root: Path = ROOT,
    out: str | Path | None = None,
    gates_file: str | Path | None = None,
) -> Path:
    """Write the packet to ``out`` (default docs/gates/<gate>.md under root) and return its path."""
    root = Path(root)
    gpath = gates_path(gates_file, root)
    gates_doc = _yaml(gpath)
    thresholds_doc = _yaml(root / "prereg" / "thresholds.yaml")
    spec = (gates_doc.get("gates") or {}).get(gate)
    if spec is None:
        raise KeyError(f"gate {gate!r} is not defined in {gpath.relative_to(root) if gpath.is_relative_to(root) else gpath}")
    runs = [load_run(d) for d in run_dirs]
    metrics = merge_metrics(runs)
    rows = [evaluate(c, metrics, thresholds_doc) for c in spec.get("criteria") or []]
    ledger = root / "prereg" / "ledger.jsonl"
    status = dict(gates=gates_doc.get("status", "unknown"), thresholds=thresholds_doc.get("status", "unknown"))
    text = render(gate, spec, rows, runs, status, sha256_file(ledger) if ledger.is_file() else None)
    path = Path(out) if out is not None else root / "docs" / "gates" / f"{gate}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
