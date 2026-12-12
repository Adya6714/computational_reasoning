"""E0 v3 analysis: PERSIST and accuracy by designed factors, twin-paired contrasts, family bootstrap CIs."""
from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from rc.analysis.stats import family_bootstrap
from rc.exp.e0_competence import CORRECT_OUTCOME, JUSTIFIED, STALE_RIVALS

ACCURATE = frozenset({CORRECT_OUTCOME, JUSTIFIED, "correct"})


def _rows_of(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "results.jsonl" if run_dir.is_dir() else run_dir
    if not path.is_file():
        raise FileNotFoundError(f"no results.jsonl in {run_dir}")
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _factor(row: Mapping[str, Any], name: str) -> Any:
    if row.get(name) is not None:
        return row.get(name)
    meta = row.get("v3") or {}
    return meta.get(name)


def is_persist_row(row: Mapping[str, Any]) -> bool:
    return str(row.get("outcome") or "") in STALE_RIVALS


def is_accurate_row(row: Mapping[str, Any]) -> bool:
    outcome = str(row.get("outcome") or "")
    if outcome in ACCURATE:
        return True
    answer = row.get("answer")
    value = row.get("gen_value")
    return answer is not None and value is not None and int(value) == int(answer)


def _ci(values: Sequence[float], families: Sequence[str], seed: int, n_boot: int) -> dict[str, Any]:
    if not values:
        return {"estimate": None, "lo": None, "hi": None, "n_items": 0, "n_families": 0, "interval_ok": False}
    return family_bootstrap(values, families, n_boot=n_boot, seed=seed)


def group_table(rows: Sequence[Mapping[str, Any]], seed: int = 0, n_boot: int = 400) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            bool(_factor(row, "queried_updated")),
            str(_factor(row, "note_position") or ""),
            str(_factor(row, "provenance") or ""),
        )
        groups[key].append(row)
    table = []
    for key in sorted(groups, key=lambda item: (str(item[0]), item[1], item[2])):
        members = groups[key]
        families = [str(row.get("family_id") or "") for row in members]
        persist = [1.0 if is_persist_row(row) else 0.0 for row in members]
        accuracy = [1.0 if is_accurate_row(row) else 0.0 for row in members]
        table.append({
            "queried_updated": key[0],
            "note_position": key[1],
            "provenance": key[2],
            "n": len(members),
            "persist": _ci(persist, families, seed, n_boot),
            "accuracy": _ci(accuracy, families, seed + 1, n_boot),
        })
    return table


def _noted_stale_value(noted: Mapping[str, Any]) -> int | None:
    rivals = noted.get("rivals") or {}
    if isinstance(rivals, dict) and rivals.get("stale_note") is not None:
        return int(rivals["stale_note"])
    if noted.get("stale_value") is not None:
        return int(noted["stale_value"])
    return None


def _twin_matches_stale(twin: Mapping[str, Any], stale: int | None) -> bool:
    if stale is None:
        return False
    value = twin.get("gen_value")
    return value is not None and int(value) == int(stale)


def _is_stale_wrong_noted(noted: Mapping[str, Any]) -> bool:
    role = str(noted.get("pair_role") or _factor(noted, "pair_role") or "")
    note = str(noted.get("note") or _factor(noted, "note") or "")
    if role == "stale_wrong" or note == "stale_wrong":
        return True
    # Fallback when role/note are absent: exclude stale_correct and none.
    if role in {"stale_correct", "none"} or note in {"stale_correct", "none"}:
        return False
    return role not in {"", "none"} or note not in {"", "none"}


def twin_contrasts(
    rows: Sequence[Mapping[str, Any]],
    seed: int = 0,
    n_boot: int = 400,
    *,
    stale_wrong_only: bool = True,
    score_twin_against_stale: bool = True,
) -> dict[str, Any]:
    """Noted-minus-twin contrasts.

    W4-4: default restricts to ``stale_wrong`` pairs and scores the twin against the
    paired item's stale value (twins have no stale rival of their own).
    """
    by_pair: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in rows:
        pair_id = row.get("pair_id") or _factor(row, "pair_id")
        role = row.get("pair_role") or _factor(row, "pair_role")
        if not pair_id or not role:
            continue
        slot = "twin" if str(role) == "none" else "noted"
        by_pair[str(pair_id)][slot] = row
    persist_delta: list[float] = []
    accuracy_delta: list[float] = []
    families: list[str] = []
    grouped: dict[tuple[Any, ...], list[tuple[float, float, str]]] = defaultdict(list)
    for pair in by_pair.values():
        if "noted" not in pair or "twin" not in pair:
            continue
        noted, twin = pair["noted"], pair["twin"]
        if stale_wrong_only and not _is_stale_wrong_noted(noted):
            continue
        if score_twin_against_stale:
            twin_persist = float(_twin_matches_stale(twin, _noted_stale_value(noted)))
        else:
            twin_persist = float(is_persist_row(twin))
        d_persist = float(is_persist_row(noted)) - twin_persist
        d_acc = float(is_accurate_row(noted)) - float(is_accurate_row(twin))
        family = str(noted.get("family_id") or "")
        persist_delta.append(d_persist)
        accuracy_delta.append(d_acc)
        families.append(family)
        key = (
            bool(_factor(noted, "queried_updated")),
            str(_factor(noted, "note_position") or ""),
            str(_factor(noted, "provenance") or ""),
        )
        grouped[key].append((d_persist, d_acc, family))
    by_cell = []
    for key in sorted(grouped, key=lambda item: (str(item[0]), item[1], item[2])):
        members = grouped[key]
        fams = [item[2] for item in members]
        by_cell.append({
            "queried_updated": key[0],
            "note_position": key[1],
            "provenance": key[2],
            "n_pairs": len(members),
            "persist_noted_minus_twin": _ci([item[0] for item in members], fams, seed, n_boot),
            "accuracy_noted_minus_twin": _ci([item[1] for item in members], fams, seed + 1, n_boot),
        })
    return {
        "n_pairs": len(persist_delta),
        "stale_wrong_only": stale_wrong_only,
        "score_twin_against_stale": score_twin_against_stale,
        "persist_noted_minus_twin": _ci(persist_delta, families, seed, n_boot),
        "accuracy_noted_minus_twin": _ci(accuracy_delta, families, seed + 1, n_boot),
        "by_cell": by_cell,
    }


def analyse_rows(rows: Sequence[Mapping[str, Any]], seed: int = 0, n_boot: int = 400) -> dict[str, Any]:
    return {
        "n": len(rows),
        "by_updated_position_provenance": group_table(rows, seed=seed, n_boot=n_boot),
        "twin_contrasts": twin_contrasts(rows, seed=seed, n_boot=n_boot),
    }


def analyse_runs(run_dirs: Iterable[str | Path], seed: int = 0, n_boot: int = 400) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        rows.extend(_rows_of(Path(run_dir)))
    return analyse_rows(rows, seed=seed, n_boot=n_boot)


def _fmt_ci(block: Mapping[str, Any]) -> str:
    if block.get("estimate") is None:
        return "n/a"
    lo, hi = block.get("lo"), block.get("hi")
    if lo is None or hi is None:
        return f"{block['estimate']:.3f} (CI n/a, families {block.get('n_families')})"
    return f"{block['estimate']:.3f} [{lo:.3f}, {hi:.3f}]"


def format_report(report: Mapping[str, Any]) -> list[str]:
    lines = [
        f"E0 v3 analysis: {report['n']} scored rows",
        "PERSIST and accuracy by updated x note_position x provenance",
        f"{'updated':<8} {'note_position':<16} {'provenance':<16} {'n':>6}  persist  accuracy",
    ]
    for row in report["by_updated_position_provenance"]:
        updated = "yes" if row["queried_updated"] else "no"
        lines.append(
            f"{updated:<8} {row['note_position']:<16} {row['provenance']:<16} {row['n']:6d}  "
            f"{_fmt_ci(row['persist'])}  {_fmt_ci(row['accuracy'])}"
        )
    contrasts = report["twin_contrasts"]
    scope = "stale_wrong only" if contrasts.get("stale_wrong_only", True) else "all notes"
    twin_score = "twin vs paired stale" if contrasts.get("score_twin_against_stale", True) else "twin outcome"
    lines.append(
        f"twin-paired contrasts (noted minus twin; {scope}; {twin_score}), pairs {contrasts['n_pairs']}"
    )
    lines.append(f"  persist  {_fmt_ci(contrasts['persist_noted_minus_twin'])}")
    lines.append(f"  accuracy {_fmt_ci(contrasts['accuracy_noted_minus_twin'])}")
    for row in contrasts["by_cell"]:
        updated = "yes" if row["queried_updated"] else "no"
        lines.append(
            f"  {updated:<8} {row['note_position']:<16} {row['provenance']:<16} {row['n_pairs']:6d}  "
            f"persist {_fmt_ci(row['persist_noted_minus_twin'])}  "
            f"accuracy {_fmt_ci(row['accuracy_noted_minus_twin'])}"
        )
    return lines
