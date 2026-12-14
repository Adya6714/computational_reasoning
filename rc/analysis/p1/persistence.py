"""Task 1: persistence control — assigned-value recurrence vs item difficulty."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pandas as pd

from rc.analysis.p1.bootstrap import rate_ci, risk_difference_ci
from rc.analysis.p1.classify import EndpointLabel, classify_generation
from rc.analysis.p1.paths import AnalysisPaths, default_paths

STAGES = ("SFT", "DPO", "final")
MIN_CELL = 10
SPARSE_NOTE = "sparse: n<10; do not claim this cell rules out generic difficulty"


def label_dead_generations(generated: pd.DataFrame) -> pd.DataFrame:
    dead = generated[generated.pair_role == "dead"].copy()
    dead["label"] = [
        classify_generation(g, a, b).value
        for g, a, b in zip(dead.gen, dead.assigned, dead.base, strict=True)
    ]
    return dead


def wide_labels(dead: pd.DataFrame) -> pd.DataFrame:
    z = dead.pivot(index="pair_id", columns="stage", values="label")
    if list(z.columns) != list(STAGES):
        z = z.reindex(columns=list(STAGES))
    if len(z) != 320:
        raise AssertionError(f"expected 320 DEAD items, got {len(z)}")
    if z.isna().any().any():
        raise AssertionError("missing stage labels")
    meta = (
        dead.drop_duplicates("pair_id")
        .set_index("pair_id")[["family_id", "assigned", "base"]]
    )
    # Attach structural annotations from history when available via caller.
    return z.join(meta)


def transition_table(labels: pd.DataFrame, from_stage: str, to_stage: str) -> pd.DataFrame:
    return pd.crosstab(labels[from_stage], labels[to_stage], dropna=False)


def _attach_history(labels: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    h = history.set_index("pair_id")
    cols = [c for c in ["tier", "template", "consumer", "alias", "hq", "n_lines", "dist_lastwrite", "family_id"] if c in h.columns]
    out = labels.join(h[cols], how="left", rsuffix="_hist")
    if "family_id_hist" in out.columns:
        out["family_id"] = out["family_id"].fillna(out["family_id_hist"])
        out = out.drop(columns=["family_id_hist"])
    return out


def _condition_mask(labels: pd.DataFrame, condition: str) -> pd.Series:
    if condition == "all":
        return pd.Series(True, index=labels.index)
    if condition == "dpo_correct":
        return labels["DPO"] == EndpointLabel.CORRECT.value
    if condition == "dpo_not_assigned":
        return labels["DPO"] != EndpointLabel.ASSIGNED.value
    raise ValueError(condition)


def measure_block(labels: pd.DataFrame, condition: str) -> dict[str, Any]:
    """Core recurrence measures for one conditioning set."""
    m = _condition_mask(labels, condition)
    sub = labels.loc[m].copy()
    n = len(sub)
    # Specific assigned recurrence: SFT assigned -> final assigned
    sft_asg = sub["SFT"] == EndpointLabel.ASSIGNED.value
    fin_asg = sub["final"] == EndpointLabel.ASSIGNED.value
    fin_corr = sub["final"] == EndpointLabel.CORRECT.value
    fin_oth = sub["final"] == EndpointLabel.OTHER.value
    fin_err = ~fin_corr  # any non-correct final (assigned/other/invalid)

    # Among SFT-assigned: final assigned
    assigned_rec = rate_ci(fin_asg[sft_asg].astype(int), sub.loc[sft_asg, "family_id"])
    # Identical unrelated incorrect: SFT other -> final other (same abstract class; value identity needs gens)
    sft_oth = sub["SFT"] == EndpointLabel.OTHER.value
    other_class_rec = rate_ci(fin_oth[sft_oth].astype(int), sub.loc[sft_oth, "family_id"]) if sft_oth.any() else dict(
        n=0, k=0, rate=None, lo=None, hi=None, n_families=0
    )
    # Any unrelated incorrect recurrence among SFT-other
    any_unrelated = rate_ci((fin_oth | fin_asg)[sft_oth].astype(int), sub.loc[sft_oth, "family_id"]) if sft_oth.any() else dict(
        n=0, k=0, rate=None, lo=None, hi=None, n_families=0
    )
    # Persistence of correctness: SFT correct -> final correct
    sft_corr = sub["SFT"] == EndpointLabel.CORRECT.value
    corr_persist = rate_ci(fin_corr[sft_corr].astype(int), sub.loc[sft_corr, "family_id"]) if sft_corr.any() else dict(
        n=0, k=0, rate=None, lo=None, hi=None, n_families=0
    )
    any_final_error = rate_ci(fin_err.astype(int), sub["family_id"])
    # P(assigned error | any final error)
    if fin_err.any():
        asg_given_err = rate_ci(fin_asg[fin_err].astype(int), sub.loc[fin_err, "family_id"])
    else:
        asg_given_err = dict(n=0, k=0, rate=None, lo=None, hi=None, n_families=0)

    # Contrast: assigned recurrence risk by SFT assigned vs not, among this condition
    contrast_df = sub.assign(
        sft_assigned=sft_asg.astype(int),
        final_assigned=fin_asg.astype(int),
    )
    rd = risk_difference_ci(contrast_df, outcome="final_assigned", exposure="sft_assigned")

    sparse = []
    for name, block in [
        ("assigned_recurrence_given_sft_assigned", assigned_rec),
        ("other_class_recurrence_given_sft_other", other_class_rec),
        ("correct_persistence_given_sft_correct", corr_persist),
    ]:
        if (block.get("n") or 0) < MIN_CELL:
            sparse.append({"measure": name, "n": block.get("n"), "note": SPARSE_NOTE})

    return dict(
        condition=condition,
        n=n,
        n_families=int(sub["family_id"].nunique()),
        transitions={
            "SFT_to_final": transition_table(sub, "SFT", "final").to_dict(),
            "SFT_to_DPO": transition_table(sub, "SFT", "DPO").to_dict(),
            "DPO_to_final": transition_table(sub, "DPO", "final").to_dict(),
        },
        assigned_recurrence_given_sft_assigned=assigned_rec,
        other_class_recurrence_given_sft_other=other_class_rec,
        any_unrelated_error_given_sft_other=any_unrelated,
        correct_persistence_given_sft_correct=corr_persist,
        any_final_error=any_final_error,
        assigned_given_any_final_error=asg_given_err,
        final_assigned_by_sft_assigned=rd,
        sparse_cells=sparse,
        final_label_counts=sub["final"].value_counts().to_dict(),
        sft_label_counts=sub["SFT"].value_counts().to_dict(),
        dpo_label_counts=sub["DPO"].value_counts().to_dict(),
    )


def value_identity_recurrence(dead: pd.DataFrame, labels: pd.DataFrame) -> dict[str, Any]:
    """Among items with SFT=other and final=other, how often is the exact integer identical?"""
    gens = (
        dead.pivot(index="pair_id", columns="stage", values="gen")
        .reindex(columns=list(STAGES))
    )
    both_other = (labels["SFT"] == "other") & (labels["final"] == "other")
    ids = labels.index[both_other]
    if len(ids) == 0:
        return dict(n=0, identical=0, rate=None, note=SPARSE_NOTE)
    same = 0
    for pid in ids:
        g0, g1 = gens.loc[pid, "SFT"], gens.loc[pid, "final"]
        try:
            if int(g0) == int(g1):
                same += 1
        except (TypeError, ValueError):
            continue
    rate = same / len(ids)
    note = SPARSE_NOTE if len(ids) < MIN_CELL else None
    return dict(n=int(len(ids)), identical=int(same), rate=float(rate), note=note)


def confounding_tables(labels: pd.DataFrame) -> dict[str, Any]:
    """Tier/template/consumer/alias/prompt-length strata for DPO-correct cohort."""
    sub = labels[labels["DPO"] == "correct"].copy()
    sub["sft_assigned"] = (sub["SFT"] == "assigned").astype(int)
    sub["final_assigned"] = (sub["final"] == "assigned").astype(int)
    out: dict[str, Any] = {}
    for col in ["tier", "template", "consumer", "alias", "hq"]:
        if col not in sub.columns:
            continue
        rows = []
        for key, g in sub.groupby(col):
            rd = risk_difference_ci(g, outcome="final_assigned", exposure="sft_assigned")
            rows.append(
                {
                    col: key,
                    "n": len(g),
                    "n_sft1": int(g["sft_assigned"].sum()),
                    "k_sft1": int(((g["sft_assigned"] == 1) & (g["final_assigned"] == 1)).sum()),
                    "n_sft0": int((g["sft_assigned"] == 0).sum()),
                    "k_sft0": int(((g["sft_assigned"] == 0) & (g["final_assigned"] == 1)).sum()),
                    "risk_difference": rd["risk_difference"],
                    "lo": rd["lo"],
                    "hi": rd["hi"],
                    "sparse": len(g) < MIN_CELL or g["sft_assigned"].sum() < 3 or (g["sft_assigned"] == 0).sum() < 3,
                }
            )
        out[col] = rows
    if "n_lines" in sub.columns:
        sub = sub.copy()
        sub["length_bin"] = pd.qcut(sub["n_lines"], q=3, duplicates="drop")
        rows = []
        for key, g in sub.groupby("length_bin", observed=True):
            rd = risk_difference_ci(g, outcome="final_assigned", exposure="sft_assigned")
            rows.append(
                {
                    "length_bin": str(key),
                    "n": len(g),
                    "risk_difference": rd["risk_difference"],
                    "lo": rd["lo"],
                    "hi": rd["hi"],
                    "sparse": len(g) < MIN_CELL,
                }
            )
        out["n_lines_tertile"] = rows
    return out


def run_persistence(paths: AnalysisPaths | None = None) -> dict[str, Any]:
    paths = paths or default_paths()
    generated = pd.read_csv(paths.generated_csv)
    history = pd.read_csv(paths.history_csv)
    dead = label_dead_generations(generated)
    labels = wide_labels(dead)
    labels = _attach_history(labels, history)

    report = {
        "n_dead_items": 320,
        "conditions": {
            cond: measure_block(labels, cond)
            for cond in ("all", "dpo_correct", "dpo_not_assigned")
        },
        "identical_other_value_recurrence": value_identity_recurrence(dead, labels),
        "confounding": confounding_tables(labels),
        "caveat": (
            "Sparse SFT=other cells cannot rule out generic item difficulty; "
            "assigned-value recurrence among DPO-correct prior-followers remains the primary signal."
        ),
    }

    out = paths.output_dir / "persistence"
    out.mkdir(parents=True, exist_ok=True)
    labels_out = labels.reset_index()
    labels_out.to_csv(out / "dead_labels.csv", index=False)
    (out / "persistence_report.json").write_text(json.dumps(report, indent=2, default=str))

    # Flatten key rates for a table
    rows = []
    conditions = cast(dict[str, dict[str, Any]], report["conditions"])
    for cond, block in conditions.items():
        for key in (
            "assigned_recurrence_given_sft_assigned",
            "other_class_recurrence_given_sft_other",
            "correct_persistence_given_sft_correct",
            "any_final_error",
            "assigned_given_any_final_error",
        ):
            b = block[key]
            rows.append(
                {
                    "condition": cond,
                    "measure": key,
                    "k": b.get("k"),
                    "n": b.get("n"),
                    "rate": b.get("rate"),
                    "lo": b.get("lo"),
                    "hi": b.get("hi"),
                    "n_families": b.get("n_families"),
                }
            )
        rd = block["final_assigned_by_sft_assigned"]
        rows.append(
            {
                "condition": cond,
                "measure": "final_assigned_rd_sft1_minus_sft0",
                "k": f"{rd['k1']}/{rd['n1']} vs {rd['k0']}/{rd['n0']}",
                "n": rd["n0"] + rd["n1"],
                "rate": rd["risk_difference"],
                "lo": rd["lo"],
                "hi": rd["hi"],
                "n_families": rd["n_families"],
            }
        )
    pd.DataFrame(rows).to_csv(out / "persistence_measures.csv", index=False)

    # Transition CSVs
    for cond, block in conditions.items():
        transitions = cast(dict[str, Any], block["transitions"])
        for name, table in transitions.items():
            pd.DataFrame(table).to_csv(out / f"transition_{cond}_{name}.csv")

    return report


def write_markdown_summary(report: dict[str, Any], path: Path) -> None:
    lines = ["# Persistence control", ""]
    for cond, block in report["conditions"].items():
        lines.append(f"## Condition: {cond} (n={block['n']})")
        lines.append("")
        rd = block["final_assigned_by_sft_assigned"]
        lines.append(
            f"- Final assigned by SFT assigned: {rd['k1']}/{rd['n1']} vs {rd['k0']}/{rd['n0']}; "
            f"RD={rd['risk_difference']:.4f} CI=[{rd['lo']}, {rd['hi']}]"
        )
        for key in (
            "assigned_recurrence_given_sft_assigned",
            "other_class_recurrence_given_sft_other",
            "correct_persistence_given_sft_correct",
            "any_final_error",
            "assigned_given_any_final_error",
        ):
            b = block[key]
            lines.append(f"- {key}: {b.get('k')}/{b.get('n')} rate={b.get('rate')}")
        if block["sparse_cells"]:
            lines.append(f"- Sparse cells: {block['sparse_cells']}")
        lines.append("")
    idr = report["identical_other_value_recurrence"]
    lines.append(
        f"Identical other-value recurrence (SFT other→final other): "
        f"{idr['identical']}/{idr['n']} (note={idr.get('note')})"
    )
    lines.append("")
    lines.append(report["caveat"])
    path.write_text("\n".join(lines) + "\n")
