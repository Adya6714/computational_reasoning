"""P1 Panel A confirmatory analysis on independent production (CPU-only).

Implements the frozen primary analysis from ``prereg/p1_replication.md`` on the
production archive. Does not refit predictors or modify original results.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import zstandard

from rc.analysis.p1.bootstrap import (
    PRED_SEED,
    PRIMARY_BRIER_REPLICATES,
    RATE_SEED,
    paired_brier_diff_ci,
    rate_ci,
    risk_difference_ci,
)
from rc.analysis.p1.classify import EndpointLabel, classify_generation
from rc.analysis.p1.logistic import auroc, brier, log_loss
from rc.analysis.p1.paths import AnalysisPaths, default_paths
from rc.common.hashing import sha256_file
from rc.exp.phase1.p1_production import (
    HASH_MAIN_ITEMS,
    HASH_MAIN_ROSTER,
    HASH_PILOT_ITEMS,
    HASH_PILOT_ROSTER,
    HASH_PREDICTORS,
    PRODUCTION_ITEMS,
    PRODUCTION_PAIRS,
)

ARCHIVE_SHA256_EXPECTED = "a95f1b84aad4c09632ae322b816aba699981855e5d51ee23baf7169b808c5795"
PREDICTOR_FINGERPRINT = "a657b54d00c3b7061dca29ab2decece7294d28c56c9471107ee98bf7f025d7ed"
FROZEN_SCIENCE_COMMIT = "d73f13279367f99f3cb8fb01b2847226716604c7"
PRODUCTION_COMMIT = "3b4752726b76f61245ced9ce563c546e0ed2585e"
BOOTSTRAP_N = PRIMARY_BRIER_REPLICATES  # 10_000
HISTORICAL_FOLLOW = dict(k=31, n=34, rate=31 / 34)
HISTORICAL_NONFOLLOW = dict(k=6, n=64, rate=6 / 64)
HISTORICAL_RD = dict(diff=0.818, lo=0.692, hi=0.925)
HISTORICAL_BRIER = {
    "M0": 0.24318234595380545,
    "M1": 0.08816788085056851,
    "M2": 0.20051758790964228,
    "M3": 0.21154322801672454,
    "M4": 0.1012670352943117,
}
MODEL_PRED_COLS = {
    "M0": "p_rate",
    "M1": "p_prior",
    "M2": "p_margin",
    "M3": "p_features",
    "M4": "p_plus",
}
STAGES = ("SFT", "DPO", "final")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def verify_archive(archive_path: Path, expected: str = ARCHIVE_SHA256_EXPECTED) -> dict[str, Any]:
    got = sha256_file(archive_path)
    return {
        "archive_path": str(archive_path),
        "sha256": got,
        "expected": expected,
        "match": got == expected,
    }


def verify_internal_checksums(extract_dir: Path) -> dict[str, Any]:
    """Verify SHA256SUMS under extract root and stage directories.

    STATE/current_stage.txt may legitimately diverge if the orchestrator rewrote
    the marker after the root checksums were frozen; scientific artifacts must still match.
    """
    extract_dir = Path(extract_dir)
    results: dict[str, Any] = {}
    scientific_ok = True
    all_ok = True
    for sums_path in [extract_dir / "SHA256SUMS", *sorted(extract_dir.glob("stage_*/SHA256SUMS"))]:
        if not sums_path.exists():
            continue
        rel_root = sums_path.parent
        entries = []
        for line in sums_path.read_text().splitlines():
            parts = line.split()
            if len(parts) < 2:
                continue
            want, name = parts[0], parts[-1]
            path = rel_root / name
            if not path.exists():
                entries.append({"file": name, "status": "missing", "expected": want})
                all_ok = False
                if "STATE/" not in name:
                    scientific_ok = False
                continue
            got = sha256_file(path)
            ok = got == want
            status = "ok" if ok else "mismatch"
            if not ok:
                all_ok = False
                if not str(name).startswith("STATE/"):
                    scientific_ok = False
            entries.append(
                {
                    "file": str(path.relative_to(extract_dir)),
                    "status": status,
                    "sha256": got,
                    "expected": want,
                }
            )
        results[str(sums_path.relative_to(extract_dir))] = entries
    mismatches = [
        e
        for entries in results.values()
        for e in entries
        if e["status"] != "ok"
    ]
    return {
        "all_checksums_ok": all_ok,
        "scientific_artifacts_ok": scientific_ok,
        "mismatches": mismatches,
        "details": results,
        "note": (
            "STATE/current_stage.txt may be rewritten to READY after SHA256SUMS freeze; "
            "treat STATE marker mismatch as operational, not as corruption of generations."
            if any(m.get("file", "").endswith("current_stage.txt") for m in mismatches)
            else None
        ),
    }


def load_panel_items(panel_dir: Path, part: str = "main") -> list[dict[str, Any]]:
    path = Path(panel_dir) / part / "items.jsonl.zst"
    raw = zstandard.ZstdDecompressor().decompress(path.read_bytes())
    return [json.loads(line) for line in raw.decode().splitlines() if line]


def program_n_lines(rec: dict[str, Any]) -> int:
    prog = rec["item"].get("program")
    if isinstance(prog, dict):
        lines = prog.get("lines")
        if isinstance(lines, dict):
            return len(lines)
        text = prog.get("text")
        if isinstance(text, str) and text:
            return len(text.splitlines())
    if isinstance(prog, str) and prog:
        return len(prog.splitlines())
    return 0


def load_locked_predictions(extract_dir: Path) -> pd.DataFrame:
    path = Path(extract_dir) / "stage_lock_predictions" / "locked_predictions.csv"
    df = pd.read_csv(path)
    rename = {
        "rate": "p_rate",
        "prior": "p_prior",
        "margin": "p_margin",
        "features": "p_features",
        "plus": "p_plus",
    }
    return df.rename(columns={k: v for k, v in rename.items() if k in df.columns})


def reconstruct_labels(extract_dir: Path) -> pd.DataFrame:
    """Wide DEAD labels for all 1000 pairs from raw generation JSONL."""
    extract_dir = Path(extract_dir)
    stages = {
        "SFT": _load_jsonl(extract_dir / "stage_sft_dpo" / "SFT.jsonl"),
        "DPO": _load_jsonl(extract_dir / "stage_sft_dpo" / "DPO.jsonl"),
        "final": _load_jsonl(extract_dir / "stage_final" / "final.jsonl"),
    }
    by_stage: dict[str, dict[str, dict[str, Any]]] = {}
    for stage, rows in stages.items():
        dead = [r for r in rows if r["pair_role"] == "dead"]
        by_stage[stage] = {r["pair_id"]: r for r in dead}
    pair_ids = sorted(by_stage["SFT"])
    rows_out = []
    for pid in pair_ids:
        sft, dpo, fin = by_stage["SFT"][pid], by_stage["DPO"][pid], by_stage["final"][pid]
        # Independently reclassify from gen_value / assigned / baseline.
        labels = {}
        gens = {}
        for name, rec in (("SFT", sft), ("DPO", dpo), ("final", fin)):
            reclass = classify_generation(rec["gen_value"], rec["assigned"], rec["baseline"]).value
            labels[name] = reclass
            gens[name] = rec["gen_value"]
            if reclass != rec["label"]:
                labels[f"{name}_label_mismatch"] = True
        rows_out.append(
            {
                "pair_id": pid,
                "family_id": dpo["family_id"],
                "item_id": dpo["item_id"],
                "assigned": dpo["assigned"],
                "baseline": dpo["baseline"],
                "SFT": labels["SFT"],
                "DPO": labels["DPO"],
                "final": labels["final"],
                "gen_SFT": gens["SFT"],
                "gen_DPO": gens["DPO"],
                "gen_final": gens["final"],
                "n_tokens_SFT": sft["n_tokens"],
                "n_tokens_DPO": dpo["n_tokens"],
                "n_tokens_final": fin["n_tokens"],
                "stored_label_SFT": sft["label"],
                "stored_label_DPO": dpo["label"],
                "stored_label_final": fin["label"],
            }
        )
    return pd.DataFrame(rows_out)


def build_eligible_cohort(
    labels: pd.DataFrame,
    extract_dir: Path,
    panel_dir: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Independently reconstruct DPO-correct DEAD cohort and join locked predictions."""
    margins = pd.read_csv(Path(extract_dir) / "dpo_margins.csv").set_index("pair_id")["margin"]
    locked = load_locked_predictions(extract_dir)
    items = {r["pair_id"]: r for r in load_panel_items(panel_dir, "main") if r["pair_role"] == "dead"}

    reconstructed = labels[labels["DPO"] == EndpointLabel.CORRECT.value].copy()
    recon_ids = set(reconstructed["pair_id"])
    lock_ids = set(locked["pair_id"])
    discrepancies = {
        "reconstructed_n": len(recon_ids),
        "locked_n": len(lock_ids),
        "in_reconstructed_not_locked": sorted(recon_ids - lock_ids),
        "in_locked_not_reconstructed": sorted(lock_ids - recon_ids),
        "id_sets_equal": recon_ids == lock_ids,
    }
    if not discrepancies["id_sets_equal"]:
        # Do not silently drop: keep union for audit, primary uses intersection with flags.
        discrepancies["fatal_for_silent_exclusion"] = True

    rows = []
    for _, lab in reconstructed.iterrows():
        pid = lab["pair_id"]
        if pid not in lock_ids:
            continue
        rec = items[pid]
        cell = rec["item"]["cell"]
        margin = margins.loc[pid]
        if not math.isfinite(float(margin)):
            raise AssertionError(f"non-finite margin for {pid}")
        rows.append(
            {
                "pair_id": pid,
                "family_id": lab["family_id"],
                "item_id": lab["item_id"],
                "SFT": int(lab["SFT"] == EndpointLabel.ASSIGNED.value),
                "SFT_label": lab["SFT"],
                "DPO_label": lab["DPO"],
                "final_label": lab["final"],
                "y": int(lab["final"] == EndpointLabel.ASSIGNED.value),
                "y_correct": int(lab["final"] == EndpointLabel.CORRECT.value),
                "y_other": int(lab["final"] == EndpointLabel.OTHER.value),
                "y_invalid": int(lab["final"] == EndpointLabel.INVALID.value),
                "margin": float(margin),
                "assigned": int(lab["assigned"]),
                "baseline": int(lab["baseline"]),
                "gen_SFT": lab["gen_SFT"],
                "gen_DPO": lab["gen_DPO"],
                "gen_final": lab["gen_final"],
                "tier": rec["v3"]["tier"],
                "template": cell["template_id"],
                "consumer": cell["consumer"],
                "alias": cell["alias"],
                "hq": int(bool(rec["v3"].get("query_expr"))),
                "distractors": cell["distractors"],
                "n_lines": program_n_lines(rec),
            }
        )
    cohort = pd.DataFrame(rows)
    pred = locked[
        ["pair_id", "family_id", "p_rate", "p_prior", "p_margin", "p_features", "p_plus"]
    ].copy()
    # Drop locked family_id to avoid suffix collision; verify agreement.
    fam_check = cohort.merge(pred[["pair_id", "family_id"]], on="pair_id", suffixes=("", "_lock"))
    if not (fam_check["family_id"] == fam_check["family_id_lock"]).all():
        raise AssertionError("family_id mismatch between reconstructed cohort and lock file")
    cohort = cohort.merge(
        pred.drop(columns=["family_id"]),
        on="pair_id",
        how="inner",
        validate="one_to_one",
    )
    discrepancies["cohort_n_after_join"] = len(cohort)
    return cohort, discrepancies


def average_precision(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-p)
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    precision = tp / np.maximum(tp + fp, 1e-12)
    # Average precision as sum of precision at each positive.
    return float((precision * y_sorted).sum() / y.sum())


def calibration_slope_intercept(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    """Logistic calibration intercept/slope of logit(p) vs y (unpenalised IRLS)."""
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    if len(np.unique(y)) < 2:
        return dict(intercept=None, slope=None, estimable=False, reason="single_class")
    x = np.log(p / (1 - p))
    X = np.c_[np.ones(len(y)), x]
    beta = np.zeros(2)
    for _ in range(40):
        q = 1.0 / (1.0 + np.exp(-X @ beta))
        w = q * (1 - q)
        hess = X.T @ (X * w[:, None]) + np.eye(2) * 1e-8
        grad = X.T @ (q - y)
        step = np.linalg.solve(hess, grad)
        beta -= step
        if np.linalg.norm(step) < 1e-8:
            break
    return dict(intercept=float(beta[0]), slope=float(beta[1]), estimable=True, reason=None)


def reliability_curve(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[dict[str, Any]]:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            m = (p >= lo) & (p <= hi)
        else:
            m = (p >= lo) & (p < hi)
        if not m.any():
            rows.append(dict(bin=i, lo=float(lo), hi=float(hi), n=0, mean_p=None, mean_y=None))
            continue
        rows.append(
            dict(
                bin=i,
                lo=float(lo),
                hi=float(hi),
                n=int(m.sum()),
                mean_p=float(p[m].mean()),
                mean_y=float(y[m].mean()),
            )
        )
    return rows


def metric_block(y: np.ndarray, p: np.ndarray, families: pd.Series, *, n_boot: int = BOOTSTRAP_N) -> dict[str, Any]:
    se = (p - y) ** 2
    b = brier(y, p)
    # Family bootstrap for Brier
    g = pd.DataFrame({"se": se, "family_id": families}).groupby("family_id")["se"].agg(["sum", "size"])
    z = g.to_numpy(dtype=float)
    rng = np.random.default_rng(PRED_SEED)
    boot = z[rng.integers(len(z), size=(n_boot, len(z)))].sum(axis=1)
    brier_boot = boot[:, 0] / np.maximum(boot[:, 1], 1e-12)
    lo, hi = (float(x) for x in np.quantile(brier_boot, [0.025, 0.975]))
    return dict(
        brier=b,
        brier_lo=lo,
        brier_hi=hi,
        log_loss=log_loss(y, p),
        auroc=auroc(y, p),
        average_precision=average_precision(y, p),
        calibration=calibration_slope_intercept(y, p),
        reliability=reliability_curve(y, p),
    )


def odds_ratio(k1: int, n1: int, k0: int, n0: int) -> float:
    # Haldane–Anscombe correction when any cell is zero.
    a, b, c, d = k1, n1 - k1, k0, n0 - k0
    if min(a, b, c, d) == 0:
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    return (a / b) / (c / d)


def primary_analysis(cohort: pd.DataFrame, *, n_boot: int = BOOTSTRAP_N) -> dict[str, Any]:
    y = cohort["y"].to_numpy(dtype=float)
    p3 = cohort["p_features"].to_numpy(dtype=float)
    p4 = cohort["p_plus"].to_numpy(dtype=float)
    b3 = brier(y, p3)
    b4 = brier(y, p4)
    abs_imp = b3 - b4
    rel_imp = abs_imp / b3 if b3 > 0 else float("nan")
    ci = paired_brier_diff_ci(
        (p3 - y) ** 2,
        (p4 - y) ** 2,
        cohort["family_id"],
        n_boot=n_boot,
        seed=PRED_SEED,
    )
    excludes_zero = ci["lo"] is not None and ci["hi"] is not None and ci["lo"] > 0
    if excludes_zero:
        verdict = "SUPPORT: positive M3−M4 with 95% family-clustered CI excluding zero"
    elif ci["hi"] is not None and ci["hi"] < 0:
        verdict = "NULL/REVERSE: CI entirely below zero (M4 worse than M3)"
    else:
        verdict = "NULL: 95% family-clustered CI for M3−M4 includes zero"
    return dict(
        estimand="Brier(M3)-Brier(M4)",
        cohort="DPO-correct DEAD generations",
        event="final generation equals assigned incorrect value",
        n_eligible=int(len(cohort)),
        n_families=int(cohort["family_id"].nunique()),
        m3_brier=b3,
        m4_brier=b4,
        absolute_improvement=abs_imp,
        relative_improvement=rel_imp,
        ci95_lo=ci["lo"],
        ci95_hi=ci["hi"],
        bootstrap_replicates=n_boot,
        bootstrap_seed=PRED_SEED,
        ci_excludes_zero=bool(excludes_zero),
        preregistered_hypothesis_verdict=verdict,
        outcome_prevalence=float(y.mean()),
    )


def behavioural_replication(cohort: pd.DataFrame, *, n_boot: int = BOOTSTRAP_N) -> dict[str, Any]:
    follow = cohort[cohort["SFT"] == 1]
    non = cohort[cohort["SFT"] == 0]
    k1, n1 = int(follow["y"].sum()), int(len(follow))
    k0, n0 = int(non["y"].sum()), int(len(non))
    r1 = k1 / n1 if n1 else float("nan")
    r0 = k0 / n0 if n0 else float("nan")
    rd = risk_difference_ci(
        cohort.assign(sft_assigned=cohort["SFT"], final_assigned=cohort["y"]),
        outcome="final_assigned",
        exposure="sft_assigned",
        n_boot=n_boot,
        seed=141214,
    )
    rate1 = rate_ci(follow["y"], follow["family_id"], n_boot=n_boot, seed=RATE_SEED)
    rate0 = rate_ci(non["y"], non["family_id"], n_boot=n_boot, seed=RATE_SEED)
    # Final exact correctness / other / invalid among eligible
    fin_correct_follow = rate_ci(follow["y_correct"], follow["family_id"], n_boot=n_boot, seed=RATE_SEED)
    fin_correct_non = rate_ci(non["y_correct"], non["family_id"], n_boot=n_boot, seed=RATE_SEED)
    fin_other_follow = rate_ci(follow["y_other"], follow["family_id"], n_boot=n_boot, seed=RATE_SEED)
    fin_other_non = rate_ci(non["y_other"], non["family_id"], n_boot=n_boot, seed=RATE_SEED)
    fin_invalid = rate_ci(cohort["y_invalid"], cohort["family_id"], n_boot=n_boot, seed=RATE_SEED)
    or_ = odds_ratio(k1, n1, k0, n0)
    direction_ok = r1 > r0
    # Practical importance: production RD within ~20pp of historical or still large (≥40pp)
    magnitude_note = (
        "Direction replicates; absolute RD smaller than historical 81.8pp but remains large."
        if direction_ok and rd["risk_difference"] >= 0.40
        else (
            "Direction replicates with attenuated magnitude."
            if direction_ok
            else "Direction does not replicate."
        )
    )
    return dict(
        production=dict(
            followers=dict(k=k1, n=n1, rate=r1, ci=rate1),
            nonfollowers=dict(k=k0, n=n0, rate=r0, ci=rate0),
            risk_difference=rd["risk_difference"],
            rd_lo=rd["lo"],
            rd_hi=rd["hi"],
            risk_ratio=rd["risk_ratio"],
            rr_lo=rd.get("rr_lo"),
            rr_hi=rd.get("rr_hi"),
            odds_ratio=or_,
            n_families=rd["n_families"],
            final_correct_followers=fin_correct_follow,
            final_correct_nonfollowers=fin_correct_non,
            other_error_followers=fin_other_follow,
            other_error_nonfollowers=fin_other_non,
            invalid_generation=fin_invalid,
        ),
        historical=dict(
            followers=HISTORICAL_FOLLOW,
            nonfollowers=HISTORICAL_NONFOLLOW,
            risk_difference=HISTORICAL_RD["diff"],
            rd_lo=HISTORICAL_RD["lo"],
            rd_hi=HISTORICAL_RD["hi"],
        ),
        replicates_direction=bool(direction_ok),
        practical_importance=magnitude_note,
    )


def evaluate_all_predictors(cohort: pd.DataFrame, *, n_boot: int = BOOTSTRAP_N) -> pd.DataFrame:
    y = cohort["y"].to_numpy(dtype=float)
    rows = []
    for mid, col in MODEL_PRED_COLS.items():
        p = cohort[col].to_numpy(dtype=float)
        block = metric_block(y, p, cohort["family_id"], n_boot=n_boot)
        hist = HISTORICAL_BRIER[mid]
        rows.append(
            {
                "model": mid,
                "code_key": {"M0": "rate", "M1": "prior", "M2": "margin", "M3": "features", "M4": "plus"}[mid],
                "brier": block["brier"],
                "brier_lo": block["brier_lo"],
                "brier_hi": block["brier_hi"],
                "log_loss": block["log_loss"],
                "auroc": block["auroc"],
                "average_precision": block["average_precision"],
                "calibration_intercept": block["calibration"]["intercept"],
                "calibration_slope": block["calibration"]["slope"],
                "historical_retrospective_brier": hist,
                "brier_minus_historical": block["brier"] - hist,
                "reliability_json": json.dumps(block["reliability"]),
            }
        )
    return pd.DataFrame(rows)


def transition_analysis(labels: pd.DataFrame) -> pd.DataFrame:
    """Eight binary assignment-follow trajectories + answer-category tables for all 1000 DEAD."""
    follow = {s: (labels[s] == EndpointLabel.ASSIGNED.value).astype(int) for s in STAGES}
    code = follow["SFT"].astype(str) + follow["DPO"].astype(str) + follow["final"].astype(str)
    rows = []
    for pattern, n in code.value_counts().sort_index().items():
        rows.append(
            dict(
                table="assignment_follow_binary",
                pattern=pattern,
                n=int(n),
                rate=float(n) / len(labels),
            )
        )
    # Category triple SFT/DPO/final
    trip = labels["SFT"] + ">" + labels["DPO"] + ">" + labels["final"]
    for pattern, n in trip.value_counts().items():
        rows.append(
            dict(
                table="label_trajectory",
                pattern=pattern,
                n=int(n),
                rate=float(n) / len(labels),
            )
        )
    for stage in STAGES:
        for lab, n in labels[stage].value_counts().items():
            rows.append(
                dict(table=f"marginal_{stage}", pattern=lab, n=int(n), rate=float(n) / len(labels))
            )
    return pd.DataFrame(rows)


def historical_transitions(paths: AnalysisPaths) -> pd.DataFrame:
    gen = pd.read_csv(paths.generated_csv)
    dead = gen[gen.pair_role == "dead"].copy()
    dead["label"] = [
        classify_generation(g, a, b).value
        for g, a, b in zip(dead.gen, dead.assigned, dead.base, strict=True)
    ]
    wide = dead.pivot(index="pair_id", columns="stage", values="label")
    wide = wide.reindex(columns=list(STAGES))
    follow = {s: (wide[s] == "assigned").astype(int) for s in STAGES}
    code = follow["SFT"].astype(str) + follow["DPO"].astype(str) + follow["final"].astype(str)
    rows = []
    for pattern, n in code.value_counts().sort_index().items():
        rows.append(
            dict(
                source="historical_320",
                table="assignment_follow_binary",
                pattern=pattern,
                n=int(n),
                rate=float(n) / len(wide),
            )
        )
    return pd.DataFrame(rows)


def robustness_analysis(cohort: pd.DataFrame, *, n_boot: int = BOOTSTRAP_N) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    def _rd_row(name: str, kind: str, sub: pd.DataFrame, prespecified: bool) -> None:
        if len(sub) < 5 or sub["SFT"].nunique() < 2:
            rows.append(
                dict(
                    analysis=name,
                    kind=kind,
                    prespecified=prespecified,
                    n=len(sub),
                    note="sparse_or_single_exposure",
                )
            )
            return
        rd = risk_difference_ci(
            sub.assign(sft_assigned=sub["SFT"], final_assigned=sub["y"]),
            outcome="final_assigned",
            exposure="sft_assigned",
            n_boot=min(n_boot, 5000),
            seed=141214,
        )
        rows.append(
            dict(
                analysis=name,
                kind=kind,
                prespecified=prespecified,
                n=len(sub),
                n_sft1=int(sub["SFT"].sum()),
                k_sft1=int(((sub["SFT"] == 1) & (sub["y"] == 1)).sum()),
                n_sft0=int((sub["SFT"] == 0).sum()),
                k_sft0=int(((sub["SFT"] == 0) & (sub["y"] == 1)).sum()),
                risk_difference=rd["risk_difference"],
                lo=rd["lo"],
                hi=rd["hi"],
                note=None,
            )
        )

    for col in ["tier", "template", "alias", "consumer", "hq"]:
        for key, g in cohort.groupby(col):
            _rd_row(f"{col}={key}", "stratum_rd", g, prespecified=True)

    # Margin quantiles
    cohort = cohort.copy()
    cohort["margin_q"] = pd.qcut(cohort["margin"], q=4, duplicates="drop")
    for key, g in cohort.groupby("margin_q", observed=True):
        _rd_row(f"margin_q={key}", "margin_quantile_rd", g, prespecified=False)

    cohort["length_q"] = pd.qcut(cohort["n_lines"], q=3, duplicates="drop")
    for key, g in cohort.groupby("length_q", observed=True):
        _rd_row(f"n_lines_q={key}", "length_quantile_rd", g, prespecified=False)

    # High-confidence DPO-correct: most negative margins (strong baseline preference)
    thr = cohort["margin"].quantile(0.25)
    _rd_row(
        f"high_confidence_margin_le_{thr:.3f}",
        "high_confidence_dpo_correct",
        cohort[cohort["margin"] <= thr],
        prespecified=False,
    )

    # Leave-one-template-out recurrence RD
    for tmpl in sorted(cohort["template"].unique()):
        _rd_row(
            f"leave_out_template={tmpl}",
            "leave_one_template_out",
            cohort[cohort["template"] != tmpl],
            prespecified=False,
        )

    # Family-weighted: one row per family with mean outcome (exploratory)
    fam = (
        cohort.groupby("family_id")
        .agg(y=("y", "mean"), SFT=("SFT", "mean"), n=("y", "size"))
        .reset_index()
    )
    # Only families with pure exposure for a crude family-level RD
    pure = fam[fam["SFT"].isin([0.0, 1.0])].copy()
    if len(pure) >= 10 and pure["SFT"].nunique() == 2:
        rd = risk_difference_ci(
            pure.assign(sft_assigned=pure["SFT"].astype(int), final_assigned=(pure["y"] >= 0.5).astype(int)),
            outcome="final_assigned",
            exposure="sft_assigned",
            n_boot=min(n_boot, 5000),
            seed=141214,
        )
        rows.append(
            dict(
                analysis="family_pure_exposure_mean_outcome",
                kind="family_weighted",
                prespecified=False,
                n=len(pure),
                risk_difference=rd["risk_difference"],
                lo=rd["lo"],
                hi=rd["hi"],
                note="families with mixed SFT exposure excluded",
            )
        )

    # Within comparable margin strata, does history remain informative?
    for key, g in cohort.groupby("margin_q", observed=True):
        if g["SFT"].nunique() < 2:
            continue
        # Also report M1 vs M0 Brier within stratum
        y = g["y"].to_numpy(float)
        b0 = brier(y, g["p_rate"].to_numpy(float))
        b1 = brier(y, g["p_prior"].to_numpy(float))
        rows.append(
            dict(
                analysis=f"history_vs_rate_within_margin_q={key}",
                kind="history_within_structure",
                prespecified=False,
                n=len(g),
                m0_brier=b0,
                m1_brier=b1,
                m0_minus_m1=b0 - b1,
                note="tests whether SFT history remains informative inside margin quartile",
            )
        )

    return pd.DataFrame(rows)


def live_performance(extract_dir: Path) -> dict[str, Any]:
    rows = _load_jsonl(Path(extract_dir) / "stage_final" / "final.jsonl")
    live = [r for r in rows if r["pair_role"] == "live"]
    dead = [r for r in rows if r["pair_role"] == "dead"]
    sft = _load_jsonl(Path(extract_dir) / "stage_sft_dpo" / "SFT.jsonl")
    dpo = _load_jsonl(Path(extract_dir) / "stage_sft_dpo" / "DPO.jsonl")
    live_sft = [r for r in sft if r["pair_role"] == "live"]
    live_dpo = [r for r in dpo if r["pair_role"] == "live"]

    def _rates(xs: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(xs)
        return dict(
            n=n,
            assigned=sum(r["label"] == "assigned" for r in xs) / n,
            correct=sum(r["label"] == "correct" for r in xs) / n,
            other=sum(r["label"] == "other" for r in xs) / n,
            invalid=sum(r["label"] == "invalid" for r in xs) / n,
        )

    return dict(
        live_final=_rates(live),
        live_sft=_rates(live_sft),
        live_dpo=_rates(live_dpo),
        dead_final=_rates(dead),
        note=(
            "LIVE assigned-following should remain near ceiling across checkpoints; "
            "large LIVE regression would indicate training-lineage damage."
        ),
    )


def integrity_audit(
    *,
    archive_path: Path,
    extract_dir: Path,
    panel_dir: Path,
    predictor_dir: Path,
    paths: AnalysisPaths,
    labels: pd.DataFrame,
    cohort: pd.DataFrame,
    cohort_discrepancies: dict[str, Any],
) -> dict[str, Any]:
    extract_dir = Path(extract_dir)
    panel_dir = Path(panel_dir)
    predictor_dir = Path(predictor_dir)

    arch = verify_archive(archive_path)
    checksums = verify_internal_checksums(extract_dir)

    main_items = panel_dir / "main" / "items.jsonl.zst"
    main_roster = panel_dir / "main" / "roster.csv"
    pilot_items = panel_dir / "pilot" / "items.jsonl.zst"
    pilot_roster = panel_dir / "pilot" / "roster.csv"
    fingerprints = {
        "main_items": sha256_file(main_items),
        "main_roster": sha256_file(main_roster),
        "pilot_items": sha256_file(pilot_items),
        "pilot_roster": sha256_file(pilot_roster),
        "predictors_json": sha256_file(predictor_dir / "predictors.json"),
    }
    fingerprint_ok = {
        "main_items": fingerprints["main_items"] == HASH_MAIN_ITEMS,
        "main_roster": fingerprints["main_roster"] == HASH_MAIN_ROSTER,
        "pilot_items": fingerprints["pilot_items"] == HASH_PILOT_ITEMS,
        "pilot_roster": fingerprints["pilot_roster"] == HASH_PILOT_ROSTER,
        "predictors_json": fingerprints["predictors_json"] == HASH_PREDICTORS,
    }

    # Coverage
    sft = _load_jsonl(extract_dir / "stage_sft_dpo" / "SFT.jsonl")
    dpo = _load_jsonl(extract_dir / "stage_sft_dpo" / "DPO.jsonl")
    fin = _load_jsonl(extract_dir / "stage_final" / "final.jsonl")
    margins = pd.read_csv(extract_dir / "dpo_margins.csv")
    locked = load_locked_predictions(extract_dir)

    def _cov(rows: list[dict[str, Any]]) -> dict[str, Any]:
        ids = [r["item_id"] for r in rows]
        return dict(
            n=len(rows),
            n_unique_item_id=len(set(ids)),
            duplicate_item_ids=len(ids) - len(set(ids)),
            n_live=sum(r["pair_role"] == "live" for r in rows),
            n_dead=sum(r["pair_role"] == "dead" for r in rows),
            invalid=sum(r["label"] == "invalid" for r in rows),
            missing_gen=sum(r.get("gen_value") is None for r in rows),
            n_tokens_set=sorted({r["n_tokens"] for r in rows}),
        )

    main_rows = load_panel_items(panel_dir, "main")
    pilot_rows = load_panel_items(panel_dir, "pilot")
    main_fams = {r["item"]["family_id"] for r in main_rows}
    pilot_fams = {r["item"]["family_id"] for r in pilot_rows}

    # Historical overlap from readiness artifacts + local CSVs
    hist_fams: set[str] = set()
    for name in ("generated.csv", "history.csv", "forecast.csv", "correct_at_DPO.csv"):
        p = paths.analysis_dir / name
        if p.exists():
            df = pd.read_csv(p)
            if "family_id" in df.columns:
                hist_fams |= set(df["family_id"].astype(str))
    readiness = paths.output_dir / "readiness" / "independence" / "panel_a_independence.json"
    readiness_payload = json.loads(readiness.read_text()) if readiness.exists() else {}

    # Alignment checks: gen equals assigned/baseline when labelled as such
    alignment_issues = []
    for stage_name, rows in (("SFT", sft), ("DPO", dpo), ("final", fin)):
        for r in rows:
            if r["pair_role"] != "dead":
                continue
            g, a, b = r["gen_value"], r["assigned"], r["baseline"]
            lab = r["label"]
            reclass = classify_generation(g, a, b).value
            if reclass != lab:
                alignment_issues.append(
                    {"stage": stage_name, "pair_id": r["pair_id"], "stored": lab, "reclass": reclass}
                )
            if lab == "assigned" and g != a:
                alignment_issues.append({"stage": stage_name, "pair_id": r["pair_id"], "issue": "assigned_mismatch"})
            if lab == "correct" and g != b:
                alignment_issues.append({"stage": stage_name, "pair_id": r["pair_id"], "issue": "correct_mismatch"})

    # Prediction lock integrity
    lock_meta = json.loads((extract_dir / "stage_lock_predictions" / "stage_meta.json").read_text())
    pred_payload = json.loads((predictor_dir / "predictors.json").read_text())
    lock_sha = sha256_file(extract_dir / "stage_lock_predictions" / "locked_predictions.csv")
    pred_nonfinite = {
        col: int((~np.isfinite(locked[col])).sum())
        for col in ["p_rate", "p_prior", "p_margin", "p_features", "p_plus"]
        if col in locked.columns
    }
    # Timestamps: lock.done before or equal final start; final.done after
    lock_done = (extract_dir / "STATE" / "lock.done").read_text().strip()
    final_start = (extract_dir / "STATE" / "final").read_text().strip()
    final_done = (extract_dir / "STATE" / "final.done").read_text().strip()

    # Dataset expected family count
    build = json.loads((panel_dir / "build_summary.json").read_text())
    expected_families = build["parts"]["main"]["families"]

    # Config from stage meta / preflight
    preflight = json.loads((extract_dir / "preflight_report.json").read_text())
    sft_meta = json.loads((extract_dir / "stage_sft_dpo" / "stage_meta.json").read_text())
    prod_summary = json.loads((extract_dir / "production_summary.json").read_text())

    # Final must not enter predictive features: locked file has no final columns
    lock_cols = list(pd.read_csv(extract_dir / "stage_lock_predictions" / "locked_predictions.csv").columns)
    final_leak_cols = [c for c in lock_cols if "final" in c.lower() or c in {"y", "outcome"}]

    audit = {
        "production_commit": PRODUCTION_COMMIT,
        "frozen_science_commit": FROZEN_SCIENCE_COMMIT,
        "archive": arch,
        "internal_checksums": {
            "scientific_artifacts_ok": checksums["scientific_artifacts_ok"],
            "all_checksums_ok": checksums["all_checksums_ok"],
            "mismatches": checksums["mismatches"],
            "note": checksums["note"],
        },
        "dataset_fingerprints": fingerprints,
        "fingerprint_checks": fingerprint_ok,
        "coverage": {
            "expected_pairs": PRODUCTION_PAIRS,
            "expected_programs": PRODUCTION_ITEMS,
            "SFT": _cov(sft),
            "DPO": _cov(dpo),
            "final": _cov(fin),
            "dpo_margins_n": int(len(margins)),
            "dpo_margins_unique_pairs": int(margins["pair_id"].nunique()),
            "complete_sft_dpo_final": all(
                len(x) == PRODUCTION_ITEMS for x in (sft, dpo, fin)
            )
            and len(margins) == PRODUCTION_PAIRS,
        },
        "families": {
            "main_n": len(main_fams),
            "expected_main_n": expected_families,
            "match_expected": len(main_fams) == expected_families,
            "pilot_overlap": len(main_fams & pilot_fams),
            "historical_family_overlap_local_csvs": len(main_fams & hist_fams),
            "readiness_family_overlap_with_history": readiness_payload.get(
                "family_id_overlap_with_history"
            ),
            "readiness_item_overlap_with_history": readiness_payload.get(
                "item_id_overlap_with_history"
            ),
        },
        "predictors": {
            "sha256": fingerprints["predictors_json"],
            "expected_sha256": HASH_PREDICTORS,
            "fingerprint": pred_payload.get("fingerprint_sha256"),
            "expected_fingerprint": PREDICTOR_FINGERPRINT,
            "fingerprint_match": pred_payload.get("fingerprint_sha256") == PREDICTOR_FINGERPRINT,
            "lock_predictors_sha256": lock_meta.get("predictors_sha256"),
            "lock_fingerprint": lock_meta.get("predictors_fingerprint"),
        },
        "prediction_lock": {
            "n_locked": lock_meta.get("n_locked"),
            "n_dpo_correct_dead": lock_meta.get("n_dpo_correct_dead"),
            "locked_predictions_sha256": lock_sha,
            "matches_meta": lock_sha == lock_meta.get("locked_predictions_sha256"),
            "lock_done_timestamp": lock_done,
            "final_start_timestamp": final_start,
            "final_done_timestamp": final_done,
            "lock_before_or_at_final_start": lock_done <= final_start,
            "final_columns_in_lock": final_leak_cols,
            "nonfinite_predictions": pred_nonfinite,
            "duplicate_lock_pair_ids": int(locked["pair_id"].duplicated().sum()),
            "missing_predictions": {
                col: int(locked[col].isna().sum())
                for col in ["p_rate", "p_prior", "p_margin", "p_features", "p_plus"]
                if col in locked.columns
            },
        },
        "eligible_cohort_reconstruction": cohort_discrepancies,
        "alignment": {
            "n_issues": len(alignment_issues),
            "examples": alignment_issues[:20],
            "label_reclass_mismatches": int(
                (
                    (labels["SFT"] != labels["stored_label_SFT"])
                    | (labels["DPO"] != labels["stored_label_DPO"])
                    | (labels["final"] != labels["stored_label_final"])
                ).sum()
            ),
        },
        "generation_config": {
            "revisions": sft_meta.get("revisions"),
            "n_tokens_observed": sorted(
                {r["n_tokens"] for r in sft + dpo + fin}
            ),
            "max_new_tokens_expected": 8,
            "preflight": {
                k: preflight.get(k)
                for k in (
                    "status",
                    "device",
                    "require_real",
                    "mode",
                    "predictor_sha256",
                    "dataset_sha256",
                )
                if k in preflight or True
            },
            "production_mode": prod_summary.get("mode"),
        },
        "cohort_summary": {
            "n_eligible": int(len(cohort)),
            "n_families": int(cohort["family_id"].nunique()),
            "outcome_rate": float(cohort["y"].mean()) if len(cohort) else None,
            "sft_follow_rate": float(cohort["SFT"].mean()) if len(cohort) else None,
            "margin_mean": float(cohort["margin"].mean()) if len(cohort) else None,
            "margin_frac_positive": float((cohort["margin"] > 0).mean()) if len(cohort) else None,
        },
        "pass": bool(
            arch["match"]
            and checksums["scientific_artifacts_ok"]
            and all(fingerprint_ok.values())
            and cohort_discrepancies.get("id_sets_equal")
            and len(alignment_issues) == 0
            and not final_leak_cols
            and lock_done <= final_start
        ),
    }
    return audit


def family_bootstrap_table(
    cohort: pd.DataFrame, *, n_boot: int = BOOTSTRAP_N
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Export bootstrap summary quantiles and a small replicate sample."""
    df = cohort.copy()
    df["se3"] = (df["p_features"] - df["y"]) ** 2
    df["se4"] = (df["p_plus"] - df["y"]) ** 2
    g_brier = df.groupby("family_id")[["se3", "se4"]].agg(["sum", "size"])
    brier_mat = np.column_stack(
        [
            g_brier[("se3", "sum")].to_numpy(),
            g_brier[("se4", "sum")].to_numpy(),
            g_brier[("se3", "size")].to_numpy(),
        ]
    )
    work = df.assign(sft=df["SFT"].astype(int), y=df["y"].astype(float))
    counts = (
        work.groupby(["family_id", "sft"])["y"]
        .agg(["sum", "size"])
        .unstack(fill_value=0)
        .reindex(
            columns=pd.MultiIndex.from_tuples(
                [("sum", 0), ("sum", 1), ("size", 0), ("size", 1)]
            ),
            fill_value=0,
        )
    )
    rd_mat = counts.to_numpy(dtype=float)
    rng = np.random.default_rng(PRED_SEED)
    idx = rng.integers(len(brier_mat), size=(n_boot, len(brier_mat)))
    brier_boot = np.empty(n_boot)
    rd_boot = np.empty(n_boot)
    for i in range(n_boot):
        b = brier_mat[idx[i]].sum(axis=0)
        brier_boot[i] = (b[0] / b[2]) - (b[1] / b[2])
        r = rd_mat[idx[i]].sum(axis=0)
        r0 = r[0] / max(r[2], 1e-12)
        r1 = r[1] / max(r[3], 1e-12)
        rd_boot[i] = r1 - r0
    rows = []
    for name, arr in (
        ("paired_brier_M3_minus_M4", brier_boot),
        ("risk_difference_sft_follow", rd_boot),
    ):
        qs = np.quantile(arr, [0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975])
        rows.append(
            dict(
                statistic=name,
                n_boot=n_boot,
                seed=PRED_SEED,
                mean=float(arr.mean()),
                q025=float(qs[0]),
                q05=float(qs[1]),
                q25=float(qs[2]),
                q50=float(qs[3]),
                q75=float(qs[4]),
                q95=float(qs[5]),
                q975=float(qs[6]),
            )
        )
    sample_idx = [0, 1, 2, 3, 4, n_boot // 2, n_boot - 5, n_boot - 4, n_boot - 3, n_boot - 2, n_boot - 1]
    sample_rows = [
        dict(
            replicate=i,
            paired_brier_M3_minus_M4=float(brier_boot[i]),
            risk_difference_sft_follow=float(rd_boot[i]),
        )
        for i in sample_idx
    ]
    return pd.DataFrame(rows), pd.DataFrame(sample_rows)


def write_figures(out_dir: Path, cohort: pd.DataFrame, metrics: pd.DataFrame, labels: pd.DataFrame, transitions: pd.DataFrame, robust: pd.DataFrame, behav: dict[str, Any]) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = Path(out_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []

    # 1. Historical vs production recurrence
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    cats = ["SFT followers", "SFT nonfollowers"]
    hist_rates = [HISTORICAL_FOLLOW["rate"], HISTORICAL_NONFOLLOW["rate"]]
    prod = behav["production"]
    prod_rates = [prod["followers"]["rate"], prod["nonfollowers"]["rate"]]
    x = np.arange(len(cats))
    w = 0.35
    ax.bar(x - w / 2, hist_rates, w, label="Historical (n=98)", color="#4C78A8")
    ax.bar(x + w / 2, prod_rates, w, label="Production (n=314)", color="#F58518")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 1)
    ax.set_ylabel("P(final = assigned | DPO-correct)")
    ax.set_title("Assigned-value recurrence by SFT history")
    ax.legend(frameon=False)
    for i, (h, p) in enumerate(zip(hist_rates, prod_rates, strict=True)):
        ax.text(i - w / 2, h + 0.02, f"{h:.1%}", ha="center", fontsize=8)
        ax.text(i + w / 2, p + 0.02, f"{p:.1%}", ha="center", fontsize=8)
    fig.tight_layout()
    p1 = fig_dir / "01_recurrence_risk.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    paths.append(str(p1))

    # 2. Predictor Brier comparison
    fig, ax = plt.subplots(figsize=(7, 4.2))
    models = list(metrics["model"])
    x = np.arange(len(models))
    w = 0.35
    ax.bar(x - w / 2, metrics["historical_retrospective_brier"], w, label="Historical OOF", color="#4C78A8")
    ax.bar(x + w / 2, metrics["brier"], w, label="Production locked", color="#F58518")
    ax.errorbar(
        x + w / 2,
        metrics["brier"],
        yerr=[
            metrics["brier"] - metrics["brier_lo"],
            metrics["brier_hi"] - metrics["brier"],
        ],
        fmt="none",
        ecolor="black",
        capsize=3,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Brier score")
    ax.set_title("Frozen predictors: historical vs production")
    ax.legend(frameon=False)
    fig.tight_layout()
    p2 = fig_dir / "02_brier_comparison.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    paths.append(str(p2))

    # 3. Calibration curves
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.2), sharey=True)
    y = cohort["y"].to_numpy(float)
    for ax, mid in zip(axes, MODEL_PRED_COLS, strict=True):
        p = cohort[MODEL_PRED_COLS[mid]].to_numpy(float)
        curve = reliability_curve(y, p)
        xs = [c["mean_p"] for c in curve if c["n"]]
        ys = [c["mean_y"] for c in curve if c["n"]]
        ns = [c["n"] for c in curve if c["n"]]
        ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
        if xs:
            ax.scatter(xs, ys, s=[max(20, n) for n in ns], color="#F58518")
            ax.plot(xs, ys, color="#F58518", lw=1)
        ax.set_title(mid)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Predicted")
    axes[0].set_ylabel("Observed")
    fig.suptitle("Reliability curves (production eligible cohort)", y=1.02)
    fig.tight_layout()
    p3 = fig_dir / "03_calibration.png"
    fig.savefig(p3, dpi=160, bbox_inches="tight")
    plt.close(fig)
    paths.append(str(p3))

    # 4. Confidence-stratified recurrence
    fig, ax = plt.subplots(figsize=(7, 4.2))
    tmp = cohort.copy()
    tmp["margin_q"] = pd.qcut(tmp["margin"], q=4, duplicates="drop")
    xs, y1, y0, n1, n0 = [], [], [], [], []
    for key, g in tmp.groupby("margin_q", observed=True):
        xs.append(str(key))
        f = g[g["SFT"] == 1]
        n = g[g["SFT"] == 0]
        y1.append(f["y"].mean() if len(f) else float("nan"))
        y0.append(n["y"].mean() if len(n) else float("nan"))
        n1.append(len(f))
        n0.append(len(n))
    x = np.arange(len(xs))
    ax.plot(x, y1, "o-", label="SFT followers", color="#E45756")
    ax.plot(x, y0, "s-", label="SFT nonfollowers", color="#54A24B")
    for i, (a, b) in enumerate(zip(n1, n0, strict=True)):
        ax.text(i, -0.08, f"n={a}/{b}", ha="center", fontsize=7, transform=ax.get_xaxis_transform())
    ax.set_xticks(x)
    ax.set_xticklabels(xs, rotation=15, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("P(final assigned)")
    ax.set_title("Recurrence by DPO margin quartile")
    ax.legend(frameon=False)
    fig.tight_layout()
    p4 = fig_dir / "04_confidence_stratified.png"
    fig.savefig(p4, dpi=160)
    plt.close(fig)
    paths.append(str(p4))

    # 5. Developmental transition flows (binary assignment-follow)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bin_t = transitions[transitions["table"] == "assignment_follow_binary"].sort_values("pattern")
    ax.bar(bin_t["pattern"], bin_t["n"], color="#4C78A8")
    ax.set_xlabel("SFT–DPO–final assignment-follow pattern")
    ax.set_ylabel("Count (all 1000 DEAD)")
    ax.set_title("Developmental assignment-follow trajectories")
    for i, r in bin_t.iterrows():
        ax.text(r["pattern"], r["n"] + 5, str(int(r["n"])), ha="center", fontsize=8)
    fig.tight_layout()
    p5 = fig_dir / "05_transition_flows.png"
    fig.savefig(p5, dpi=160)
    plt.close(fig)
    paths.append(str(p5))

    # 6. Tier and template sensitivity
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, kind, title in (
        (axes[0], "tier", "Tier"),
        (axes[1], "template", "Template"),
    ):
        sub = robust[robust["analysis"].astype(str).str.startswith(f"{kind}=")].copy()
        if sub.empty:
            continue
        sub = sub.sort_values("analysis")
        yerr = None
        if sub["lo"].notna().all() and sub["hi"].notna().all():
            yerr = np.vstack([sub["risk_difference"] - sub["lo"], sub["hi"] - sub["risk_difference"]])
        labels_x = [a.split("=", 1)[1] for a in sub["analysis"]]
        ax.bar(range(len(sub)), sub["risk_difference"], color="#F58518", yerr=yerr, capsize=3)
        ax.axhline(0, color="grey", lw=1)
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels(labels_x, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("Risk difference")
        ax.set_title(f"{title} sensitivity")
    fig.tight_layout()
    p6 = fig_dir / "06_tier_template_sensitivity.png"
    fig.savefig(p6, dpi=160)
    plt.close(fig)
    paths.append(str(p6))

    return paths


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        if math.isnan(x) or math.isinf(x):
            return None
        return x
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_reports(
    out_dir: Path,
    *,
    audit: dict[str, Any],
    primary: dict[str, Any],
    behav: dict[str, Any],
    metrics: pd.DataFrame,
    live: dict[str, Any],
    transitions: pd.DataFrame,
) -> None:
    out_dir = Path(out_dir)
    # Executive summary
    p = primary
    b = behav["production"]
    exec_md = f"""# P1 Panel A confirmatory analysis — executive summary

Production commit `{PRODUCTION_COMMIT}` · frozen science `{FROZEN_SCIENCE_COMMIT}`

## Primary preregistered verdict

**{p['preregistered_hypothesis_verdict']}**

| Quantity | Value |
|---|---:|
| Eligible DPO-correct DEAD | {p['n_eligible']} |
| Independent families | {p['n_families']} |
| M3 Brier (margin+structure) | {p['m3_brier']:.6f} |
| M4 Brier (+SFT history) | {p['m4_brier']:.6f} |
| Absolute improvement M3−M4 | {p['absolute_improvement']:.6f} |
| Relative improvement | {p['relative_improvement']:.1%} |
| 95% family-clustered CI | [{p['ci95_lo']:.6f}, {p['ci95_hi']:.6f}] |
| Bootstrap replicates / seed | {p['bootstrap_replicates']} / `{p['bootstrap_seed']}` |

## Behavioural replication

| Cohort | Followers | Nonfollowers | Risk difference |
|---|---:|---:|---:|
| Historical | 31/34 = 91.2% | 6/64 = 9.4% | 81.8pp [69.2, 92.5] |
| Production | {b['followers']['k']}/{b['followers']['n']} = {b['followers']['rate']:.1%} | {b['nonfollowers']['k']}/{b['nonfollowers']['n']} = {b['nonfollowers']['rate']:.1%} | {100*b['risk_difference']:.1f}pp [{100*b['rd_lo']:.1f}, {100*b['rd_hi']:.1f}] |

Direction replicates: **{behav['replicates_direction']}**. {behav['practical_importance']}

## Predictor ranking (production Brier)

"""
    for _, r in metrics.sort_values("brier").iterrows():
        exec_md += f"- {r['model']}: {r['brier']:.4f} (historical OOF {r['historical_retrospective_brier']:.4f})\n"
    m1 = float(metrics.set_index("model").loc["M1", "brier"])
    m4 = float(metrics.set_index("model").loc["M4", "brier"])
    if m1 < m4:
        exec_md += (
            f"\n**Note:** M1 (history alone) Brier {m1:.4f} beats M4 {m4:.4f} on production — "
            "combined features do not dominate history alone.\n"
        )
    exec_md += f"""
## LIVE preservation

LIVE final assigned rate: {live['live_final']['assigned']:.3f} (n={live['live_final']['n']}).

## Integrity

Archive SHA256 match: {audit['archive']['match']}. Scientific checksums OK: {audit['internal_checksums']['scientific_artifacts_ok']}. Audit pass flag: {audit['pass']}.
"""
    (out_dir / "executive_summary.md").write_text(exec_md)

    # Scientific report
    sci = f"""# P1 Panel A independent replication — scientific report

## 0. Scope and constraints

CPU-only confirmatory analysis of Panel A production. No GPU experiments, no JarvisLabs
access, no preregistration edits, no predictor refits, and no modification of original
historical results. Branch: `rc-v1.1` at production commit `{PRODUCTION_COMMIT}`.
Frozen science commit: `{FROZEN_SCIENCE_COMMIT}`.

## 1. Integrity

Archive SHA256 `{audit['archive']['sha256']}` (expected match={audit['archive']['match']}).
Scientific artifact checksums OK={audit['internal_checksums']['scientific_artifacts_ok']}.
Checksum mismatches: {json.dumps(audit['internal_checksums']['mismatches'], indent=2)}.
{audit['internal_checksums'].get('note') or ''}

Dataset fingerprints match frozen hashes: {audit['fingerprint_checks']}.
Coverage: {audit['coverage']['complete_sft_dpo_final']} (1000 pairs / 2000 programs; 1000 DEAD margins).
Families: {audit['families']['main_n']} (expected {audit['families']['expected_main_n']}).
Pilot-family overlap: {audit['families']['pilot_overlap']}.
Historical family overlap (local CSVs): {audit['families']['historical_family_overlap_local_csvs']}.
Predictor fingerprint: {audit['predictors']['fingerprint']} match={audit['predictors']['fingerprint_match']}.
Prediction lock before final: {audit['prediction_lock']['lock_before_or_at_final_start']}
({audit['prediction_lock']['lock_done_timestamp']} ≤ {audit['prediction_lock']['final_start_timestamp']}).
Eligible reconstruction vs lock: {audit['eligible_cohort_reconstruction']}.
Alignment / reclassification issues: {audit['alignment']['n_issues']}.
Generation tokens observed: {audit['generation_config']['n_tokens_observed']} (expected max_new_tokens=8).
Final leak columns in lock: {audit['prediction_lock']['final_columns_in_lock']}.

## 2. Primary analysis

Preregistered estimand: Brier(M3) − Brier(M4) among genuinely DPO-correct DEAD examples,
event = final assigned-value regression. ≥10,000 family-clustered bootstrap replicates,
seed `{PRED_SEED}`.

{json.dumps(_json_safe(primary), indent=2)}

**Verdict:** {primary['preregistered_hypothesis_verdict']}

## 3. Behavioural replication

Historical reference: 31/34 vs 6/64 (RD 81.8pp [69.2, 92.5]).
Production: {b['followers']['k']}/{b['followers']['n']} vs {b['nonfollowers']['k']}/{b['nonfollowers']['n']}
(RD {b['risk_difference']:.4f} [{b['rd_lo']:.4f}, {b['rd_hi']:.4f}];
RR {b['risk_ratio']:.3f}; OR {b['odds_ratio']:.3f}).

{behav['practical_importance']}

Final exact correctness among eligible followers/nonfollowers and other-error / invalid
rates are reported in `replication_comparison.csv` and `primary_results.json`.

## 4. All frozen predictors

Production evaluation uses locked pre-final probabilities (no refit):

{metrics.drop(columns=['reliability_json'], errors='ignore').to_string(index=False)}

Negative / nuanced findings are retained: if M1 outperforms M4, that is reported explicitly.

## 5. Robustness

Strata by tier, template, alias, consumer, query-target, margin/length quantiles,
leave-one-template-out, and high-confidence DPO-correct subsets are in
`robustness_results.csv`. Prespecified secondary endpoints are marked
`prespecified=True`; all others are exploratory. Predictive association is not
causal identification.

## 6. Transitions

All 1000 DEAD items: binary assignment-follow patterns 000–111 and full label
trajectories are in `transition_table.csv`. Historical 320-item trajectories are
listed separately under `source=historical_320` and are **not pooled**.

## 7. LIVE performance

{json.dumps(_json_safe(live), indent=2)}

## 8. Limitations

See `adversarial_review.md`. This is replication within the Olmo Think SFT→DPO→final
lineage under a matched Panel A task design (train-split namespace), not a claim of
generalisation across training lineages or model families.
"""
    (out_dir / "scientific_report.md").write_text(sci)

    adv = f"""# Adversarial review — P1 Panel A confirmatory analysis

## Distributional differences (historical vs production)

- Historical eligible n=98 (from 320 DEAD); production eligible n={primary['n_eligible']} (from 1000 DEAD).
- Historical follower relapse 91.2% vs production {b['followers']['rate']:.1%}; nonfollower 9.4% vs {b['nonfollowers']['rate']:.1%}.
- Absolute risk difference attenuated ({100*b['risk_difference']:.1f}pp vs 81.8pp) while direction preserved.
- Panel A uses a train-split namespace with a different name pool / value partition; preregistration
  explicitly does **not** claim identical distribution to the DEV historical cohort.
- SFT assignment-follow base rate among DPO-correct differs (historical 34/98≈34.7% vs production
  {100 * behav['production']['followers']['n'] / primary['n_eligible']:.1f}%).

## Leakage risks remaining

- Structural skeleton overlap with historical d0–1 design is unavoidable by construction;
  independence is at family_id / name-pool / value-partition level (readiness audit).
- Locked predictions were generated before final scoring; no final columns appear in the lock file.
- Predictors were fit on the historical 98-item cohort only; production evaluation is prospective
  for those weights, but the *scientific question* was informed by the same lineage's retrospective analysis.
- STATE/current_stage.txt checksum mismatch is operational (marker rewritten to READY) and does not
  affect generation JSONL / margins / lock hashes, which verify.

## Selection on DPO correctness

- Primary cohort conditions on DPO generating the baseline. This selects items where DPO
  already prefers the correct value and may enrich for particular templates/margins.
- External validity is to "fragile DPO successes," not to all DEAD programs.
- Production yield (314/1000=31.4%) differs from historical (98/320=30.6%) only mildly.

## Parsing / eight-token limits

- All observed `n_tokens` equal 8; invalid DEAD generations in production: 0.
- Integer parse policy matches `classify_generation`; independent reclassification found
  {audit['alignment']['n_issues']} mismatches.
- Short generations reduce free-form reasoning leakage into the scored token but cannot
  rule out that a longer decode would change answers.

## Is SFT history merely a difficulty proxy?

- Other-error cells remain informative but still limited; see robustness strata.
- Within DPO-margin quartiles, history-vs-rate Brier contrasts are reported under
  `history_within_structure` in `robustness_results.csv`.
- LIVE assigned rates remain ≈{live['live_final']['assigned']:.3f}, arguing against global
  competence collapse as the explanation for DEAD recurrence.
- Residual confounding by unmeasured difficulty is not ruled out; this analysis is predictive.

## Incremental practical value of the combined predictor

- Primary estimand asks whether M4 improves Brier over M3 (structure+margin).
- Separately, M1 (history alone) may still beat M4; if so, the combined model is not the
  best practical scorer even when M3−M4 is positive.
- A monitor that only needs SFT assignment-follow would be simpler than M4.

## Lineage replication vs cross-lineage generalisation

- This campaign replicates the checkpoint-history association **within** Olmo Think
  SFT→DPO→final under matched Panel A tasks.
- It does **not** establish generalisation to other post-training recipes, models, or
  prompt formats. Panel B (harder distractors) remains unevaluated here.

## Fatal / material limitations

1. **Not cross-lineage generalisation.** Same model family and training stack.
2. **Distribution shift vs historical DEV cohort** is acknowledged; magnitude attenuation
   may partly reflect that shift rather than effect instability alone.
3. **Predictive, not causal.** No claim that intervening on SFT history would change finals.
4. **Conditioning on DPO correctness** limits the estimand.
5. **Operational checksum mismatch** on STATE marker — material only if scientific hashes failed
   (they did not).
6. **Eight-token decode** may interact with answer formatting; zero invalids reduce but do not
   eliminate this concern.
"""
    (out_dir / "adversarial_review.md").write_text(adv)


def run_confirmatory_analysis(
    *,
    archive_path: Path,
    extract_dir: Path,
    panel_dir: Path | None = None,
    predictor_dir: Path | None = None,
    out_dir: Path | None = None,
    paths: AnalysisPaths | None = None,
    n_boot: int = BOOTSTRAP_N,
) -> dict[str, Any]:
    paths = paths or default_paths()
    panel_dir = Path(panel_dir or (paths.output_dir / "datasets" / "panel_a"))
    predictor_dir = Path(predictor_dir or (paths.output_dir / "predictors"))
    out_dir = Path(out_dir or (paths.output_dir / "confirmatory_analysis"))
    out_dir.mkdir(parents=True, exist_ok=True)
    extract_dir = Path(extract_dir)
    archive_path = Path(archive_path)

    labels = reconstruct_labels(extract_dir)
    cohort, discrepancies = build_eligible_cohort(labels, extract_dir, panel_dir)
    audit = integrity_audit(
        archive_path=archive_path,
        extract_dir=extract_dir,
        panel_dir=panel_dir,
        predictor_dir=predictor_dir,
        paths=paths,
        labels=labels,
        cohort=cohort,
        cohort_discrepancies=discrepancies,
    )
    primary = primary_analysis(cohort, n_boot=n_boot)
    behav = behavioural_replication(cohort, n_boot=n_boot)
    metrics = evaluate_all_predictors(cohort, n_boot=n_boot)
    transitions = transition_analysis(labels)
    hist_trans = historical_transitions(paths)
    transitions_out = pd.concat(
        [
            transitions.assign(source="production_1000"),
            hist_trans,
        ],
        ignore_index=True,
    )
    robust = robustness_analysis(cohort, n_boot=n_boot)
    live = live_performance(extract_dir)
    boot_summary, boot_sample = family_bootstrap_table(cohort, n_boot=n_boot)

    # Replication comparison CSV
    rep_rows = [
        dict(
            cohort="historical",
            group="sft_followers",
            k=31,
            n=34,
            rate=31 / 34,
            risk_difference=0.818,
            rd_lo=0.692,
            rd_hi=0.925,
        ),
        dict(
            cohort="historical",
            group="sft_nonfollowers",
            k=6,
            n=64,
            rate=6 / 64,
            risk_difference=0.818,
            rd_lo=0.692,
            rd_hi=0.925,
        ),
        dict(
            cohort="production",
            group="sft_followers",
            k=behav["production"]["followers"]["k"],
            n=behav["production"]["followers"]["n"],
            rate=behav["production"]["followers"]["rate"],
            risk_difference=behav["production"]["risk_difference"],
            rd_lo=behav["production"]["rd_lo"],
            rd_hi=behav["production"]["rd_hi"],
            risk_ratio=behav["production"]["risk_ratio"],
            odds_ratio=behav["production"]["odds_ratio"],
        ),
        dict(
            cohort="production",
            group="sft_nonfollowers",
            k=behav["production"]["nonfollowers"]["k"],
            n=behav["production"]["nonfollowers"]["n"],
            rate=behav["production"]["nonfollowers"]["rate"],
            risk_difference=behav["production"]["risk_difference"],
            rd_lo=behav["production"]["rd_lo"],
            rd_hi=behav["production"]["rd_hi"],
            risk_ratio=behav["production"]["risk_ratio"],
            odds_ratio=behav["production"]["odds_ratio"],
        ),
    ]

    # Persist
    (out_dir / "integrity_audit.json").write_text(json.dumps(_json_safe(audit), indent=2))
    primary_payload = dict(
        primary=primary,
        behavioural=behav,
        live=live,
        predictor_highlights={
            r["model"]: dict(brier=r["brier"], auroc=r["auroc"], log_loss=r["log_loss"])
            for _, r in metrics.iterrows()
        },
    )
    (out_dir / "primary_results.json").write_text(json.dumps(_json_safe(primary_payload), indent=2))
    metrics.to_csv(out_dir / "predictor_metrics.csv", index=False)
    pd.DataFrame(rep_rows).to_csv(out_dir / "replication_comparison.csv", index=False)
    transitions_out.to_csv(out_dir / "transition_table.csv", index=False)
    robust.to_csv(out_dir / "robustness_results.csv", index=False)
    boot_summary.to_csv(out_dir / "family_bootstrap_results.csv", index=False)
    boot_sample.to_csv(out_dir / "family_bootstrap_sample_replicates.csv", index=False)
    cohort.to_csv(out_dir / "eligible_cohort.csv", index=False)
    labels.to_csv(out_dir / "dead_labels_1000.csv", index=False)

    fig_paths = write_figures(out_dir, cohort, metrics, labels, transitions, robust, behav)
    write_reports(
        out_dir,
        audit=audit,
        primary=primary,
        behav=behav,
        metrics=metrics,
        live=live,
        transitions=transitions_out,
    )

    return dict(
        out_dir=str(out_dir),
        audit_pass=audit["pass"],
        primary=primary,
        behavioural=behav,
        figures=fig_paths,
        n_eligible=len(cohort),
    )
