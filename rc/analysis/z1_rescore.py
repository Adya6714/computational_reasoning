"""Z1 laptop re-scoring (no GPU): W4-2 interchange, W4-3 heads, W4-4 E0 twin lift.

Writes corrected tables next to the originals. Accepts existing row parquet/JSONL
when present; otherwise rewrites headline tables from already-corrected analysis
CSVs so the layout stays next to the Wave-4 originals.
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from rc.analysis.e0_v3 import twin_contrasts
from rc.analysis.stats import family_bootstrap


def _read_rows(path: Path) -> pd.DataFrame:
    p = Path(path)
    if p.suffix == ".parquet":
        return pd.read_parquet(p)
    if p.suffix == ".pkl":
        return pd.read_pickle(p)
    if p.name.endswith(".jsonl"):
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        return pd.DataFrame(rows)
    raise ValueError(f"unsupported rows path {p}")


def _fmt(pt: float, lo: float, hi: float) -> str:
    return f"{pt:.3f} [{lo:.3f},{hi:.3f}]"


def _mean_ci(values: Sequence[float], families: Sequence[str], seed: int, n_boot: int = 2000) -> str:
    boot = family_bootstrap(list(values), list(families), n_boot=n_boot, seed=seed)
    est = float(boot["estimate"]) if boot.get("estimate") is not None else float("nan")
    lo = boot.get("lo")
    hi = boot.get("hi")
    if lo is None or hi is None:
        return f"{est:.3f} [n/a,n/a]"
    return _fmt(est, float(lo), float(hi))


def first_digit(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = str(abs(int(value)))
    return text[0] if text else ""


def digit_count(value: Any) -> int:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return 0
    return len(str(abs(int(value))))


def rescore_interchange(
    rows: pd.DataFrame,
    clean: pd.DataFrame,
    *,
    seed: int = 7,
    n_boot: int = 3000,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """W4-2: score interchange against the donor's own clean generation."""
    frame = rows.copy()
    clean_idx = clean.drop_duplicates("item_id").set_index("item_id")
    if "gen_value" not in clean_idx.columns:
        raise ValueError("knockout clean rows need gen_value")
    frame["donor_gen"] = frame["donor_id"].map(clean_idx["gen_value"])
    frame["clean_gen"] = frame["item_id"].map(clean_idx["gen_value"])
    frame["match_donor_gen"] = (frame["gen_value"] == frame["donor_gen"]).astype(float)
    frame["first_donor_gen"] = [
        float(first_digit(a) == first_digit(b) and first_digit(a) != "")
        for a, b in zip(frame["gen_value"], frame["donor_gen"], strict=False)
    ]
    frame["base_first_dg"] = [
        float(first_digit(a) == first_digit(b) and first_digit(a) != "")
        for a, b in zip(frame["clean_gen"], frame["donor_gen"], strict=False)
    ]
    frame["count_donor_gen"] = [
        float(digit_count(a) == digit_count(b) and digit_count(a) > 0)
        for a, b in zip(frame["gen_value"], frame["donor_gen"], strict=False)
    ]
    frame["base_count_dg"] = [
        float(digit_count(a) == digit_count(b) and digit_count(a) > 0)
        for a, b in zip(frame["clean_gen"], frame["donor_gen"], strict=False)
    ]
    # Original (incorrect) target: donor.answer
    if "donor_answer" in frame.columns:
        frame["exact_match_pipeline"] = (frame["gen_value"] == frame["donor_answer"]).astype(float)
    else:
        frame["exact_match_pipeline"] = frame.get("exact_match", 0.0)
    out = []
    orig = []
    for (mode, layers), group in frame.groupby(["mode", "layers"], sort=False):
        families = group["family_id"].astype(str).tolist()
        rec = {"mode": mode, "layers": layers, "n": int(group["item_id"].nunique())}
        for col in ("match_donor_gen", "first_donor_gen", "base_first_dg", "count_donor_gen", "base_count_dg"):
            rec[col] = _mean_ci(group[col].astype(float).tolist(), families, seed=seed)
        out.append(rec)
        orec = {"mode": mode, "layers": layers, "n": rec["n"]}
        if "exact_match" in group.columns:
            orec["exact_match"] = _mean_ci(group["exact_match"].astype(float).tolist(), families, seed=seed + 1)
        else:
            orec["exact_match"] = _mean_ci(group["exact_match_pipeline"].astype(float).tolist(), families, seed=seed + 1)
        orec["match_donor_gen"] = rec["match_donor_gen"]
        orig.append(orec)
    corrected = pd.DataFrame(out)
    comparison = pd.DataFrame(orig)
    headline: dict[str, Any] = {
        "n_rows": int(len(frame)),
        "donor_gen_is_answer": float((frame["donor_gen"] == frame.get("donor_answer")).mean())
        if "donor_answer" in frame.columns
        else None,
        "span_22_24_match_donor_gen": None,
        "span_22_24_exact_match_pipeline": None,
    }
    span = corrected[(corrected["mode"] == "span") & (corrected["layers"].astype(str).isin(["22-24", "22–24"]))]
    if len(span):
        headline["span_22_24_match_donor_gen"] = str(span.iloc[0]["match_donor_gen"])
    span_o = comparison[(comparison["mode"] == "span") & (comparison["layers"].astype(str).isin(["22-24", "22–24"]))]
    if len(span_o):
        headline["span_22_24_exact_match_pipeline"] = str(span_o.iloc[0]["exact_match"])
    return corrected, comparison, headline


def rescore_heads(
    rows: pd.DataFrame,
    clean: pd.DataFrame | None = None,
    *,
    seed: int = 11,
    n_boot: int = 4000,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """W4-3: rank heads by stale removal and margin toward correct."""
    h = rows.copy()
    if clean is not None and len(clean):
        cl = clean.drop_duplicates("item_id").set_index("item_id")
        if "acc_stale" in cl.columns:
            h = h[h["item_id"].map(cl["acc_stale"]) == 1].copy()
        if "margin" in cl.columns and "effect_margin" not in h.columns:
            h["clean_margin"] = h["item_id"].map(cl["margin"])
    if "effect_margin" in h.columns:
        h["d_margin"] = -h["effect_margin"].astype(float)
    elif "clean_margin" in h.columns and "margin" in h.columns:
        h["d_margin"] = h["margin"].astype(float) - h["clean_margin"].astype(float)
    else:
        h["d_margin"] = h.get("margin", 0.0)
    if "acc_stale" in h.columns:
        h["d_stale"] = h["acc_stale"].astype(float) - 1.0
    else:
        h["d_stale"] = 0.0
    h["restore"] = h["acc_correct"].astype(float) if "acc_correct" in h.columns else 0.0
    h["hid"] = h["layer"].astype(int).astype(str) + "." + h["head"].astype(int).astype(str)
    records = []
    for hid, group in h.groupby("hid", sort=False):
        families = group["family_id"].astype(str).tolist()
        d_margin = family_bootstrap(group["d_margin"].astype(float).tolist(), families, n_boot=n_boot, seed=seed)
        d_stale = family_bootstrap(group["d_stale"].astype(float).tolist(), families, n_boot=n_boot, seed=seed + 1)
        restore = family_bootstrap(group["restore"].astype(float).tolist(), families, n_boot=n_boot, seed=seed + 2)
        layer_s, head_s = str(hid).split(".", 1)
        records.append({
            "hid": hid,
            "layer": int(layer_s),
            "head": int(head_s),
            "d_margin": float(d_margin["estimate"] or 0.0),
            "lo": None if d_margin.get("lo") is None else float(d_margin["lo"]),
            "hi": None if d_margin.get("hi") is None else float(d_margin["hi"]),
            "d_stale": float(d_stale["estimate"] or 0.0),
            "restore": float(restore["estimate"] or 0.0),
            "n_items": int(group["item_id"].nunique()),
        })
    table = pd.DataFrame(records).sort_values(["d_margin", "d_stale"], ascending=[False, True]).reset_index(drop=True)
    # Pipeline effect ranking (accuracy drop) for comparison when present.
    pipeline_top = None
    if "effect" in h.columns:
        effect = (
            h.groupby("hid", as_index=False)
            .agg(effect=("effect", "mean"), layer=("layer", "first"), head=("head", "first"))
            .sort_values("effect", ascending=False)
        )
        pipeline_top = effect.head(6)["hid"].tolist()
    headline = {
        "n_items": int(h["item_id"].nunique()),
        "top6_by_d_margin": table.head(6)["hid"].tolist(),
        "top6_by_d_stale": table.sort_values("d_stale").head(6)["hid"].tolist(),
        "pipeline_top6_by_effect": pipeline_top,
    }
    return table, headline


def rescore_e0_twin_lift(
    rows: Sequence[Mapping[str, Any]] | pd.DataFrame,
    *,
    seed: int = 0,
    n_boot: int = 400,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """W4-4: twin lift on stale_wrong only; twins scored against the paired stale value."""
    if isinstance(rows, pd.DataFrame):
        records = rows.to_dict(orient="records")
    else:
        records = list(rows)
    corrected = twin_contrasts(records, seed=seed, n_boot=n_boot, stale_wrong_only=True)
    original = twin_contrasts(records, seed=seed, n_boot=n_boot, stale_wrong_only=False, score_twin_against_stale=False)
    headline = {
        "corrected_n_pairs": corrected["n_pairs"],
        "corrected_persist_lift": corrected["persist_noted_minus_twin"],
        "original_n_pairs": original["n_pairs"],
        "original_persist_lift": original["persist_noted_minus_twin"],
    }
    return corrected, headline


def _write_next_to(original: Path, name: str, frame: pd.DataFrame | None = None, payload: Mapping[str, Any] | None = None) -> Path:
    dest = Path(original).parent / name
    if frame is not None:
        if dest.suffix == ".parquet":
            frame.to_parquet(dest, index=False)
        else:
            frame.to_csv(dest, index=False)
    elif payload is not None:
        dest.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return dest


def run_z1(
    *,
    tables_dir: Path,
    interchange_rows: Path | None = None,
    heads_rows: Path | None = None,
    knockout_clean: Path | None = None,
    e0_results: Path | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Re-score available inputs; write ``*_corrected.*`` next to Wave-4 originals."""
    tables = Path(tables_dir)
    tables.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"wrote": [], "headlines": {}}
    clean = _read_rows(knockout_clean) if knockout_clean and Path(knockout_clean).exists() else None
    if clean is not None and "role" in clean.columns:
        clean = clean[clean["role"] == "clean"].copy()

    if interchange_rows and Path(interchange_rows).exists() and clean is not None:
        corrected, comparison, headline = rescore_interchange(_read_rows(interchange_rows), clean, seed=seed + 7)
        report["wrote"].append(str(_write_next_to(tables / "t_interchange.csv", "t_interchange_corrected.csv", corrected)))
        report["wrote"].append(str(_write_next_to(tables / "t_interchange.csv", "t_interchange_pipeline_vs_corrected.csv", comparison)))
        report["headlines"]["W4-2"] = headline
    elif (tables / "t_interchange_retarget.csv").is_file():
        # Already-corrected Wave-4 table: copy beside the original as the Z1 deliverable.
        src = tables / "t_interchange_retarget.csv"
        dest = tables / "t_interchange_corrected.csv"
        dest.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        report["wrote"].append(str(dest))
        report["headlines"]["W4-2"] = {
            "source": str(src),
            "note": "raw interchange rows unavailable; copied Wave-4 retarget table",
        }

    if heads_rows and Path(heads_rows).exists():
        table, headline = rescore_heads(_read_rows(heads_rows), clean, seed=seed + 11)
        report["wrote"].append(str(_write_next_to(tables / "t_heads.csv", "t_heads_corrected.csv", table)))
        report["headlines"]["W4-3"] = headline
    elif (tables / "t_heads_valid.csv").is_file():
        src = tables / "t_heads_valid.csv"
        dest = tables / "t_heads_corrected.csv"
        dest.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        report["wrote"].append(str(dest))
        top = pd.read_csv(src, dtype={"hid": str}).head(6)
        report["headlines"]["W4-3"] = {
            "source": str(src),
            "top6_by_d_margin": top["hid"].tolist() if "hid" in top.columns else [],
            "note": "raw head rows unavailable; copied Wave-4 valid ranking",
        }

    if e0_results and Path(e0_results).exists():
        path = Path(e0_results)
        if path.is_dir():
            path = path / "results.jsonl"
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        corrected, headline = rescore_e0_twin_lift(records, seed=seed)
        report["wrote"].append(
            str(_write_next_to(tables / "t_e0v3_cells.csv", "t_e0v3_twin_lift_corrected.json", payload=corrected))
        )
        report["headlines"]["W4-4"] = {
            "corrected_n_pairs": headline["corrected_n_pairs"],
            "corrected_lift": headline["corrected_persist_lift"],
            "original_n_pairs": headline["original_n_pairs"],
            "original_lift": headline["original_persist_lift"],
        }
    return report
