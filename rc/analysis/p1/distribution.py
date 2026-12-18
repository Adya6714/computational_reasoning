"""Task B: distribution comparison across historical and fresh panels."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import zstandard

from rc.analysis.p1.dataset import enumerate_family_space, load_blocked_families
from rc.analysis.p1.paths import AnalysisPaths, default_paths
from rc.gen.splits import split_of_family

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _HAS_MPL = True
except ImportError:  # pragma: no cover
    _HAS_MPL = False


def _load_items(path: Path) -> list[dict[str, Any]]:
    raw = zstandard.ZstdDecompressor().decompress(path.read_bytes())
    return [json.loads(line) for line in raw.decode().splitlines() if line]


def _panel_frame(panel_dir: Path, part: str, label: str) -> pd.DataFrame:
    rows = []
    items = _load_items(panel_dir / part / "items.jsonl.zst")
    for live, dead in zip(items[::2], items[1::2], strict=True):
        cell = live["item"]["cell"]
        v3 = live["v3"]
        prog = live["item"]["program"]
        lines = prog["text"].splitlines()
        read_line = int(prog["lines"].get("read", 0))
        assign_line = int(prog["lines"].get("assign", 0))
        rows.append(
            {
                "cohort": label,
                "part": part,
                "pair_id": live["pair_id"],
                "family_id": live["item"]["family_id"],
                "tier": v3["tier"],
                "template": cell["template_id"],
                "alias": cell["alias"],
                "consumer": cell["consumer"],
                "distractors": int(cell["distractors"]),
                "alias_hops": int(cell["alias_hops"]),
                "via_call": bool(cell["via_call"]),
                "hq": 1 if ("[" not in str(v3.get("query_expr", "")) and "." in str(v3.get("query_expr", ""))) else 0,
                "query_expr": v3.get("query_expr"),
                "n_lines": len(lines),
                "read_line": read_line,
                "assign_line": assign_line,
                "dist_read_minus_assign": read_line - assign_line if read_line and assign_line else None,
                "start": int(cell["start"]),
                "inc": int(cell["inc"]),
                "v": int(v3["v"]),
                "baseline": int(v3["baseline"]),
                "split": split_of_family(live["item"]["family_id"]),
                "token_live": v3.get("n_tokens_live") or v3.get("live_tokens"),
                "token_dead": v3.get("n_tokens_dead") or v3.get("dead_tokens"),
            }
        )
    return pd.DataFrame(rows)


def _history_frame(paths: AnalysisPaths) -> pd.DataFrame:
    hist = pd.read_csv(paths.history_csv)
    out = hist.copy()
    out["cohort"] = "historical_320"
    out["part"] = "hist"
    out["distractors"] = np.nan  # not in history table; expected 0–1 by design
    out["alias_hops"] = np.nan
    out["via_call"] = np.nan
    out["start"] = np.nan
    out["inc"] = np.nan
    out["v"] = np.nan
    out["baseline"] = np.nan
    out["split"] = out["family_id"].map(split_of_family)
    out["assign_line"] = np.nan
    out["read_line"] = np.nan
    out["dist_read_minus_assign"] = out.get("dist_lastwrite")
    if "n_lines" not in out.columns:
        out["n_lines"] = np.nan
    return out


def _prop(series: pd.Series) -> dict[str, float]:
    vc = series.value_counts(normalize=True, dropna=False)
    return {str(k): float(v) for k, v in vc.items()}


def standardised_diff(p: dict[str, float], q: dict[str, float]) -> float:
    """Total variation distance between discrete distributions."""
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)


def summarise_cohort(df: pd.DataFrame) -> dict[str, Any]:
    fam_mult = df.groupby("family_id").size()
    out: dict[str, Any] = {
        "n_pairs": len(df),
        "n_families": int(df["family_id"].nunique()),
        "mean_pairs_per_family": float(fam_mult.mean()),
        "max_pairs_per_family": int(fam_mult.max()),
        "effective_n_families": int(df["family_id"].nunique()),
        "split_counts": df["split"].value_counts().to_dict() if "split" in df.columns else {},
        "tier": _prop(df["tier"]),
        "template": _prop(df["template"]),
        "alias": _prop(df["alias"]) if "alias" in df.columns else {},
        "consumer": _prop(df["consumer"]) if "consumer" in df.columns else {},
    }
    for col in ("distractors", "alias_hops", "via_call"):
        if col in df.columns and df[col].notna().any():
            out[col] = _prop(df[col])
    for col in ("n_lines", "dist_read_minus_assign", "start", "inc", "v", "baseline"):
        if col in df.columns and df[col].notna().any():
            s = df[col].astype(float)
            out[f"{col}_mean"] = float(s.mean())
            out[f"{col}_std"] = float(s.std(ddof=0))
            out[f"{col}_q"] = [float(x) for x in np.quantile(s.dropna(), [0.1, 0.5, 0.9])]
    for col in ("token_live", "token_dead"):
        if col in df.columns and df[col].notna().any():
            s = pd.to_numeric(df[col], errors="coerce")
            out[f"{col}_mean"] = float(s.mean())
    return out


def compare_to_hist(hist_sum: dict[str, Any], other: dict[str, Any]) -> dict[str, float]:
    diffs = {}
    for key in ("tier", "template", "alias", "consumer", "distractors"):
        if key in hist_sum and key in other and hist_sum[key] and other[key]:
            diffs[f"tv_{key}"] = standardised_diff(hist_sum[key], other[key])
    return diffs


def plot_distributions(frames: dict[str, pd.DataFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Always write long CSV for plotting offline
    long_rows = []
    for name, df in frames.items():
        for col in ("tier", "template", "distractors", "alias", "consumer"):
            if col not in df.columns:
                continue
            vc = df[col].value_counts(normalize=True)
            for k, v in vc.items():
                long_rows.append(dict(cohort=name, feature=col, level=str(k), share=float(v)))
    pd.DataFrame(long_rows).to_csv(out_dir / "distribution_shares.csv", index=False)
    if not _HAS_MPL:
        return
    for feature in ("tier", "template", "distractors"):
        fig, ax = plt.subplots(figsize=(8, 4))
        # grouped bar from long table
        sub = [r for r in long_rows if r["feature"] == feature]
        if not sub:
            plt.close(fig)
            continue
        levels = sorted({r["level"] for r in sub})
        cohorts = list(frames)
        x = np.arange(len(levels))
        width = 0.8 / max(len(cohorts), 1)
        for i, cohort in enumerate(cohorts):
            heights = []
            lookup = {(r["level"]): r["share"] for r in sub if r["cohort"] == cohort}
            for lev in levels:
                heights.append(lookup.get(lev, 0.0))
            ax.bar(x + i * width, heights, width, label=cohort)
        ax.set_xticks(x + width * (len(cohorts) - 1) / 2)
        ax.set_xticklabels(levels, rotation=45, ha="right")
        ax.set_ylabel("share")
        ax.set_title(feature)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out_dir / f"dist_{feature}.png", dpi=140)
        plt.close(fig)


def run_distribution_audit(paths: AnalysisPaths | None = None) -> dict[str, Any]:
    paths = paths or default_paths()
    out_dir = paths.output_dir / "readiness" / "distribution"
    out_dir.mkdir(parents=True, exist_ok=True)

    hist = _history_frame(paths)
    # Restrict hist columns used
    hist_use = hist[
        [
            c
            for c in [
                "cohort",
                "part",
                "pair_id",
                "family_id",
                "tier",
                "template",
                "alias",
                "consumer",
                "n_lines",
                "dist_lastwrite",
                "hq",
                "split",
            ]
            if c in hist.columns
        ]
    ].copy()
    if "dist_lastwrite" in hist_use.columns:
        hist_use["dist_read_minus_assign"] = hist_use["dist_lastwrite"]

    panel_a = paths.output_dir / "datasets" / "panel_a"
    panel_b = paths.output_dir / "datasets" / "panel_b"
    frames = {
        "historical_320": hist_use,
        "panel_a_pilot": _panel_frame(panel_a, "pilot", "panel_a_pilot"),
        "panel_a_main": _panel_frame(panel_a, "main", "panel_a_main"),
        "panel_b_pilot": _panel_frame(panel_b, "pilot", "panel_b_pilot"),
        "panel_b_main": _panel_frame(panel_b, "main", "panel_b_main"),
    }

    # Remaining DEV sensitivity families (trajectory blocklist)
    blocked = load_blocked_families(paths)
    space = enumerate_family_space([0, 1])
    unused_dev = sorted(fid for fid, (_, sp) in space.items() if sp == "dev" and fid not in blocked)
    frames_meta = {"unused_dev_d01_families": len(unused_dev)}

    summaries = {name: summarise_cohort(df) for name, df in frames.items()}
    hist_sum = summaries["historical_320"]
    comparisons = {name: compare_to_hist(hist_sum, summaries[name]) for name in frames if name != "historical_320"}

    notes = {
        "name_pool": (
            "Panel A uses the train name pool; historical 320 used DEV. Identifier strings differ by design."
        ),
        "value_partition": (
            "Train vs DEV (start,inc) partitions are disjoint by split_of_values; numerical ranges differ."
        ),
        "operators": (
            "Host cell operators are sampled from the same e0_dev_v3 heldout/train operator lists; "
            "exact mix is stochastic per seed."
        ),
        "distractors": (
            "Panel A preserves distractors {0,1}. Panel B uses {2,3,4,5} and is a distribution shift."
        ),
        "identical_distribution_claim": (
            "Panel A is matched-task / same distractor range, family-disjoint via train namespace. "
            "It is NOT identically distributed to the historical DEV cohort because of name pools "
            "and value partitions. Report TV distances below."
        ),
    }

    plot_distributions(frames, out_dir)
    # Persist combined sample of structural columns
    pd.concat([df.assign(cohort=name) for name, df in frames.items()], ignore_index=True).to_csv(
        out_dir / "cohort_rows.csv", index=False
    )

    report = {
        "summaries": summaries,
        "tv_distances_vs_historical": comparisons,
        "notes": notes,
        "meta": frames_meta,
        "material_differences": [
            k
            for name, diffs in comparisons.items()
            for k, v in diffs.items()
            if name.startswith("panel_a") and v > 0.05
        ],
    }
    (out_dir / "distribution_report.json").write_text(json.dumps(report, indent=2, default=str))
    return report
