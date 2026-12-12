"""RvC bridge analysis: value versus instruction transfer split by value_form.

Question (prereg/rvc_bridge.md): at the frozen site, does the model carry a stored result
(value transfer) or the operation (instruction transfer), and does that depend on whether the
value is available as text (``written``) versus having to be computed (``computed``)?

This module reports:

- triad label win shares split by ``value_form``;
- written-minus-computed difference of the value-minus-instruction contrast, with a family
  bootstrap CI;
- the same split for E0 PERSIST and justified-update rates;
- the same split for E1 probe accuracy.

Labels and grades are never produced here; callers pass execution-graded labels and rates.
Offline analysis only: no model forward passes, no GPU.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from rc.analysis import triad_rule
from rc.analysis.stats import MIN_CLUSTERS, family_bootstrap
from rc.gen.triads import VALUE_FORMS

VALUE = "value"
INSTRUCTION = "instruction"
WRITTEN = "written"
COMPUTED = "computed"
H_RVC0 = "H-RVC0"
H_RVC1 = "H-RVC1"
H_RVC2 = "H-RVC2"
HYPOTHESES = (H_RVC0, H_RVC1, H_RVC2)

# Proposed numeric criteria (prereg/rvc_bridge.md). PENDING-PI until signed.
DEFAULT_MIN_MARGIN = 0.0  # family-bootstrap 95% CI lower bound must exceed this
DEFAULT_N_BOOT = 4000
DEFAULT_ALPHA = 0.05


def _as_str_array(xs: Sequence[Any]) -> np.ndarray:
    return np.asarray([str(x) for x in xs], dtype=object)


def _check_parallel(*arrays: Sequence[Any]) -> None:
    lengths = {len(a) for a in arrays}
    if len(lengths) != 1:
        raise ValueError("inputs must have the same length")


def contrast_scores(labels: Sequence[str]) -> np.ndarray:
    """Per-triad score: +1 value, -1 instruction, 0 otherwise (including none / unmatched / binding)."""
    lab = _as_str_array(labels)
    out = np.zeros(len(lab), dtype=float)
    out[lab == VALUE] = 1.0
    out[lab == INSTRUCTION] = -1.0
    return out


def label_distribution_by_value_form(
    labels: Sequence[str],
    families: Sequence[Any],
    value_forms: Sequence[str],
) -> dict[str, Any]:
    """Win shares (``triad_rule.win_shares``) pooled and per family, split by value_form."""
    _check_parallel(labels, families, value_forms)
    lab, fam, vf = _as_str_array(labels), _as_str_array(families), _as_str_array(value_forms)
    by_form: dict[str, Any] = {}
    for form in VALUE_FORMS:
        mask = vf == form
        by_form[form] = triad_rule.win_shares(lab[mask].tolist(), fam[mask].tolist()) if mask.any() else {
            "by_family": {},
            "pooled": {k: float("nan") for k in triad_rule.COMPLETE_LABELS}
            | {"n_complete": 0, "unmatched_share": float("nan")},
        }
    return dict(by_value_form=by_form, overall=triad_rule.win_shares(labels, families))


def _rate_bootstrap(
    indicators: np.ndarray,
    families: np.ndarray,
    n_boot: int,
    seed: int,
    alpha: float,
    min_families: int,
) -> dict[str, Any]:
    if len(indicators) == 0:
        return dict(estimate=float("nan"), lo=None, hi=None, n_families=0, n_items=0, interval_ok=False)
    return family_bootstrap(
        indicators, families.astype(str), n_boot=n_boot, seed=seed, alpha=alpha, min_families=min_families,
    )


def value_vs_instruction_by_form(
    labels: Sequence[str],
    families: Sequence[Any],
    value_forms: Sequence[str],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
    alpha: float = DEFAULT_ALPHA,
    min_families: int = MIN_CLUSTERS,
) -> dict[str, Any]:
    """Value-minus-instruction contrast mean per value_form, with family-bootstrap intervals.

    The per-triad score is +1 for a value label, -1 for instruction, 0 otherwise. Its mean equals
    value_share - instruction_share over the scored triads in that form.
    """
    _check_parallel(labels, families, value_forms)
    lab, fam, vf = _as_str_array(labels), _as_str_array(families), _as_str_array(value_forms)
    scores = contrast_scores(lab.tolist())
    by_form: dict[str, Any] = {}
    for form in VALUE_FORMS:
        mask = vf == form
        shares = triad_rule.win_shares(lab[mask].tolist(), fam[mask].tolist())["pooled"] if mask.any() else {}
        boot = _rate_bootstrap(scores[mask], fam[mask], n_boot, seed, alpha, min_families)
        by_form[form] = dict(
            value_share=shares.get(VALUE, float("nan")),
            instruction_share=shares.get(INSTRUCTION, float("nan")),
            contrast=boot["estimate"],
            lo=boot["lo"],
            hi=boot["hi"],
            interval_ok=boot["interval_ok"],
            n_families=boot["n_families"],
            n_items=boot["n_items"],
        )
    return by_form


def written_minus_computed(
    values: Sequence[float],
    families: Sequence[Any],
    value_forms: Sequence[str],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
    alpha: float = DEFAULT_ALPHA,
    min_families: int = MIN_CLUSTERS,
) -> dict[str, Any]:
    """Written mean minus computed mean of ``values``, with a family bootstrap CI.

    Families present in both forms are the bootstrap units: each resample draws families with
    replacement and recomputes mean(written) - mean(computed) on the items of those families.
    Families that appear in only one form are dropped from the interval (reported in ``dropped``).
    """
    _check_parallel(values, families, value_forms)
    v = np.asarray(values, float)
    fam = _as_str_array(families)
    vf = _as_str_array(value_forms)
    if not np.all(np.isfinite(v)):
        raise ValueError("values must be finite")
    unknown = set(vf.tolist()) - set(VALUE_FORMS)
    if unknown:
        raise ValueError(f"unknown value_form: {sorted(unknown)}")

    written_fams = set(fam[vf == WRITTEN].tolist())
    computed_fams = set(fam[vf == COMPUTED].tolist())
    both = sorted(written_fams & computed_fams)
    dropped = sorted((written_fams | computed_fams) - set(both))
    out: dict[str, Any] = dict(
        estimate=float("nan"), lo=None, hi=None, interval_ok=False,
        n_families=len(both), n_items=int(len(v)), dropped=dropped,
        written_mean=float(v[vf == WRITTEN].mean()) if (vf == WRITTEN).any() else float("nan"),
        computed_mean=float(v[vf == COMPUTED].mean()) if (vf == COMPUTED).any() else float("nan"),
    )
    if (vf == WRITTEN).any() and (vf == COMPUTED).any():
        out["estimate"] = out["written_mean"] - out["computed_mean"]
    if len(both) < min_families:
        return out

    w_sums, w_counts, c_sums, c_counts = [], [], [], []
    for f in both:
        wm, cm = (fam == f) & (vf == WRITTEN), (fam == f) & (vf == COMPUTED)
        w_sums.append(float(v[wm].sum()))
        w_counts.append(float(wm.sum()))
        c_sums.append(float(v[cm].sum()))
        c_counts.append(float(cm.sum()))
    w_sums_a = np.asarray(w_sums)
    w_counts_a = np.asarray(w_counts)
    c_sums_a = np.asarray(c_sums)
    c_counts_a = np.asarray(c_counts)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(both), size=(n_boot, len(both)))
    w_rate = w_sums_a[draws].sum(axis=1) / w_counts_a[draws].sum(axis=1)
    c_rate = c_sums_a[draws].sum(axis=1) / c_counts_a[draws].sum(axis=1)
    boot = w_rate - c_rate
    from rc.analysis.stats import expanded_alpha

    a = expanded_alpha(alpha, len(both))
    lo, hi = np.percentile(boot, [100 * a / 2, 100 * (1 - a / 2)])
    out.update(lo=float(lo), hi=float(hi), interval_ok=True)
    # Point estimate restricted to families in both forms (matches the bootstrap).
    out["estimate"] = float(
        w_sums_a.sum() / w_counts_a.sum() - c_sums_a.sum() / c_counts_a.sum()
    )
    return out


def triad_written_minus_computed(
    labels: Sequence[str],
    families: Sequence[Any],
    value_forms: Sequence[str],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
    alpha: float = DEFAULT_ALPHA,
    min_families: int = MIN_CLUSTERS,
) -> dict[str, Any]:
    """Written-minus-computed difference of the value-minus-instruction contrast, family bootstrap CI."""
    scores = contrast_scores(labels)
    by_form = value_vs_instruction_by_form(
        labels, families, value_forms, n_boot=n_boot, seed=seed, alpha=alpha, min_families=min_families,
    )
    diff = written_minus_computed(
        scores.tolist(), families, value_forms, n_boot=n_boot, seed=seed, alpha=alpha,
        min_families=min_families,
    )
    return dict(by_value_form=by_form, written_minus_computed=diff)


def binary_rate_by_value_form(
    indicators: Sequence[float | int | bool],
    families: Sequence[Any],
    value_forms: Sequence[str],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
    alpha: float = DEFAULT_ALPHA,
    min_families: int = MIN_CLUSTERS,
) -> dict[str, Any]:
    """Rate of a 0/1 outcome split by value_form, plus written-minus-computed with family bootstrap CI.

    Used for E0 PERSIST / justified-update indicators and for E1 probe correctness indicators.
    """
    _check_parallel(indicators, families, value_forms)
    y = np.asarray(indicators, float)
    fam = _as_str_array(families)
    vf = _as_str_array(value_forms)
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("indicators must be 0/1")
    by_form: dict[str, Any] = {}
    for form in VALUE_FORMS:
        mask = vf == form
        boot = _rate_bootstrap(y[mask], fam[mask], n_boot, seed, alpha, min_families)
        by_form[form] = dict(
            rate=boot["estimate"], lo=boot["lo"], hi=boot["hi"], interval_ok=boot["interval_ok"],
            n_families=boot["n_families"], n_items=boot["n_items"],
        )
    diff = written_minus_computed(
        y.tolist(), families, value_forms, n_boot=n_boot, seed=seed, alpha=alpha, min_families=min_families,
    )
    return dict(by_value_form=by_form, written_minus_computed=diff)


def e0_outcomes_by_value_form(
    persist: Sequence[float | int | bool],
    justified: Sequence[float | int | bool],
    families: Sequence[Any],
    value_forms: Sequence[str],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
    alpha: float = DEFAULT_ALPHA,
    min_families: int = MIN_CLUSTERS,
) -> dict[str, Any]:
    """E0 PERSIST and justified-update rates split by value_form, with written-minus-computed CIs."""
    _check_parallel(persist, justified, families, value_forms)
    return dict(
        persist=binary_rate_by_value_form(
            persist, families, value_forms, n_boot=n_boot, seed=seed, alpha=alpha, min_families=min_families,
        ),
        justified=binary_rate_by_value_form(
            justified, families, value_forms, n_boot=n_boot, seed=seed, alpha=alpha, min_families=min_families,
        ),
    )


def e1_probe_accuracy_by_value_form(
    correct: Sequence[float | int | bool],
    families: Sequence[Any],
    value_forms: Sequence[str],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
    alpha: float = DEFAULT_ALPHA,
    min_families: int = MIN_CLUSTERS,
) -> dict[str, Any]:
    """E1 probe accuracy (0/1 per item) split by value_form, with written-minus-computed CI."""
    return binary_rate_by_value_form(
        correct, families, value_forms, n_boot=n_boot, seed=seed, alpha=alpha, min_families=min_families,
    )


def _dominates(row: Mapping[str, Any], positive: bool, min_margin: float) -> bool:
    """True when the contrast CI clears ``min_margin`` in the claimed direction and the interval exists."""
    if not row.get("interval_ok"):
        return False
    lo, hi = row["lo"], row["hi"]
    if positive:
        return lo is not None and lo > min_margin
    return hi is not None and hi < -min_margin


def decide_rvc(
    labels: Sequence[str],
    families: Sequence[Any],
    value_forms: Sequence[str],
    *,
    min_margin: float = DEFAULT_MIN_MARGIN,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
    alpha: float = DEFAULT_ALPHA,
    min_families: int = MIN_CLUSTERS,
) -> dict[str, Any]:
    """Apply the proposed H-RVC0 / H-RVC1 / H-RVC2 numeric criteria to triad labels.

    H-RVC1: on written items, value dominates instruction (contrast lo > min_margin).
    H-RVC2: on computed items, instruction dominates value (contrast hi < -min_margin).
    H-RVC0: written-minus-computed contrast difference has a CI that contains 0 (no detectable difference).

    Hypotheses are reported independently (H-RVC1 and H-RVC2 can both pass). ``label`` is the
    conjunction summary: both directional claims -> "interaction"; only H-RVC0 -> "H-RVC0";
    otherwise the single passing directional hypothesis or "none".
    """
    report = triad_written_minus_computed(
        labels, families, value_forms, n_boot=n_boot, seed=seed, alpha=alpha, min_families=min_families,
    )
    by_form = report["by_value_form"]
    diff = report["written_minus_computed"]
    h1 = _dominates(by_form[WRITTEN], positive=True, min_margin=min_margin)
    h2 = _dominates(by_form[COMPUTED], positive=False, min_margin=min_margin)
    h0 = bool(
        diff.get("interval_ok")
        and diff["lo"] is not None
        and diff["hi"] is not None
        and diff["lo"] <= 0.0 <= diff["hi"]
    )
    passes = {H_RVC0: h0, H_RVC1: h1, H_RVC2: h2}
    if h1 and h2:
        label = "interaction"
    elif h1 and not h2:
        label = H_RVC1
    elif h2 and not h1:
        label = H_RVC2
    elif h0:
        label = H_RVC0
    else:
        label = "none"
    return dict(
        label=label,
        passes=passes,
        min_margin=min_margin,
        distributions=label_distribution_by_value_form(labels, families, value_forms),
        **report,
    )


def decide_rvc_arms(
    written_labels: Sequence[str],
    written_families: Sequence[Any],
    computed_labels: Sequence[str],
    computed_families: Sequence[Any],
    *,
    min_margin: float = DEFAULT_MIN_MARGIN,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
    alpha: float = DEFAULT_ALPHA,
    min_families: int = MIN_CLUSTERS,
) -> dict[str, Any]:
    """RvC decision when written and computed triads are separate E2 arms (Lane B), not one mixed pool.

    Concatenates the two arms with value_form tags and delegates to ``decide_rvc``.
    """
    labels = list(written_labels) + list(computed_labels)
    families = list(written_families) + list(computed_families)
    forms = [WRITTEN] * len(written_labels) + [COMPUTED] * len(computed_labels)
    report = decide_rvc(
        labels, families, forms, min_margin=min_margin, n_boot=n_boot, seed=seed, alpha=alpha,
        min_families=min_families,
    )
    report["arms"] = {
        WRITTEN: dict(n=len(written_labels), n_families=len(set(map(str, written_families)))),
        COMPUTED: dict(n=len(computed_labels), n_families=len(set(map(str, computed_families)))),
    }
    return report


def dry_run_cost(
    n_triads: int = 400,
    n_families: int = 40,
    n_boot: int = DEFAULT_N_BOOT,
    n_e0_items: int = 2000,
    n_e1_items: int = 2000,
) -> dict[str, Any]:
    """CPU-only cost estimate for the RvC bridge analyses. No GPU, no paid APIs."""
    if min(n_triads, n_families, n_boot, n_e0_items, n_e1_items) < 0:
        raise ValueError("counts must be non-negative")
    # Rough arithmetic: each bootstrap resample is O(n_families) reductions; three analyses.
    boot_ops = 3 * n_boot * max(n_families, 1)
    return dict(
        status="dry-run",
        gpu_hours=0.0,
        rupees=0.0,
        model="none (offline analysis)",
        n_triads=n_triads,
        n_families=n_families,
        n_boot=n_boot,
        n_e0_items=n_e0_items,
        n_e1_items=n_e1_items,
        estimated_boot_ops=boot_ops,
        note="Labels and grades come from program execution only; this path loads no weights.",
    )
