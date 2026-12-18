"""Shared Phase 1 helpers: cells, sanity gates, result gates, head-z freeze, cost.

Must not import torch at module top level; must never import rc.grading.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from rc.common.hashing import sha256_file
from rc.common.manifest import git_commit

SUMS_NAME = "SHA256SUMS"
SANITY_TOLERANCE = 0.02
# JarvisLabs on-demand rates already include GST (do not multiply by 1.18 again).
A30_RUPEES_PER_HOUR = 38.88
A100_RUPEES_PER_HOUR = 84.24
GST = 0.18  # documented only; rates above are GST-inclusive
CIRCUIT_TRACER_PIN = "0.5.5"
G1B_N_RANDOM_ALLOWED = (10, 20)
G1B_N_RANDOM_DEFAULT = 20  # PI chooses 10 or 20 via config n_random_sets

G1_FETCH_HEADS: tuple[tuple[int, int], ...] = (
    (23, 5),
    (23, 4),
    (23, 30),
    (21, 11),
    (24, 29),
    (24, 1),
)
G1_EXTRA_HEAD = (24, 31)
G1_PATCH_LAYERS = tuple(range(16, 21))
G1_DEFAULT_N_PAIRS = 320  # all T0–T3 pairs from exec_status_v3 (80/tier × 4)
R1_K_VALUES = (0, 1, 2, 4, 8)
R1_ARMS = ("other_key", "alias_of_query")
R1_TIERS = ("T0", "T1", "T2", "T3")
R1_PAIRS_PER_CELL = 60

PRIMARY_CONTRASTS: dict[str, str] = {
    "AG": "feature clamp/ablate effect on dead-follow and stale following vs clean",
    "G1": "frozen-attention share of LIVE→DEAD patch effect (ii vs i)",
    "G1b": "freeze-scope and random-head mediation of LIVE→DEAD patch; attn-to-literal",
    "G2": "status/provenance transfer effect vs norm-matched random",
    "G2n1": "status transfer vs context-vs-prior and copy-suppression controls (N1)",
    "R1": "slope of dead-follow (and twin apply) in k competing writes",
    "R1nl": "slope of dead-follow under NL proactive-interference / non-taking-effect (N2)",
    "L1": "direction of restoration under DPO↔RLVR / SFT↔DPO assignment and fetch-head patches",
    "L1n3": "share of DPO behaviour restored under gate vs payload patches (N3)",
    "W1": "cosine(delta_DPO, delta_RLVR) and overlap of sparse update with L1 fetch heads",
    "W1b": "dead-follow / LIVE / note-follow after reverting flagged final matrices to DPO",
}

# Result files that prove real compute completed (checked by finish_step / runners).
RESULT_SPECS: dict[str, dict[str, Any]] = {
    "AG": {"rows.parquet": {"min_rows": 1}, "graphs/index.json": {}},
    "G1": {"rows.parquet": {"min_rows": 1}},
    "G1b": {"rows.parquet": {"min_rows": 1}},
    "G2": {"rows.parquet": {"min_rows": 1}},
    "G2n1": {"rows.parquet": {"min_rows": 1}},
    "R1": {"rows.parquet": {"min_rows": 1}},
    "R1nl": {"rows.parquet": {"min_rows": 1}},
    "L1": {"rows.parquet": {"min_rows": 1}, "fetch_heads.json": {}},
    "L1n3": {"rows.parquet": {"min_rows": 1}, "fetch_heads.json": {}},
    "W1": {"rows.parquet": {"min_rows": 1}, "flagged.json": {}},
    "W1b": {"rows.parquet": {"min_rows": 1}, "revert_plan.json": {}},
}


@dataclass(frozen=True)
class Cell:
    experiment: str
    step: str
    key: str
    n_items: int
    detail: dict[str, Any] = field(default_factory=dict)

    def line(self) -> str:
        bits = ", ".join(f"{k}={v}" for k, v in sorted(self.detail.items()))
        suffix = f" ({bits})" if bits else ""
        return f"{self.experiment}/{self.step} cell={self.key} n={self.n_items}{suffix}"


@dataclass
class CostEstimate:
    hours_a30: float
    hours_a100: float
    rupees_a30_gst: float
    rupees_a100_gst: float
    forwards: int
    disk_gb: float
    notes: list[str] = field(default_factory=list)

    def lines(self) -> list[str]:
        out = [
            f"forwards={self.forwards} disk≈{self.disk_gb:.1f} GB",
            (
                f"A30: {self.hours_a30:.2f} h → Rs {self.rupees_a30_gst:.0f} "
                f"(Rs {A30_RUPEES_PER_HOUR}/h GST-inclusive)"
            ),
            (
                f"A100: {self.hours_a100:.2f} h → Rs {self.rupees_a100_gst:.0f} "
                f"(Rs {A100_RUPEES_PER_HOUR}/h GST-inclusive)"
            ),
        ]
        out.extend(self.notes)
        return out


# Measured on A100 40GB: G1 320 pairs × 5 layers finished in 9 min → 9600 forwards (Qwen3-4B).
MEASURED_G1_FORWARDS = 9600
MEASURED_G1_MINUTES_A100 = 9.0
SEC_PER_FORWARD_QWEN3_4B = (MEASURED_G1_MINUTES_A100 * 60.0) / MEASURED_G1_FORWARDS  # 0.05625
OLMO_VS_QWEN_SEC_FACTOR = 1.8  # until Olmo wall-clock is measured
SEC_PER_FORWARD_OLMO3_7B = SEC_PER_FORWARD_QWEN3_4B * OLMO_VS_QWEN_SEC_FACTOR
# Back-compat alias (Qwen3-4B measured).
SEC_PER_FORWARD_A100_MEASURED = SEC_PER_FORWARD_QWEN3_4B


def model_family(model: str | None) -> str:
    name = str(model or "").lower()
    if "olmo" in name:
        return "olmo"
    return "qwen"


def sec_per_forward_for_family(family: str) -> float:
    key = str(family).lower()
    if key in ("olmo", "olmo3", "olmo3-7b"):
        return SEC_PER_FORWARD_OLMO3_7B
    if key in ("qwen", "qwen3", "qwen3-4b"):
        return SEC_PER_FORWARD_QWEN3_4B
    raise ValueError(f"unknown model family {family!r}; expected qwen or olmo")


def sec_per_forward_for_model(model: str) -> float:
    return sec_per_forward_for_family(model_family(model))


def estimate_dict(est: CostEstimate) -> dict[str, Any]:
    return {
        "hours_a30": est.hours_a30,
        "hours_a100": est.hours_a100,
        "rupees_a30_gst": est.rupees_a30_gst,
        "rupees_a100_gst": est.rupees_a100_gst,
        "forwards": est.forwards,
        "disk_gb": est.disk_gb,
        "notes": list(est.notes),
    }


def cost_from_forwards(
    forwards: int,
    *,
    sec_per_forward_a100: float | None = None,
    model_family_name: str | None = None,
    model: str | None = None,
    a30_slowdown: float = 1.8,
    setup_hours: float = 0.25,
    disk_gb: float = 0.0,
    notes: Sequence[str] | None = None,
) -> CostEstimate:
    if sec_per_forward_a100 is None:
        if model_family_name is not None:
            sec_per_forward_a100 = sec_per_forward_for_family(model_family_name)
        elif model is not None:
            sec_per_forward_a100 = sec_per_forward_for_model(model)
        else:
            sec_per_forward_a100 = SEC_PER_FORWARD_QWEN3_4B
    hours_a100 = setup_hours + forwards * sec_per_forward_a100 / 3600.0
    hours_a30 = setup_hours + forwards * sec_per_forward_a100 * a30_slowdown / 3600.0
    note_list = list(notes or ())
    note_list.append(f"sec/forward_a100={sec_per_forward_a100:.5f} (rates GST-inclusive)")
    return CostEstimate(
        hours_a30=hours_a30,
        hours_a100=hours_a100,
        # Field names keep `_gst` suffix for API stability; values use GST-inclusive rates.
        rupees_a30_gst=hours_a30 * A30_RUPEES_PER_HOUR,
        rupees_a100_gst=hours_a100 * A100_RUPEES_PER_HOUR,
        forwards=int(forwards),
        disk_gb=float(disk_gb),
        notes=note_list,
    )


def resolve_g1b_n_random_sets(cfg: Mapping[str, Any] | None = None) -> int:
    raw = G1B_N_RANDOM_DEFAULT if not cfg else cfg.get("n_random_sets", G1B_N_RANDOM_DEFAULT)
    n = int(raw if raw is not None else G1B_N_RANDOM_DEFAULT)
    if n not in G1B_N_RANDOM_ALLOWED:
        raise ValueError(
            f"G1b n_random_sets must be one of {G1B_N_RANDOM_ALLOWED} (PI chooses); got {n}"
        )
    return n


def stamp_measured_timing(
    out: Path,
    *,
    gpu_seconds: float,
    forwards: int | None = None,
    forwards_basis: str | None = None,
    model: str | None = None,
    model_family_name: str | None = None,
) -> dict[str, Any]:
    """Merge measured sec/forward into summary.json for later cost estimates.

    ``forwards`` must be an actual forward count. Do not pass parquet row counts unless
    demonstrably 1:1 with forwards (document via ``forwards_basis``).
    """
    out = Path(out)
    path = out / "summary.json"
    summary: dict[str, Any] = {}
    if path.is_file():
        summary = json.loads(path.read_text(encoding="utf-8"))
    basis = forwards_basis or summary.get("forwards_basis") or (
        "counted" if forwards is not None else "unavailable"
    )
    timing: dict[str, Any] = {
        "gpu_seconds": float(gpu_seconds),
        "forwards": int(forwards) if forwards is not None else summary.get("n_forwards"),
        "forwards_basis": basis,
    }
    n_fwd = timing["forwards"]
    if (
        n_fwd is not None
        and int(n_fwd) > 0
        and float(gpu_seconds) > 0
        and basis not in ("unavailable", "n_rows_not_equivalent")
    ):
        timing["measured_sec_per_forward"] = float(gpu_seconds) / float(n_fwd)
    else:
        timing["measured_sec_per_forward"] = None
        if basis == "n_rows_not_equivalent":
            timing["note"] = (
                "row count ≠ forward count for this step; measured_sec_per_forward left unset"
            )
    fam = model_family_name or (model_family(model) if model else summary.get("model_family"))
    if fam:
        timing["model_family"] = fam
        timing["assumed_sec_per_forward"] = sec_per_forward_for_family(str(fam))
    if model:
        timing["model"] = model
    summary["timing"] = timing
    if timing.get("measured_sec_per_forward") is not None:
        summary["measured_sec_per_forward"] = timing["measured_sec_per_forward"]
    write_json(out / "summary.json", summary)
    return timing


def have_sums(out: Path) -> bool:
    return (Path(out) / SUMS_NAME).is_file()


def verify_sha256sums(out: Path) -> dict[str, Any]:
    """Check every SHA256SUMS line against file contents. Fail closed on mismatch or missing files."""
    root = Path(out)
    sums = root / SUMS_NAME
    if not sums.is_file():
        raise RuntimeError(f"missing {SUMS_NAME} under {root}")
    checked = 0
    for raw in sums.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise RuntimeError(f"malformed {SUMS_NAME} line: {line!r}")
        digest, rel = parts[0], parts[1]
        path = root / rel
        if not path.is_file():
            raise RuntimeError(f"{SUMS_NAME} lists missing file {rel}")
        got = sha256_file(path)
        if got != digest:
            raise RuntimeError(f"{SUMS_NAME} mismatch for {rel}: listed={digest} actual={got}")
        checked += 1
    if checked == 0:
        raise RuntimeError(f"{SUMS_NAME} is empty under {root}")
    return {"n_checked": checked, "path": str(sums)}


def write_sums(out: Path) -> Path:
    root = Path(out)
    lines = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != SUMS_NAME:
            lines.append(f"{sha256_file(p)}  {p.relative_to(root).as_posix()}")
    path = root / SUMS_NAME
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def sanity_gate(clean: float, noop: float, *, tolerance: float = SANITY_TOLERANCE, label: str = "metric") -> None:
    if abs(float(noop) - float(clean)) > float(tolerance):
        raise RuntimeError(
            f"sanity gate failed for {label}: clean={clean!r} noop={noop!r} tol={tolerance} (aborting step)"
        )


def parse_head_specs(specs: Sequence[str] | Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for raw in specs:
        if isinstance(raw, tuple) and len(raw) == 2:
            out.append((int(raw[0]), int(raw[1])))
            continue
        s = str(raw).strip().upper().replace(" ", "")
        if ":" in s:
            a, b = s.split(":", 1)
            out.append((int(a), int(b)))
            continue
        if s.startswith("L") and "H" in s:
            body = s[1:]
            layer_s, head_s = body.split("H", 1)
            out.append((int(layer_s), int(head_s)))
            continue
        raise ValueError(f"unrecognised head spec {raw!r}")
    return out


def head_label(layer: int, head: int) -> str:
    return f"L{int(layer)}H{int(head)}"


def layer_matched_random_heads(
    heads: Sequence[tuple[int, int]],
    *,
    n_model_heads: int,
    seed: int,
    n_sets: int = 5,
) -> list[list[tuple[int, int]]]:
    import random

    rng = random.Random(seed)
    by_layer: dict[int, list[int]] = {}
    for layer, head in heads:
        by_layer.setdefault(int(layer), []).append(int(head))
    sets: list[list[tuple[int, int]]] = []
    for _ in range(n_sets):
        chosen: list[tuple[int, int]] = []
        for layer, used in sorted(by_layer.items()):
            banned = set(used)
            pool = [h for h in range(n_model_heads) if h not in banned]
            if len(pool) < len(used):
                pool = list(range(n_model_heads))
            picks = rng.sample(pool, k=len(used))
            chosen.extend((layer, h) for h in picks)
        sets.append(chosen)
    return sets


def primary_contrast_block(experiment: str, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    block = {
        "experiment": experiment,
        "primary_contrast": PRIMARY_CONTRASTS[experiment],
        "git_commit": git_commit(),
    }
    if extra:
        block.update(dict(extra))
    return block


def write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(payload), indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return path


def frozen_attention_share(effect_full: float, effect_frozen: float) -> float:
    """Fraction of the LIVE→DEAD patch effect that **remains** when fetch heads are frozen to DEAD.

    High share → most of the effect survives without those heads changing → the effect does
    **not** go through those heads. Low share → freezing kills the effect → mediation via them.
    """
    denom = abs(float(effect_full))
    if denom < 1e-12:
        return float("nan")
    return float(effect_frozen) / float(effect_full)


def slope_in_k(ks: Sequence[int], rates: Sequence[float]) -> float:
    import numpy as np

    x = np.asarray(ks, dtype=np.float64)
    y = np.asarray(rates, dtype=np.float64)
    if len(x) < 2 or np.allclose(x, x[0]):
        return float("nan")
    x_c = x - x.mean()
    y_c = y - y.mean()
    return float((x_c * y_c).sum() / (x_c * x_c).sum())


def cells_as_dicts(cells: Sequence[Cell]) -> list[dict[str, Any]]:
    return [asdict(c) for c in cells]


def skip_if_done(out: Path, echo=print) -> bool:
    if have_sums(out):
        echo(f"skip: {out}/{SUMS_NAME} exists")
        return True
    return False


def load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must be a mapping")
    return raw


def _count_rows(path: Path) -> int:
    if path.suffix == ".parquet":
        import pandas as pd

        return int(len(pd.read_parquet(path)))
    if path.suffix == ".jsonl":
        return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    if path.suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return len(raw)
        if isinstance(raw, dict):
            for key in ("rows", "heads", "graphs", "items", "matrices"):
                if isinstance(raw.get(key), list):
                    return len(raw[key])
            return 1 if raw else 0
    return 1 if path.is_file() and path.stat().st_size > 0 else 0


def assert_results(out: Path, experiment: str, specs: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, int]:
    """Require every declared result file to exist with enough rows. Raises on stub/empty outputs."""
    wanted = dict(specs or RESULT_SPECS.get(experiment) or {"rows.parquet": {"min_rows": 1}})
    counts: dict[str, int] = {}
    missing = []
    empty = []
    for rel, rule in wanted.items():
        path = Path(out) / rel
        if not path.is_file():
            missing.append(rel)
            continue
        n = _count_rows(path)
        counts[rel] = n
        min_rows = int(rule.get("min_rows") or 0)
        if min_rows and n < min_rows:
            empty.append(f"{rel} (n={n} < {min_rows})")
    if missing or empty:
        raise RuntimeError(
            f"{experiment} refused to finish: missing={missing or None} empty={empty or None}. "
            "Silent stubs are not allowed."
        )
    return counts


def finish_step(
    out: Path,
    manifest_path: Path,
    *,
    experiment: str,
    gpu_seconds: float = 0.0,
    forwards: int | None = None,
    forwards_basis: str | None = None,
    model: str | None = None,
    model_family_name: str | None = None,
    rupees_per_hour: float = A100_RUPEES_PER_HOUR,
    required: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, int]:
    """Validate result files, stamp timing + manifest, write SHA256SUMS. Never marks success on empty stubs."""
    from rc.common.manifest import finish_manifest

    counts = assert_results(out, experiment, required)
    stamp_measured_timing(
        out,
        gpu_seconds=gpu_seconds,
        forwards=forwards,
        forwards_basis=forwards_basis,
        model=model,
        model_family_name=model_family_name,
    )
    finish_manifest(manifest_path, gpu_seconds=gpu_seconds, rupees_per_gpu_hour=rupees_per_hour)
    write_sums(out)
    return counts


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(dict(row), sort_keys=True, default=str) + "\n")


def write_rows_parquet(out: Path, rows: Sequence[Mapping[str, Any]], name: str = "rows.parquet") -> Path:
    import pandas as pd

    if not rows:
        raise RuntimeError(f"refusing to write empty {name}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    pd.DataFrame(list(rows)).to_parquet(path)
    return path


# ---------------------------------------------------------------------------
# Per-head z (pre-o_proj) capture / freeze
# ---------------------------------------------------------------------------


def _head_dim(loaded) -> int:
    cfg = loaded.model.config
    if getattr(cfg, "head_dim", None):
        return int(cfg.head_dim)
    return int(loaded.d_model // loaded.n_heads)


def capture_attn_z(loaded, ids: Sequence[int], layers: Sequence[int]) -> dict[int, Any]:
    """Capture pre-``o_proj`` activations ``z`` [B, T, H*d] per layer via an o_proj pre-hook."""
    import torch

    store: dict[int, Any] = {}
    handles = []

    def make_hook(layer: int):
        def hook(mod, args):  # noqa: ANN001
            h = args[0]
            store[layer] = h.detach().to("cpu", copy=True)

        return hook

    try:
        for L in layers:
            attn = loaded.attn(int(L))
            o_proj = getattr(attn, "o_proj", None)
            if o_proj is None:
                raise RuntimeError(f"layer {L} attention has no o_proj")
            handles.append(o_proj.register_forward_pre_hook(make_hook(int(L))))
        device = next(loaded.model.parameters()).device
        with torch.no_grad():
            loaded.model(input_ids=torch.tensor([list(ids)], device=device), use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return store


class HeadPatchError(RuntimeError):
    """Fail-closed attention-head z patch: missing donor, bad positions, or skipped heads."""


def _as_seq_z(dead: Any):
    """Normalize donor z to [T_src, d]. Accepts [T, d] or [B, T, d] with B==1."""
    if hasattr(dead, "dim") and dead.dim() == 3:
        if int(dead.shape[0]) != 1:
            raise HeadPatchError(f"donor z batch size {int(dead.shape[0])} is not 1")
        return dead[0]
    return dead


def freeze_heads_z(
    loaded,
    layer_heads: Sequence[tuple[int, int]],
    dead_z: Mapping[int, Any],
    positions: Sequence[int],
    *,
    source_rows: Sequence[int] | None = None,
    applied: list[dict[str, Any]] | None = None,
):
    """Replace listed heads' pre-o_proj slices at ``positions``.

    ``source_rows`` maps each target position to a row of the donor tensor.
    Full-sequence caches (G1/G1b): omit ``source_rows`` so row *p* patches token *p*.
    Compact donor caches (L1/L1n3): pass ``source_rows = range(len(positions))`` so
    compact row *i* patches ``positions[i]``. Never index a compact cache with the
    absolute token index.

    Fail closed on missing layers, out-of-range positions/heads, or dtype/shape errors.
    """
    from contextlib import ExitStack, contextmanager

    head_dim = _head_dim(loaded)
    pos = [int(p) for p in positions]
    if not pos:
        raise HeadPatchError("freeze_heads_z requires non-empty positions")
    if not layer_heads:
        raise HeadPatchError("freeze_heads_z requires at least one (layer, head)")
    if source_rows is None:
        src_rows = list(pos)
    else:
        src_rows = [int(i) for i in source_rows]
        if len(src_rows) != len(pos):
            raise HeadPatchError(
                f"source_rows length {len(src_rows)} != positions length {len(pos)}"
            )

    by_layer: dict[int, list[int]] = {}
    for layer, head in layer_heads:
        by_layer.setdefault(int(layer), []).append(int(head))
    missing = [L for L in by_layer if L not in dead_z]
    if missing:
        raise HeadPatchError(f"donor z missing layers {missing}")

    n_heads_model = int(loaded.n_heads)
    for L, heads in by_layer.items():
        bad = [h for h in heads if h < 0 or h >= n_heads_model]
        if bad:
            raise HeadPatchError(f"layer {L}: heads {bad} outside n_heads={n_heads_model}")

    @contextmanager
    def _cm():
        with ExitStack() as stack:
            n_requested = 0
            n_applied_box = {"n": 0}

            for layer, heads in by_layer.items():
                dead = _as_seq_z(dead_z[layer])
                attn = loaded.attn(layer)
                o_proj = getattr(attn, "o_proj", None)
                if o_proj is None:
                    raise HeadPatchError(f"layer {layer} attention has no o_proj")
                heads_local = list(heads)
                n_requested += len(pos) * len(heads_local)

                def make_hook(dead_t, head_list, pos_list, src_list, layer_i):
                    def hook(mod, args):  # noqa: ANN001
                        h = args[0]
                        new = h.clone()
                        src = dead_t.to(device=h.device, dtype=h.dtype)
                        if src.dim() != 2:
                            raise HeadPatchError(
                                f"layer {layer_i}: donor z must be [T,d] after squeeze, got {tuple(src.shape)}"
                            )
                        for p, sr in zip(pos_list, src_list):
                            if p < 0 or p >= int(h.shape[1]):
                                raise HeadPatchError(
                                    f"layer {layer_i}: target position {p} does not fit sequence length {int(h.shape[1])}"
                                )
                            if sr < 0 or sr >= int(src.shape[0]):
                                raise HeadPatchError(
                                    f"layer {layer_i}: source row {sr} does not fit compact/full donor z "
                                    f"length {int(src.shape[0])} (absolute token index used on a compact cache?)"
                                )
                            for head in head_list:
                                lo, hi = head * head_dim, (head + 1) * head_dim
                                if hi > int(h.shape[-1]) or hi > int(src.shape[-1]):
                                    raise HeadPatchError(
                                        f"layer {layer_i} head {head}: slice [{lo}:{hi}] exceeds "
                                        f"hidden {int(h.shape[-1])} or donor {int(src.shape[-1])}"
                                    )
                                new[:, p, lo:hi] = src[sr, lo:hi]
                                n_applied_box["n"] += int(h.shape[0])
                                if applied is not None:
                                    applied.append(
                                        {
                                            "layer": layer_i,
                                            "head": int(head),
                                            "target_pos": int(p),
                                            "source_row": int(sr),
                                            "lo": int(lo),
                                            "hi": int(hi),
                                        }
                                    )
                        return (new,) + tuple(args[1:])

                    return hook

                handle = o_proj.register_forward_pre_hook(
                    make_hook(dead, heads_local, pos, src_rows, layer)
                )
                stack.callback(handle.remove)
            yield {
                "n_requested_sites": n_requested,
                "n_applied": n_applied_box,
            }
            if n_applied_box["n"] <= 0:
                raise HeadPatchError(
                    "freeze_heads_z attached but applied zero head slices (hook did not run)"
                )

    return _cm()


def scale_heads_to_model(
    heads: Sequence[tuple[int, int]],
    *,
    n_layers: int,
    n_heads: int,
) -> list[tuple[int, int]]:
    """Map production head ids onto a tiny model (mod n_layers / n_heads). Deduplicates."""
    seen: set[tuple[int, int]] = set()
    out: list[tuple[int, int]] = []
    for layer, head in heads:
        key = (int(layer) % max(n_layers, 1), int(head) % max(n_heads, 1))
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out or [(0, 0)]


def freeze_positions_for_scope(
    *,
    scope: str,
    n_tokens: int,
    answer: Sequence[int],
    read: Sequence[int],
    assign: Sequence[int],
) -> list[int]:
    """Positions at which to freeze head-z for G1b scopes."""
    key = str(scope).lower().replace("-", "_")
    if key in ("answer", "answer_only"):
        return [int(p) for p in answer]
    if key in ("read", "read_line", "read_line_only"):
        return [int(p) for p in read] or [int(p) for p in answer]
    if key in ("after_assign", "all_after_assign", "all_positions_after_assignment"):
        start = min(assign) if assign else max(0, n_tokens - 2)
        return list(range(int(start), int(n_tokens)))
    raise ValueError(f"unknown freeze scope {scope!r}")
