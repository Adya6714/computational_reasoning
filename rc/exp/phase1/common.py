"""Shared Phase 1 helpers: cells, sanity gates, sums, cost, primary contrasts.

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
A30_RUPEES_PER_HOUR = 38.88
A100_RUPEES_PER_HOUR = 84.24
GST = 0.18

# Six stale-fetch heads from wave findings (C26), plus optional L24H31.
G1_FETCH_HEADS: tuple[tuple[int, int], ...] = (
    (23, 5),
    (23, 4),
    (23, 30),
    (21, 11),
    (24, 29),
    (24, 1),
)
G1_EXTRA_HEAD = (24, 31)
G1_PATCH_LAYERS = tuple(range(16, 21))  # L16–L20 assignment-line residual
R1_K_VALUES = (0, 1, 2, 4, 8)
R1_ARMS = ("other_key", "alias_of_query")
R1_TIERS = ("T0", "T1", "T2", "T3")
R1_PAIRS_PER_CELL = 60

PRIMARY_CONTRASTS: dict[str, str] = {
    "AG": "feature clamp/ablate effect on dead-follow and stale following vs clean",
    "G1": "frozen-attention share of LIVE→DEAD patch effect (ii vs i)",
    "G2": "status/provenance transfer effect vs norm-matched random",
    "R1": "slope of dead-follow (and twin apply) in k competing writes",
    "L1": "direction of restoration under DPO↔RLVR / SFT↔DPO assignment and fetch-head patches",
    "W1": "cosine(delta_DPO, delta_RLVR) and overlap of sparse update with L1 fetch heads",
}


@dataclass(frozen=True)
class Cell:
    """One runnable experimental cell (printed by --dry-run)."""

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
                f"A30: {self.hours_a30:.2f} h → Rs {self.hours_a30 * A30_RUPEES_PER_HOUR:.0f} "
                f"+18% GST = Rs {self.rupees_a30_gst:.0f} (Rs {A30_RUPEES_PER_HOUR}/h)"
            ),
            (
                f"A100: {self.hours_a100:.2f} h → Rs {self.hours_a100 * A100_RUPEES_PER_HOUR:.0f} "
                f"+18% GST = Rs {self.rupees_a100_gst:.0f} (Rs {A100_RUPEES_PER_HOUR}/h)"
            ),
        ]
        out.extend(self.notes)
        return out


def cost_from_forwards(
    forwards: int,
    *,
    sec_per_forward_a100: float = 0.35,
    a30_slowdown: float = 1.8,
    setup_hours: float = 0.25,
    disk_gb: float = 0.0,
    notes: Sequence[str] | None = None,
) -> CostEstimate:
    hours_a100 = setup_hours + forwards * sec_per_forward_a100 / 3600.0
    hours_a30 = setup_hours + forwards * sec_per_forward_a100 * a30_slowdown / 3600.0
    return CostEstimate(
        hours_a30=hours_a30,
        hours_a100=hours_a100,
        rupees_a30_gst=hours_a30 * A30_RUPEES_PER_HOUR * (1.0 + GST),
        rupees_a100_gst=hours_a100 * A100_RUPEES_PER_HOUR * (1.0 + GST),
        forwards=int(forwards),
        disk_gb=float(disk_gb),
        notes=list(notes or ()),
    )


def have_sums(out: Path) -> bool:
    return (Path(out) / SUMS_NAME).is_file()


def write_sums(out: Path) -> Path:
    """SHA256SUMS over every file under ``out`` (sha256sum -c format)."""
    root = Path(out)
    lines = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != SUMS_NAME:
            lines.append(f"{sha256_file(p)}  {p.relative_to(root).as_posix()}")
    path = root / SUMS_NAME
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def sanity_gate(
    clean: float,
    noop: float,
    *,
    tolerance: float = SANITY_TOLERANCE,
    label: str = "metric",
) -> None:
    """Abort when alpha=0 / no-op fails to reproduce the clean metric within tolerance."""
    if abs(float(noop) - float(clean)) > float(tolerance):
        raise RuntimeError(
            f"sanity gate failed for {label}: clean={clean!r} noop={noop!r} "
            f"tol={tolerance} (S1 lacked this; aborting step)"
        )


def sanity_gate_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    clean_key: str = "clean",
    noop_key: str = "noop",
    tolerance: float = SANITY_TOLERANCE,
) -> dict[str, Any]:
    """Check every row; return a summary. Raises on the first failure."""
    checked = 0
    for row in rows:
        if clean_key not in row or noop_key not in row:
            continue
        sanity_gate(float(row[clean_key]), float(row[noop_key]), tolerance=tolerance, label=str(row.get("item_id", "?")))
        checked += 1
    return {"n_checked": checked, "tolerance": tolerance, "ok": True}


def parse_head_specs(specs: Sequence[str] | Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Parse ``L23H5`` / ``23:5`` / ``(23, 5)`` into ``(layer, head)``."""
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
    """Five layer-matched random six-head sets (same layers, different heads)."""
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


def echo_cells(cells: Sequence[Cell], echo=print) -> None:
    echo(f"{len(cells)} cells:")
    for cell in cells:
        echo(cell.line())


def frozen_attention_share(effect_full: float, effect_frozen: float) -> float:
    """Fraction of the patch effect that survives when attention is frozen to DEAD.

    Primary G1(ii) contrast: high share → residual gate acts mostly via attention routing.
    """
    denom = abs(float(effect_full))
    if denom < 1e-12:
        return float("nan")
    return float(effect_frozen) / float(effect_full)


def slope_in_k(ks: Sequence[int], rates: Sequence[float]) -> float:
    """Ordinary least-squares slope of ``rates`` vs ``ks`` (R1 primary contrast)."""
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


def finish_step(out: Path, manifest_path: Path, *, gpu_seconds: float = 0.0, rupees_per_hour: float = A100_RUPEES_PER_HOUR) -> None:
    from rc.common.manifest import finish_manifest

    finish_manifest(manifest_path, gpu_seconds=gpu_seconds, rupees_per_gpu_hour=rupees_per_hour)
    write_sums(out)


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
