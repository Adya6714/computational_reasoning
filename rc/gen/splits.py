"""Family splits, value partitions, leakage checks and split-aware writing (runbook S2.6).

A family is ``template_id`` + skeleton (distractors, alias hops, via_call, plus alias/consumer) + name slot, see
``rc.gen.schema.family_key`` (PI decision D1). Its split is ``sha256(family_id) mod 100``: 0 to 42 train, 43 to 70
dev, 71 to 99 test. The split is decided before any item exists, and everything else follows from it:

- names come from the split's own pool, so name pools are disjoint across splits;
- (start, inc) pairs come from the split's own value partition (``value_bucket``), so no value hash appears in two
  splits;
- test files go through ``rc.analysis.sealed.write_sealed``: they land in the sealed store and their sha256 is
  appended to ``prereg/ledger.jsonl`` at generation time. This module never names the sealed folder.

``check_leakage`` is the audit: it returns every violation of those rules in a set of items.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import random
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import zstandard

from rc.gen.factors import sample_family_spec
from rc.gen.names import name_pool
from rc.gen.schema import FactorCell, FamilySpec, family_id_of

SPLITS = ("train", "dev", "test")
# Half-open bucket ranges over 0..99.
BOUNDS: dict[str, tuple[int, int]] = {"train": (0, 43), "dev": (43, 71), "test": (71, 100)}


def _bucket(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16) % 100


def bucket(family_id: str) -> int:
    """``sha256(family_id) mod 100``."""
    return _bucket(family_id)


def split_of_bucket(b: int) -> str:
    for name, (lo, hi) in BOUNDS.items():
        if lo <= b < hi:
            return name
    raise ValueError(f"bucket {b} outside 0..99")


def split_of_family(family_id: str) -> str:
    return split_of_bucket(bucket(family_id))


def value_bucket(start: int, inc: int) -> int:
    """Hash bucket of one (start, inc) pair; the pair may only appear in the split that owns the bucket."""
    return _bucket(f"values:{start}:{inc}")


def split_of_values(start: int, inc: int) -> str:
    return split_of_bucket(value_bucket(start, inc))


def value_ok_for(split: str) -> Callable[[int, int], bool]:
    lo, hi = BOUNDS[split]
    return lambda start, inc: lo <= value_bucket(start, inc) < hi


def sample_families(
    split: str, n: int, rng: random.Random, cfg: dict[str, Any], family: str | None = None, max_draws: int = 100_000
) -> list[FamilySpec]:
    """Draw ``n`` distinct families whose id hashes into ``split``. ``family`` restricts to R1, R2 or R3."""
    chosen: dict[str, FamilySpec] = {}
    families = [family] if family else list(cfg["families"])
    draws = 0
    while len(chosen) < n:
        draws += 1
        if draws > max_draws:
            raise RuntimeError(f"found only {len(chosen)} of {n} families for split {split!r}")
        fam = rng.choice(families)
        spec = sample_family_spec(rng, cfg, split, fam)
        fid = spec.family_id
        if split_of_family(fid) == split:
            chosen.setdefault(fid, spec)
    return list(chosen.values())


def spec_family(spec: FamilySpec) -> str:
    """Family letter-number (R1, R2, R3) of a spec."""
    return spec.template_id.split(".")[0]


# ---- leakage audit -------------------------------------------------------------------------------------------


def check_leakage(cells_by_split: Mapping[str, Iterable[FactorCell]]) -> list[str]:
    """Every way a set of cells breaks the split rules, as short messages (empty means clean)."""
    problems: list[str] = []
    families: dict[str, set[str]] = {}
    names: dict[str, set[str]] = {}
    values: dict[tuple[int, int], set[str]] = {}
    for split, cells in cells_by_split.items():
        for cell in cells:
            fid = family_id_of(cell)
            families.setdefault(fid, set()).add(split)
            for key in cell.keys:
                names.setdefault(key, set()).add(split)
            values.setdefault((cell.start, cell.inc), set()).add(split)
            if split_of_family(fid) != split:
                problems.append(f"family {fid} hashes to {split_of_family(fid)} but appears in {split}")
            if cell.names_pool != split:
                problems.append(f"cell in {split} uses the {cell.names_pool} name pool")
            # Tier 2 keys are algorithmic (e00, i00, r0), not drawn from the name pools.
            from rc.gen.templates import is_tier2

            if not is_tier2(cell.family) and any(key not in name_pool(split) for key in cell.keys):
                problems.append(f"cell in {split} uses names outside the {split} pool")
            if split_of_values(cell.start, cell.inc) != split:
                problems.append(f"values {(cell.start, cell.inc)} belong to {split_of_values(cell.start, cell.inc)}, found in {split}")
    for fid, where in families.items():
        if len(where) > 1:
            problems.append(f"family {fid} appears in {sorted(where)}")
    for key, where in names.items():
        if len(where) > 1:
            problems.append(f"name {key} appears in {sorted(where)}")
    for pair, where in values.items():
        if len(where) > 1:
            problems.append(f"value pair {pair} appears in {sorted(where)}")
    return sorted(set(problems))


# ---- split-aware writing -------------------------------------------------------------------------------------


def zstd_jsonl(rows: Iterable[Mapping[str, Any]]) -> bytes:
    """JSON lines, one object per row, zstd-compressed."""
    raw = "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in rows)
    return zstandard.ZstdCompressor(level=10).compress(raw.encode("utf-8"))


def read_zstd_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, "rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as reader:
        text = io.TextIOWrapper(reader, encoding="utf-8").read()
    return [json.loads(line) for line in text.splitlines() if line]


def write_atomic(path: Path, data: bytes) -> None:
    """Write via a temporary file in the same folder, then rename. Never overwrites an existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"{path} already exists")
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    tmp.rename(path)


def write_split_file(split: str, out_dir: Path, name: str, data: bytes, root: Path | None = None) -> Path:
    """Write one output file. Test files go to the sealed store (and the ledger); the others to ``out_dir``.

    ``root`` is the repository root that owns the sealed store and ledger (default: this repository).
    """
    if split == "test":
        from rc.analysis.sealed import write_sealed

        return write_sealed(name, data) if root is None else write_sealed(name, data, root=root)
    path = Path(out_dir) / name
    write_atomic(path, data)
    return path
