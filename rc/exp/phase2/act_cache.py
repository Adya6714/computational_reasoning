"""Compact reusable activation cache for Phase 2 (hashes, revision, resume).

Wraps selected-site residual capture without forcing full multi-GB dumps.
Must not import torch at module top level.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from rc.common.hashing import sha256_file

INDEX_NAME = "phase2_cache_index.jsonl"
META_NAME = "phase2_cache_meta.json"
ARRAY_SUFFIX = ".npz.zst"


@dataclass
class CacheKey:
    item_id: str
    checkpoint: str
    revision: str
    site_keys: tuple[str, ...]
    layers: tuple[int, ...]
    prompt_sha256: str

    def digest(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass
class CacheEntry:
    key: CacheKey
    path: str
    sha256: str
    n_bytes: int
    d_model: int
    n_layers_stored: int
    positions: dict[str, int] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)


def _encode(arrays: Mapping[str, Any]) -> bytes:
    import io

    import numpy as np
    import zstandard

    buf = io.BytesIO()
    np.savez(buf, **{k: arrays[k] for k in arrays})
    return zstandard.ZstdCompressor(level=10).compress(buf.getvalue())


def _decode(blob: bytes) -> dict[str, Any]:
    import io

    import numpy as np
    import zstandard

    raw = zstandard.ZstdDecompressor().decompress(blob)
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


class ActivationCache:
    """Append-only cache with resume via key digest."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._index_path = self.root / INDEX_NAME
        self._known = self._load_index()

    def _load_index(self) -> dict[str, CacheEntry]:
        out: dict[str, CacheEntry] = {}
        if not self._index_path.is_file():
            return out
        for line in self._index_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = CacheKey(**row["key"])
            out[key.digest()] = CacheEntry(
                key=key,
                path=row["path"],
                sha256=row["sha256"],
                n_bytes=int(row["n_bytes"]),
                d_model=int(row["d_model"]),
                n_layers_stored=int(row["n_layers_stored"]),
                positions=dict(row.get("positions") or {}),
                extra=dict(row.get("extra") or {}),
            )
        return out

    def has(self, key: CacheKey) -> bool:
        dig = key.digest()
        if dig not in self._known:
            return False
        entry = self._known[dig]
        path = self.root / entry.path
        return path.is_file() and sha256_file(path) == entry.sha256

    def write_meta(self, meta: Mapping[str, Any]) -> Path:
        path = self.root / META_NAME
        tmp = self.root / f".{META_NAME}.tmp"
        tmp.write_text(json.dumps(dict(meta), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        return path

    def store(
        self,
        key: CacheKey,
        arrays: Mapping[str, Any],
        *,
        positions: Mapping[str, int] | None = None,
        extra: Mapping[str, Any] | None = None,
        d_model: int,
    ) -> CacheEntry:
        dig = key.digest()
        if self.has(key):
            return self._known[dig]
        rel = f"{key.checkpoint}_{key.item_id}_{dig}{ARRAY_SUFFIX}"
        path = self.root / rel
        blob = _encode(arrays)
        digest = hashlib.sha256(blob).hexdigest()
        with open(path, "xb") as f:
            f.write(blob)
        entry = CacheEntry(
            key=key,
            path=rel,
            sha256=digest,
            n_bytes=len(blob),
            d_model=d_model,
            n_layers_stored=int(arrays["resid"].shape[0]) if "resid" in arrays else 0,
            positions=dict(positions or {}),
            extra=dict(extra or {}),
        )
        with self._index_path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "key": asdict(key),
                        "path": entry.path,
                        "sha256": entry.sha256,
                        "n_bytes": entry.n_bytes,
                        "d_model": entry.d_model,
                        "n_layers_stored": entry.n_layers_stored,
                        "positions": entry.positions,
                        "extra": entry.extra,
                        "digest": dig,
                    },
                    sort_keys=True,
                    default=str,
                )
                + "\n"
            )
        self._known[dig] = entry
        return entry

    def load(self, key: CacheKey) -> dict[str, Any]:
        if not self.has(key):
            raise FileNotFoundError(f"cache miss: {key.digest()}")
        entry = self._known[key.digest()]
        return _decode((self.root / entry.path).read_bytes())

    def estimate_bytes(self) -> int:
        return sum(e.n_bytes for e in self._known.values())


def capture_selected_resid(
    loaded,
    ids: Sequence[int],
    positions: Mapping[str, int],
    layers: Sequence[int],
) -> dict[str, Any]:
    """One forward: residual at selected layers and named positions only."""
    import numpy as np
    import torch

    from rc.run import hooks

    pos_keys = list(positions.keys())
    pos_list = [int(positions[k]) for k in pos_keys]
    layer_list = [int(L) for L in layers]
    store: dict = {}
    with torch.no_grad(), hooks.capture(loaded, "resid", layer_list, store, pos_list):
        loaded.model(input_ids=torch.tensor([list(ids)], device=loaded.device))
    stacked = torch.stack([store[("resid", L)][0] for L in layer_list])
    arr = stacked.to(torch.float16).cpu().numpy()
    if not np.isfinite(arr).all():
        raise OverflowError("residual capture overflowed float16")
    return {
        "resid": arr,  # [L, P, d]
        "layers": np.asarray(layer_list, dtype=np.int32),
        "position_keys": np.asarray(pos_keys),
        "positions": np.asarray(pos_list, dtype=np.int32),
        "ids": np.asarray(list(ids), dtype=np.int32),
    }
