"""Log one forward pass per item: activations at given token positions, fp16, zstd, plus an index.

``log_pass`` runs the model once on an item's token ids and writes ``<out_dir>/<item_id>.npz.zst``
holding these arrays (L = layers, P = positions, A = attention query positions, T = tokens, H = heads):
  ids [T] int32, positions [P] int32, attn_positions [A] int32,
  embed [P, d]          residual stream before layer 0 (token embeddings),
  resid [L, P, d]       residual stream after each layer (same index as hooks.patch_resid),
  attn  [L, P, d]       attention output of each layer,
  mlp   [L, P, d]       MLP output of each layer,
  attn_rows [L, H, A, T] attention probabilities from each query position.
Activations are cast to float16; a value that overflows float16 is an error. Item files are created
exclusively (never overwritten) and must stay under ``MAX_ITEM_BYTES``. ``index.parquet`` in the same
directory has one row per item and is rewritten atomically after each item.

Must not import torch at module top level; must never import rc.grading.
"""
from __future__ import annotations

import hashlib
import io
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rc.run import hooks

MAX_ITEM_BYTES = 8_000_000
DEFAULT_ATTN_POSITION_KEYS = ("pos_read", "pos_pre_answer")
ZSTD_LEVEL = 10
INDEX_NAME = "index.parquet"
SUFFIX = ".npz.zst"
ITEM_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def item_path(out_dir: str | Path, item_id: str) -> Path:
    if not ITEM_ID_RE.match(item_id):
        raise ValueError(f"item_id {item_id!r} must match {ITEM_ID_RE.pattern}")
    return Path(out_dir) / f"{item_id}{SUFFIX}"


def _fp16(t, name: str):
    import numpy as np
    import torch

    a = t.to(torch.float16).numpy()
    if not np.isfinite(a).all():
        raise OverflowError(f"{name}: values overflow float16")
    return a


def resolve_positions(
    positions: Sequence[int] | Mapping[str, int],
    attn_positions: Sequence[int] | None = None,
    pos_read: int | None = None,
    pos_pre_answer: int | None = None,
) -> tuple[list[int], list[int]]:
    """Resolve captured activation positions and attention query positions (default: pos_read, pos_pre_answer)."""
    if isinstance(positions, Mapping):
        pos_list = [int(v) for v in positions.values()]
        if attn_positions is None:
            if pos_read is not None or pos_pre_answer is not None:
                attn_list = [int(p) for p in (pos_read, pos_pre_answer) if p is not None]
            elif any(k in positions for k in DEFAULT_ATTN_POSITION_KEYS):
                attn_list = [int(positions[k]) for k in DEFAULT_ATTN_POSITION_KEYS if k in positions]
            else:
                attn_list = pos_list[-2:]
        else:
            attn_list = [int(p) for p in attn_positions]
        return pos_list, attn_list

    pos_list = [int(p) for p in positions]
    if attn_positions is not None:
        attn_list = [int(p) for p in attn_positions]
    elif pos_read is not None or pos_pre_answer is not None:
        attn_list = [int(p) for p in (pos_read, pos_pre_answer) if p is not None]
    else:
        # Keep only the final two positions (pos_read and pos_pre_answer) when a wider sequence is logged.
        attn_list = pos_list[-2:]
    return pos_list, attn_list


def capture_pass(
    loaded,
    ids: Sequence[int],
    positions: Sequence[int] | Mapping[str, int],
    attn_positions: Sequence[int] | None = None,
    *,
    pos_read: int | None = None,
    pos_pre_answer: int | None = None,
) -> dict:
    """Run one forward pass and return the cache arrays as numpy (float16 activations)."""
    import numpy as np
    import torch

    pos_list, attn_list = resolve_positions(positions, attn_positions, pos_read, pos_pre_answer)
    layers = list(range(loaded.n_layers))
    store: dict = {}
    with torch.no_grad(), hooks.capture(loaded, "resid", [-1, *layers], store, pos_list), \
            hooks.capture(loaded, "attn", layers, store, pos_list), \
            hooks.capture(loaded, "mlp", layers, store, pos_list), \
            hooks.capture_attn_rows(loaded, layers, store, attn_list):
        loaded.model(input_ids=torch.tensor([list(ids)], device=loaded.device))

    def stack(site):
        return _fp16(torch.stack([store[(site, L)][0] for L in layers]), site)

    return {
        "ids": np.asarray(ids, dtype=np.int32),
        "positions": np.asarray(pos_list, dtype=np.int32),
        "attn_positions": np.asarray(attn_list, dtype=np.int32),
        "embed": _fp16(store[("resid", -1)][0], "embed"),
        "resid": stack("resid"),
        "attn": stack("attn"),
        "mlp": stack("mlp"),
        "attn_rows": stack("attn_rows"),
    }


def encode_arrays(arrays: dict) -> bytes:
    """npz (uncompressed) bytes of ``arrays``, then zstd."""
    import numpy as np
    import zstandard

    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return zstandard.ZstdCompressor(level=ZSTD_LEVEL).compress(buf.getvalue())


def decode_arrays(blob: bytes) -> dict:
    import numpy as np
    import zstandard

    raw = zstandard.ZstdDecompressor().decompress(blob)
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def read_index(out_dir: str | Path):
    """The index as a pandas DataFrame (empty if none written yet)."""
    import pandas as pd

    p = Path(out_dir) / INDEX_NAME
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def _upsert_index(out_dir: Path, row: dict[str, Any]) -> None:
    import pandas as pd

    df = read_index(out_dir)
    if len(df) and (df["item_id"] == row["item_id"]).any():
        raise FileExistsError(f"{row['item_id']} already in {INDEX_NAME}")
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    tmp = out_dir / f".{INDEX_NAME}.tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, out_dir / INDEX_NAME)


def log_pass(
    loaded,
    ids: Sequence[int],
    positions: Sequence[int] | Mapping[str, int],
    out_dir: str | Path,
    item_id: str,
    attn_positions: Sequence[int] | None = None,
    max_bytes: int = MAX_ITEM_BYTES,
    *,
    pos_read: int | None = None,
    pos_pre_answer: int | None = None,
) -> dict[str, Any]:
    """Cache one pass over ``ids`` for ``item_id`` and add it to the index; returns the index row.

    ``positions`` select residual, attention-output and MLP-output tokens; ``attn_positions``
    (default: ``pos_read`` and ``pos_pre_answer``, or the final two entries of ``positions``)
    select attention query rows. Raises if the compressed file would exceed ``max_bytes``."""
    out = Path(out_dir)
    path = item_path(out, item_id)
    pos_list, attn_list = resolve_positions(positions, attn_positions, pos_read, pos_pre_answer)
    arrays = capture_pass(loaded, ids, pos_list, attn_list)
    blob = encode_arrays(arrays)
    if len(blob) > max_bytes:
        raise ValueError(f"{item_id}: cache file {len(blob)} bytes exceeds the {max_bytes} byte budget")
    out.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as f:
        f.write(blob)
    row = {
        "item_id": item_id,
        "file": path.name,
        "sha256": hashlib.sha256(blob).hexdigest(),
        "n_bytes": len(blob),
        "n_tokens": len(ids),
        "positions": pos_list,
        "attn_positions": attn_list,
        "n_layers": loaded.n_layers,
        "d_model": loaded.d_model,
        "n_heads": loaded.n_heads,
        "dtype": "float16",
        "hf_id": loaded.cfg.hf_id,
        "revision": loaded.cfg.revision,
    }
    _upsert_index(out, row)
    return row


def load_item(out_dir: str | Path, item_id: str) -> dict:
    """Read one item's cache arrays back as numpy."""
    return decode_arrays(item_path(out_dir, item_id).read_bytes())
