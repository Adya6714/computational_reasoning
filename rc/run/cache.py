"""Log one forward pass per item: activations at given token positions, fp16, zstd, plus an index.

``log_pass`` runs the model once on an item's token ids and writes ``<out_dir>/<item_id>.npz.zst``
holding these arrays (L = layers, P = positions, A = attention / mlp-neuron query positions, T = tokens,
H = heads, M = MLP width):
  ids [T] int32, positions [P] int32, attn_positions [A] int32, mlp_act_positions [A] int32,
  embed [P, d]          residual stream before layer 0 (token embeddings),
  resid [L, P, d]       residual stream after each layer (same index as hooks.patch_resid),
  attn  [L, P, d]       attention output of each layer,
  mlp   [L, P, d]       MLP output of each layer,
  mlp_act [L, A, M]     MLP post-activation neurons at ``mlp_act_positions`` (default: pos_read, pos_pre_answer),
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
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

from rc.run import hooks

MAX_ITEM_BYTES = 8_000_000
DEFAULT_ATTN_POSITION_KEYS = ("pos_read", "pos_pre_answer")
DEFAULT_MLP_ACT_POSITION_KEYS = ("pos_read", "pos_pre_answer")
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


def _mlp_down(loaded, layer: int):
    """Down-projection whose input is the post-activation MLP neuron vector."""
    mlp = loaded.mlp(layer)
    for name in ("down_proj", "dense_4h_to_h"):
        if hasattr(mlp, name):
            return getattr(mlp, name)
    raise AttributeError(f"no MLP down-projection on {type(mlp).__name__}")


def mlp_width(loaded) -> int:
    """Width of the post-activation MLP neuron basis."""
    return int(_mlp_down(loaded, 0).in_features)


@contextmanager
def _capture_mlp_act(loaded, layers: Sequence[int], store: dict, positions: Sequence[int]):
    """Record post-activation MLP neurons into ``store[("mlp_act", L)]`` as [B, P, d_mlp]."""

    def recorder(L):
        def hook(mod, inp):
            h = inp[0] if isinstance(inp, tuple) else inp
            pos = [int(p) for p in positions]
            T = h.shape[1]
            if not pos or max(pos) >= T or min(pos) < -T:
                raise IndexError(f"mlp_act positions {pos} do not fit a sequence of length {T}")
            store[("mlp_act", L)] = h[:, pos].detach().to("cpu", copy=True)

        return hook

    with ExitStack() as stack:
        for L in layers:
            handle = _mlp_down(loaded, L).register_forward_pre_hook(recorder(L))
            stack.callback(handle.remove)
        yield store


def resolve_positions(
    positions: Sequence[int] | Mapping[str, int],
    attn_positions: Sequence[int] | None = None,
    pos_read: int | None = None,
    pos_pre_answer: int | None = None,
    mlp_act_positions: Sequence[int] | None = None,
) -> tuple[list[int], list[int], list[int]]:
    """Resolve residual positions, attention query positions, and MLP-neuron positions.

    Attention and MLP-neuron defaults are ``pos_read`` and ``pos_pre_answer`` when those names
    (or kwargs) are available; otherwise the final two residual positions.
    """
    if isinstance(positions, Mapping):
        pos_list = [int(v) for v in positions.values()]
        named = {str(k): int(v) for k, v in positions.items()}
        if attn_positions is None:
            if pos_read is not None or pos_pre_answer is not None:
                attn_list = [int(p) for p in (pos_read, pos_pre_answer) if p is not None]
            elif any(k in named for k in DEFAULT_ATTN_POSITION_KEYS):
                attn_list = [named[k] for k in DEFAULT_ATTN_POSITION_KEYS if k in named]
            else:
                attn_list = pos_list[-2:]
        else:
            attn_list = [int(p) for p in attn_positions]
        if mlp_act_positions is None:
            if pos_read is not None or pos_pre_answer is not None:
                mlp_list = [int(p) for p in (pos_read, pos_pre_answer) if p is not None]
            elif any(k in named for k in DEFAULT_MLP_ACT_POSITION_KEYS):
                mlp_list = [named[k] for k in DEFAULT_MLP_ACT_POSITION_KEYS if k in named]
            else:
                mlp_list = list(attn_list)
        else:
            mlp_list = [int(p) for p in mlp_act_positions]
        return pos_list, attn_list, mlp_list

    pos_list = [int(p) for p in positions]
    if attn_positions is not None:
        attn_list = [int(p) for p in attn_positions]
    elif pos_read is not None or pos_pre_answer is not None:
        attn_list = [int(p) for p in (pos_read, pos_pre_answer) if p is not None]
    else:
        # Keep only the final two positions (pos_read and pos_pre_answer) when a wider sequence is logged.
        attn_list = pos_list[-2:]
    if mlp_act_positions is not None:
        mlp_list = [int(p) for p in mlp_act_positions]
    elif pos_read is not None or pos_pre_answer is not None:
        mlp_list = [int(p) for p in (pos_read, pos_pre_answer) if p is not None]
    else:
        mlp_list = list(attn_list)
    return pos_list, attn_list, mlp_list


def capture_pass(
    loaded,
    ids: Sequence[int],
    positions: Sequence[int] | Mapping[str, int],
    attn_positions: Sequence[int] | None = None,
    *,
    pos_read: int | None = None,
    pos_pre_answer: int | None = None,
    mlp_act_positions: Sequence[int] | None = None,
) -> dict:
    """Run one forward pass and return the cache arrays as numpy (float16 activations)."""
    import numpy as np
    import torch

    pos_list, attn_list, mlp_list = resolve_positions(
        positions, attn_positions, pos_read, pos_pre_answer, mlp_act_positions,
    )
    layers = list(range(loaded.n_layers))
    store: dict = {}
    with torch.no_grad(), hooks.capture(loaded, "resid", [-1, *layers], store, pos_list), \
            hooks.capture(loaded, "attn", layers, store, pos_list), \
            hooks.capture(loaded, "mlp", layers, store, pos_list), \
            hooks.capture_attn_rows(loaded, layers, store, attn_list), \
            _capture_mlp_act(loaded, layers, store, mlp_list):
        loaded.model(input_ids=torch.tensor([list(ids)], device=loaded.device))

    def stack(site):
        return _fp16(torch.stack([store[(site, L)][0] for L in layers]), site)

    return {
        "ids": np.asarray(ids, dtype=np.int32),
        "positions": np.asarray(pos_list, dtype=np.int32),
        "attn_positions": np.asarray(attn_list, dtype=np.int32),
        "mlp_act_positions": np.asarray(mlp_list, dtype=np.int32),
        "embed": _fp16(store[("resid", -1)][0], "embed"),
        "resid": stack("resid"),
        "attn": stack("attn"),
        "mlp": stack("mlp"),
        "mlp_act": stack("mlp_act"),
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


def measured_item_bytes(arrays: Mapping[str, Any]) -> int:
    """Compressed byte size of one item's arrays (same encoding as ``log_pass``)."""
    return len(encode_arrays(dict(arrays)))


def print_measured_size(arrays: Mapping[str, Any], *, label: str = "item", budget: int = MAX_ITEM_BYTES) -> int:
    """Print and return the measured compressed size; does not change any metric."""
    n = measured_item_bytes(arrays)
    print(f"log_pass measured size: {label} {n} bytes ({n / 1e6:.3f} MB), budget {budget} bytes")
    return n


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
    mlp_act_positions: Sequence[int] | None = None,
    print_size: bool = False,
) -> dict[str, Any]:
    """Cache one pass over ``ids`` for ``item_id`` and add it to the index; returns the index row.

    ``positions`` select residual, attention-output and MLP-output tokens; ``attn_positions``
    (default: ``pos_read`` and ``pos_pre_answer``, or the final two entries of ``positions``)
    select attention query rows. ``mlp_act_positions`` (same default) select post-activation MLP
    neurons. Raises if the compressed file would exceed ``max_bytes``."""
    out = Path(out_dir)
    path = item_path(out, item_id)
    pos_list, attn_list, mlp_list = resolve_positions(
        positions, attn_positions, pos_read, pos_pre_answer, mlp_act_positions,
    )
    arrays = capture_pass(
        loaded, ids, pos_list, attn_list, mlp_act_positions=mlp_list,
    )
    blob = encode_arrays(arrays)
    if print_size:
        print_measured_size(arrays, label=item_id, budget=max_bytes)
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
        "mlp_act_positions": mlp_list,
        "n_layers": loaded.n_layers,
        "d_model": loaded.d_model,
        "d_mlp": mlp_width(loaded),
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
