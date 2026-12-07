"""Content hashing for files, items and splits.

``sha256_file`` is used by the run manifest now. Content hashes for generated items and split
membership: Step TBD will implement this.
"""
from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
