"""Guarded access to the sealed test split, and the helpers that read and append prereg/ledger.jsonl.

``open_test(freeze_name)`` is the only sanctioned way to read store/test_sealed. It refuses unless
the ledger holds a freeze with that name, the git tag ``freeze-<name>`` exists, every file recorded
in the freeze still has its recorded sha256, and every file under store/test_sealed is covered by
the freeze. On success it appends a ``sealed_access`` line to the ledger and returns the file paths.

No other file in the repository may contain the sealed folder name; a test enforces this.
"""
from __future__ import annotations

import getpass
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rc.common.hashing import sha256_file
from rc.common.manifest import ROOT, git_commit

LEDGER = Path("prereg") / "ledger.jsonl"
SEALED_DIR = Path("store") / "test_sealed"
TAG_PREFIX = "freeze-"


class SealedAccessError(RuntimeError):
    """Raised when the sealed split may not be opened."""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ledger_path(root: Path = ROOT) -> Path:
    return Path(root) / LEDGER


def read_ledger(root: Path = ROOT) -> list[dict[str, Any]]:
    """Return every ledger entry in file order. A missing ledger reads as empty."""
    path = ledger_path(root)
    if not path.is_file():
        return []
    entries = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{n} is not valid JSON") from e
    return entries


def append_ledger(entry: dict[str, Any], root: Path = ROOT) -> dict[str, Any]:
    """Append one entry as a single JSON line. Existing lines are never rewritten."""
    path = ledger_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    prefix = ""
    if path.is_file() and path.stat().st_size:
        with open(path, "rb") as f:
            f.seek(-1, 2)
            if f.read(1) != b"\n":
                prefix = "\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(prefix + json.dumps(entry, sort_keys=True, separators=(",", ":")) + "\n")
    return entry


def find_freeze(name: str, root: Path = ROOT) -> dict[str, Any] | None:
    """Return the freeze entry with this name, or None."""
    for entry in read_ledger(root):
        if entry.get("event") == "freeze" and entry.get("name") == name:
            return entry
    return None


def tag_exists(tag: str, root: Path = ROOT) -> bool:
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "-q", "--verify", f"refs/tags/{tag}"],
        capture_output=True, text=True,
    )
    return result.returncode == 0


def list_files(directory: Path) -> list[Path]:
    """All files under a directory, sorted, skipping hidden files and folders (for example .DS_Store)."""
    out = []
    for p in sorted(directory.rglob("*")):
        rel = p.relative_to(directory)
        if p.is_file() and not any(part.startswith(".") for part in rel.parts):
            out.append(p)
    return out


def open_test(freeze_name: str, *, purpose: str = "", root: Path = ROOT) -> list[Path]:
    """Verify the freeze, log the access in the ledger and return the sealed file paths (sorted)."""
    root = Path(root)
    entry = find_freeze(freeze_name, root)
    if entry is None:
        raise SealedAccessError(f"no freeze named {freeze_name!r} in {LEDGER}")
    if not tag_exists(TAG_PREFIX + freeze_name, root):
        raise SealedAccessError(f"git tag {TAG_PREFIX}{freeze_name} not found")

    frozen: dict[str, str] = entry.get("files") or {}
    for rel, expected in sorted(frozen.items()):
        path = root / rel
        if not path.is_file():
            raise SealedAccessError(f"frozen file missing: {rel}")
        if sha256_file(path) != expected:
            raise SealedAccessError(f"sha256 mismatch for {rel}: file changed since freeze {freeze_name!r}")

    sealed_root = root / SEALED_DIR
    if not sealed_root.is_dir():
        raise SealedAccessError(f"{SEALED_DIR} does not exist")
    present = list_files(sealed_root)
    if not present:
        raise SealedAccessError(f"{SEALED_DIR} is empty")
    unfrozen = [p.relative_to(root).as_posix() for p in present if p.relative_to(root).as_posix() not in frozen]
    if unfrozen:
        raise SealedAccessError(f"files not covered by freeze {freeze_name!r}: {', '.join(unfrozen)}")

    append_ledger(
        {
            "event": "sealed_access",
            "freeze": freeze_name,
            "utc": utc_now(),
            "commit": git_commit(root),
            "user": getpass.getuser(),
            "purpose": purpose,
            "n_files": len(present),
        },
        root,
    )
    return present


def write_sealed(name: str, data: bytes, *, root: Path = ROOT) -> Path:
    """Create one file under the sealed folder and append its sha256 to the ledger (a ``sealed_write`` line).

    Generation code never names the sealed folder; it calls this. An existing file is never overwritten.
    """
    if "/" in name or name.startswith("."):
        raise ValueError("sealed file names are plain file names")
    root = Path(root)
    path = root / SEALED_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "xb") as f:
        f.write(data)
    if path.exists():
        tmp.unlink()
        raise FileExistsError(f"{path} already exists; sealed files are written once")
    tmp.rename(path)
    append_ledger(
        {
            "event": "sealed_write",
            "file": path.relative_to(root).as_posix(),
            "sha256": sha256_file(path),
            "bytes": len(data),
            "utc": utc_now(),
            "commit": git_commit(root),
        },
        root,
    )
    return path
