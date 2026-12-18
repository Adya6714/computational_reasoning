"""``rc gate freeze``: record a PI-signed freeze of files in prereg/ledger.jsonl, commit it and tag it.

A freeze refuses to run on a dirty working tree. It hashes every named file (folders are expanded to
the files inside them), appends one ``freeze`` line to the ledger with those sha256s and the commit
they were hashed at, commits the ledger alone and creates the annotated tag ``freeze-<name>``.
Nothing is pushed.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Annotated, Any

import typer

from rc.analysis.sealed import LEDGER, TAG_PREFIX, append_ledger, find_freeze, list_files, tag_exists, utc_now
from rc.common.hashing import sha256_file
from rc.common.manifest import ROOT, git_commit, git_dirty

app = typer.Typer(no_args_is_help=True)

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class FreezeError(RuntimeError):
    """Raised when a freeze is refused."""


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout


def collect_files(files: list[Path], root: Path) -> dict[str, str]:
    """Map repo-relative posix paths to sha256 for every named file and every file inside named folders."""
    root = root.resolve()
    ledger = (root / LEDGER).resolve()
    out: dict[str, str] = {}
    for given in files:
        path = Path(given).resolve()
        if not path.exists():
            raise FreezeError(f"no such file or folder: {given}")
        try:
            path.relative_to(root)
        except ValueError:
            raise FreezeError(f"{given} is outside the repository") from None
        members = list_files(path) if path.is_dir() else [path]
        if path.is_dir() and not members:
            raise FreezeError(f"folder is empty: {given}")
        for member in members:
            if member.resolve() == ledger:
                raise FreezeError(f"{LEDGER} cannot be frozen: every freeze appends to it")
            out[member.resolve().relative_to(root).as_posix()] = sha256_file(member)
    return dict(sorted(out.items()))


def freeze(name: str, files: list[Path], signed_by: str, root: Path = ROOT) -> dict[str, Any]:
    """Run the freeze and return the ledger entry plus the freeze commit. Raises FreezeError on refusal."""
    root = Path(root)
    if not NAME_RE.match(name):
        raise FreezeError(f"invalid freeze name {name!r}: use letters, digits, '.', '_' or '-'")
    if not signed_by.strip():
        raise FreezeError("--signed-by is required")
    if not files:
        raise FreezeError("no files given")
    if git_dirty(root):
        raise FreezeError("working tree is dirty: commit or stash before freezing")
    tag = TAG_PREFIX + name
    if tag_exists(tag, root):
        raise FreezeError(f"tag {tag} already exists")
    if find_freeze(name, root) is not None:
        raise FreezeError(f"freeze {name!r} is already in {LEDGER}")

    hashes = collect_files(files, root)
    entry = {
        "event": "freeze",
        "name": name,
        "signed_by": signed_by.strip(),
        "utc": utc_now(),
        "commit": git_commit(root),
        "files": hashes,
    }
    ledger = root / LEDGER
    before = ledger.read_bytes() if ledger.is_file() else None
    append_ledger(entry, root)
    try:
        _git(root, "add", "--", LEDGER.as_posix())
        _git(root, "commit", "-m", f"freeze {name} (signed by {entry['signed_by']})", "--", LEDGER.as_posix())
    except subprocess.CalledProcessError as e:
        if before is None:
            ledger.unlink()
        else:
            ledger.write_bytes(before)
        _git(root, "reset", "-q", "--", LEDGER.as_posix())
        raise FreezeError(f"git commit failed, ledger restored: {e.stderr.strip()}") from e
    _git(root, "tag", "-a", tag, "-m", f"freeze {name}, signed by {entry['signed_by']}")
    return {**entry, "freeze_commit": git_commit(root), "tag": tag}


@app.command("freeze")
def freeze_cmd(
    name: Annotated[str, typer.Option("--name", help="Freeze name; the tag is freeze-<name>.")],
    signed_by: Annotated[str, typer.Option("--signed-by", help="Who signs the freeze (the PI).")],
    files: Annotated[list[Path], typer.Option("--files", help="Files or folders to freeze.")] = [],
    more_files: Annotated[list[Path] | None, typer.Argument(help="More files, so --files a b c works.")] = None,
    root: Annotated[Path, typer.Option("--root", hidden=True)] = ROOT,
) -> None:
    """Freeze files: refuse if the tree is dirty, append a ledger line, commit it, tag freeze-<name>."""
    try:
        result = freeze(name, [*files, *(more_files or [])], signed_by, root)
    except FreezeError as e:
        typer.echo(f"refused: {e}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(f"froze {len(result['files'])} files as {result['tag']} at {result['freeze_commit']}")
    for rel, digest in result["files"].items():
        typer.echo(f"  {digest}  {rel}")
