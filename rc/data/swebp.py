"""SWE-Bench Pro fetch, pinned provenance and question ledger (checklist 1.1 / 1.2).

Merges two earlier implementations:
- swarm data step: ``fetch_dataset`` returns ``(path, sha256)``, ``build_inventory``
  returns ``(rows, df)`` and ``_patch_stats`` feeds the screen (rc/data/screen.py).
- Step 1 ledger: pinned revision provenance, evaluator-only pointers, and
  preservation of screening decisions and licences on regeneration.

Heavy imports (pandas, pyarrow, huggingface_hub) stay inside functions.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
REPO = "ScaleAI/SWE-bench_Pro"
CONFIG = "default"
REVISION = "2d52cb3df914a3fcf80c7f66738b3a88ae37fc50"
SPLIT = "test"
UPSTREAM_SHARD = f"data/{CONFIG}/test-00000-of-00001.parquet"

RAW_DIR = ROOT / "data" / "raw" / "swebp"
LOCAL_PARQUET = RAW_DIR / "test-00000-of-00001.parquet"
MANIFESTS = ROOT / "manifests"
INVENTORY_CSV = MANIFESTS / "inventory.csv"
PROVENANCE_JSON = MANIFESTS / "swebp_provenance.json"
PROVENANCE_MD = RAW_DIR / "PROVENANCE.md"
FETCH_JSON = RAW_DIR / "FETCH.json"

EXPECTED_ROWS = 642

# Judgement and licence fields that regeneration must never erase.
SCREENING_FIELDS = ("screening_status", "split", "question_card_id", "selection_reason")
PRESERVED_FIELDS = (*SCREENING_FIELDS, "licence")

REQUIRED_SOURCE_FIELDS = (
    "instance_id",
    "repo",
    "base_commit",
    "problem_statement",
    "docker_image",
    "fail_to_pass",
    "pass_to_pass",
    "selected_test_files_to_run",
    "patch",
)

LEDGER_FIELDS = (
    "instance_id",
    "repo",
    "language",
    "base_commit",
    "patch_files",
    "patch_lines",
    "problem_chars",
    "dockerhub_tag",
    "licence",
    "n_fail_to_pass",
    "docker_image",
    "hard",
    "version",
    "missing_source_metadata",
    "problem_statement_ptr",
    "fail_to_pass_ptr",
    "pass_to_pass_ptr",
    "selected_test_files_to_run_ptr",
    "reference_patch_ptr",  # evaluator-only; never shown to the model
    "test_patch_ptr",  # evaluator-only
    *SCREENING_FIELDS,
)


def _rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_blank(value: Any) -> bool:
    if value is None:
        return True
    text = str(value).strip()
    return text == "" or text.lower() in {"nan", "none", "<na>"}


def _patch_stats(patch: str):
    files = [l for l in patch.splitlines() if l.startswith("diff --git")]
    lines = [
        l
        for l in patch.splitlines()
        if (l.startswith("+") or l.startswith("-")) and not l.startswith(("+++", "---"))
    ]
    return len(files), len(lines)


def field_pointer(issue_id: str, field: str) -> str:
    """Pointer to one field of one issue in the pinned parquet."""
    return (
        f"{_rel(LOCAL_PARQUET)}#dataset={REPO}&config={CONFIG}&revision={REVISION}"
        f"&split={SPLIT}&issue_id={issue_id}&field={field}"
    )


def _remote_lfs_oid() -> str:
    url = f"https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}/data/{CONFIG}"
    with urllib.request.urlopen(url, timeout=60) as response:
        entries = json.load(response)
    for entry in entries:
        if entry.get("path") == UPSTREAM_SHARD and entry.get("lfs"):
            return entry["lfs"]["oid"]
    raise RuntimeError(f"pinned shard not found at revision: {UPSTREAM_SHARD}")


def verify_pinned_parquet(path: Path = LOCAL_PARQUET, *, check_remote: bool = True) -> dict[str, Any]:
    """Check counts and checksum; optionally bind the bytes to the pinned revision."""
    import pyarrow.parquet as pq

    if not path.is_file():
        raise FileNotFoundError(f"missing dataset: {path}")
    ids = [str(x) for x in pq.read_table(path, columns=["instance_id"]).column(0).to_pylist()]
    blank = sum(1 for i in ids if not i.strip())
    unique = len(set(ids))
    if len(ids) != EXPECTED_ROWS:
        raise RuntimeError(f"row count mismatch: expected {EXPECTED_ROWS}, got {len(ids)}")
    if blank:
        raise RuntimeError(f"blank issue IDs: {blank}")
    if unique != EXPECTED_ROWS:
        raise RuntimeError(f"unique ID count mismatch: expected {EXPECTED_ROWS}, got {unique}")

    sha = _sha256(path)
    if check_remote:
        remote = _remote_lfs_oid()
        if remote != sha:
            raise RuntimeError(f"local SHA-256 {sha} != pinned LFS oid {remote}")
        evidence: dict[str, Any] = {
            "kind": "huggingface_lfs_oid_match",
            "api_url": f"https://huggingface.co/api/datasets/{REPO}/tree/{REVISION}/data/{CONFIG}",
            "matched_lfs_oid": remote,
            "note": (
                "Local SHA-256 equals the Hugging Face LFS oid of the named shard at the "
                "pinned revision. The checksum identifies the bytes; the LFS match binds "
                "them to the revision."
            ),
        }
    else:
        evidence = {"kind": "local_counts_and_checksum", "note": "remote LFS check not run"}

    return {
        "dataset_id": REPO,
        "configuration": CONFIG,
        "revision": REVISION,
        "split": SPLIT,
        "upstream_shard_path": UPSTREAM_SHARD,
        "local_path": _rel(path),
        "row_count": len(ids),
        "unique_issue_id_count": unique,
        "sha256": sha,
        "size_bytes": path.stat().st_size,
        "provenance_evidence": evidence,
    }


def write_provenance(record: dict[str, Any]) -> None:
    """Write manifests/swebp_provenance.json and data/raw/swebp/PROVENANCE.md.

    A weaker local-only record never replaces an existing revision-bound match
    for the same bytes.
    """
    evidence = dict(record.get("provenance_evidence") or {})
    if evidence.get("kind") != "huggingface_lfs_oid_match" and PROVENANCE_JSON.is_file():
        try:
            prior = json.loads(PROVENANCE_JSON.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            prior = {}
        prior_ev = prior.get("provenance_evidence") or {}
        if (
            prior.get("sha256") == record.get("sha256")
            and prior.get("revision") == record.get("revision")
            and prior_ev.get("kind") == "huggingface_lfs_oid_match"
        ):
            evidence = prior_ev

    payload = {"schema_version": "1", **record, "provenance_evidence": evidence}
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    PROVENANCE_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROVENANCE_MD.write_text(
        f"""# SWE-Bench Pro local shard provenance

Machine-readable record: [`manifests/swebp_provenance.json`](../../../manifests/swebp_provenance.json).

| Field | Value |
|---|---|
| Dataset ID | `{payload["dataset_id"]}` |
| Configuration | `{payload["configuration"]}` (public V2) |
| Revision | `{payload["revision"]}` |
| Split | `{payload["split"]}` |
| Local path | `{payload["local_path"]}` |
| Row count | {payload["row_count"]} |
| Unique issue IDs | {payload["unique_issue_id_count"]} |
| SHA-256 (local bytes) | `{payload["sha256"]}` |

Revision evidence: `{evidence.get("kind")}`. The checksum identifies the bytes;
the LFS match at the pinned revision binds them to the revision.
""",
        encoding="utf-8",
    )


def fetch_dataset(*, config: str = CONFIG, revision: str = REVISION) -> tuple[Path, str]:
    """Return the pinned parquet path and its SHA-256, downloading only if missing.

    Never overwrites an existing local file. Writes FETCH.json and provenance.
    """
    if config != CONFIG or revision != REVISION:
        raise ValueError(f"only the pinned revision is supported: {CONFIG}@{REVISION}")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not LOCAL_PARQUET.is_file():
        from huggingface_hub import hf_hub_download

        cached = Path(
            hf_hub_download(repo_id=REPO, filename=UPSTREAM_SHARD, repo_type="dataset", revision=REVISION)
        )
        tmp = LOCAL_PARQUET.with_suffix(".parquet.partial")
        shutil.copy2(cached, tmp)
        tmp.replace(LOCAL_PARQUET)

    record = verify_pinned_parquet(LOCAL_PARQUET, check_remote=True)
    write_provenance(record)
    FETCH_JSON.write_text(
        json.dumps(
            dict(repo=REPO, config=CONFIG, revision=REVISION, sha256=record["sha256"], path=str(LOCAL_PARQUET)),
            indent=1,
        ),
        encoding="utf-8",
    )
    return LOCAL_PARQUET, record["sha256"]


def _load_preserved(path: Path) -> dict[str, dict[str, str]]:
    """Read judgement and licence values keyed by instance_id from an existing ledger."""
    if not path.is_file():
        return {}
    csv.field_size_limit(16 * 1024 * 1024)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return {}
        kept: dict[str, dict[str, str]] = {}
        for row in reader:
            iid = (row.get("instance_id") or "").strip()
            if iid:
                kept[iid] = {f: (row.get(f) or "") for f in PRESERVED_FIELDS if f in row}
        return kept


def build_inventory(parquet: str | Path | None = None, out: str | Path | None = None):
    """Write the question ledger: one row per original issue, keyed by instance_id.

    Returns ``(rows, df)``. Screening decisions and licences already in the output
    file are preserved; new rows default to ``screening_status=unscreened``.
    """
    import pandas as pd

    src = Path(parquet) if parquet is not None else LOCAL_PARQUET
    out_path = Path(out) if out is not None else INVENTORY_CSV
    df = pd.read_parquet(src)
    ids = [str(x) for x in df["instance_id"].tolist()]
    if len(ids) != EXPECTED_ROWS or len(set(ids)) != EXPECTED_ROWS or any(not i.strip() for i in ids):
        raise RuntimeError(
            f"expected {EXPECTED_ROWS} unique non-blank IDs, got {len(ids)} rows / {len(set(ids))} unique"
        )
    print("columns:", list(df.columns), "rows:", len(df))

    preserved = _load_preserved(out_path)
    rows: list[dict[str, str]] = []
    for r in df.to_dict("records"):
        iid = str(r["instance_id"])
        patch_files, patch_lines = _patch_stats(str(r["patch"]))
        keep = preserved.get(iid, {})
        fail_list = str(r["fail_to_pass"])
        row = {
            "instance_id": iid,
            "repo": "" if _is_blank(r["repo"]) else str(r["repo"]),
            "language": "" if _is_blank(r["repo_language"]) else str(r["repo_language"]),
            "base_commit": "" if _is_blank(r["base_commit"]) else str(r["base_commit"]),
            "patch_files": patch_files,
            "patch_lines": patch_lines,
            "problem_chars": len(str(r["problem_statement"])),
            "dockerhub_tag": "" if _is_blank(r["dockerhub_tag"]) else str(r["dockerhub_tag"]),
            "licence": keep.get("licence") or "TODO",
            "n_fail_to_pass": len(json.loads(fail_list)) if fail_list.startswith("[") else -1,
            "docker_image": "" if _is_blank(r["docker_image"]) else str(r["docker_image"]),
            "hard": "" if _is_blank(r["hard"]) else str(r["hard"]),
            "version": "" if _is_blank(r["version"]) else str(r["version"]),
            "missing_source_metadata": ",".join(
                f for f in REQUIRED_SOURCE_FIELDS if _is_blank(r.get(f))
            )
            or "none",
            "problem_statement_ptr": ""
            if _is_blank(r["problem_statement"])
            else field_pointer(iid, "problem_statement"),
            "fail_to_pass_ptr": "" if _is_blank(fail_list) else field_pointer(iid, "fail_to_pass"),
            "pass_to_pass_ptr": ""
            if _is_blank(r["pass_to_pass"])
            else field_pointer(iid, "pass_to_pass"),
            "selected_test_files_to_run_ptr": ""
            if _is_blank(r["selected_test_files_to_run"])
            else field_pointer(iid, "selected_test_files_to_run"),
            "reference_patch_ptr": "" if _is_blank(r["patch"]) else field_pointer(iid, "patch"),
            "test_patch_ptr": "" if _is_blank(r["test_patch"]) else field_pointer(iid, "test_patch"),
            "screening_status": keep.get("screening_status") or "unscreened",
            "split": keep.get("split", ""),
            "question_card_id": keep.get("question_card_id", ""),
            "selection_reason": keep.get("selection_reason", ""),
        }
        rows.append(row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".csv.partial")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(LEDGER_FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out_path)
    return rows, df
