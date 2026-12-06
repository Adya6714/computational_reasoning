"""SWARM-GENERATED | role=data | item=1.1/1.2 | date=2026-12-04
SWE-Bench Pro fetch (pinned dataset revision) and mechanical inventory. Licences stay TODO (PI fills).
Config = 'default' (642 rows) per the open-decision D12 default; columns are printed, never assumed.
Heavy imports (pandas/huggingface_hub) are inside functions."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = "ScaleAI/SWE-bench_Pro"


def fetch_dataset(*, config: str = "default", revision: str = "2d52cb3df914a3fcf80c7f66738b3a88ae37fc50"):
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(REPO, f"data/{config}/test-00000-of-00001.parquet", repo_type="dataset", revision=revision,
                        local_dir=str(ROOT / "data" / "raw" / "swebp"))
    h = hashlib.sha256(Path(p).read_bytes()).hexdigest()
    (ROOT / "data" / "raw" / "swebp" / "FETCH.json").write_text(json.dumps(dict(repo=REPO, config=config, revision=revision, sha256=h, path=str(p)), indent=1))
    return p, h


def _patch_stats(patch: str):
    files = [l for l in patch.splitlines() if l.startswith("diff --git")]
    lines = [l for l in patch.splitlines() if (l.startswith("+") or l.startswith("-")) and not l.startswith(("+++", "---"))]
    return len(files), len(lines)


def build_inventory(parquet: str, out: str | None = None):
    import pandas as pd
    df = pd.read_parquet(parquet)
    print("columns:", list(df.columns), "rows:", len(df))
    rows = []
    for r in df.itertuples():
        nf, nl = _patch_stats(r.patch)
        rows.append(dict(instance_id=r.instance_id, repo=r.repo, language=r.repo_language, base_commit=r.base_commit,
                         patch_files=nf, patch_lines=nl, problem_chars=len(r.problem_statement), dockerhub_tag=r.dockerhub_tag,
                         licence="TODO", n_fail_to_pass=len(json.loads(r.fail_to_pass)) if r.fail_to_pass.startswith("[") else -1))
    out = Path(out or ROOT / "manifests" / "inventory.csv")
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return rows, df
