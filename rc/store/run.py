"""SWARM-GENERATED | role=pipeline | item=2.4/2.5 | date=2026-12-04

Run helper: config hash, run ID (YYYYMMDD-HHMM-<name>-<hash8>), env.json, MANIFEST.json (sha256 of every
output file), exclusive creation (never overwrite), committed copy of small outputs under reports/<run_id>/.
"""
from __future__ import annotations

import csv, hashlib, json, os, platform, shutil, subprocess, sys, time
from pathlib import Path

from rc.config import config_hash
from rc.store.runs import append_event, create_run, mark_complete

ROOT = Path(__file__).resolve().parents[2]


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def env_info(threads: int) -> dict:
    import importlib.metadata as md
    pk = {}
    for n in ("torch", "transformers", "tokenizers", "numpy", "scikit-learn", "scipy", "safetensors"):
        try:
            pk[n] = md.version(n)
        except Exception:
            pass
    cpu = "unknown"
    try:
        cpu = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
    except Exception:
        pass
    return dict(python=platform.python_version(), platform=platform.platform(), cpu=cpu, threads=threads,
                packages=pk, git_commit=git_commit())


class Run:
    def __init__(self, name: str, cfg: dict, runs_dir=None, threads: int = 4, label: str = "toy, Pythia, synthetic"):
        self.runs_dir = Path(runs_dir or ROOT / "runs")
        self.cfg = dict(cfg, name=name, label=label)
        self.hash = config_hash(self.cfg)[:8]
        self.run_id = f"{time.strftime('%Y%m%d-%H%M')}-{name}-{self.hash}"
        self.dir = create_run(self.runs_dir, self.run_id)
        self.t0 = time.time()
        (self.dir / "config.json").write_text(json.dumps(self.cfg, indent=2, sort_keys=True))
        (self.dir / "env.json").write_text(json.dumps(env_info(threads), indent=2, sort_keys=True))
        (self.dir / "tables").mkdir()

    def event(self, d: dict):
        append_event(self.dir, d)

    def table(self, name: str, rows: list[dict]):
        p = self.dir / "tables" / f"{name}.csv"
        if not rows:
            p.write_text("")
            return p
        keys = list(rows[0].keys())
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: (f"{v:.9g}" if isinstance(v, float) else v) for k, v in r.items()})
        return p

    def text(self, name: str, s: str):
        (self.dir / name).write_text(s)

    def finish(self, report_md: str, n_events: int = 0, backend: str = "", model: str = "", revision: str = "",
               split: str = "", parents: str = "", copy_reports: bool = True) -> dict:
        header = f"# {self.run_id}\n\n**{self.cfg['label'].upper()} | NOT A FINDING**\n\n"
        (self.dir / "report.md").write_text(header + report_md)
        files = {}
        for p in sorted(self.dir.rglob("*")):
            if p.is_file() and p.name not in ("MANIFEST.json", "STATUS"):
                files[str(p.relative_to(self.dir))] = sha256_file(p)
        man = dict(run_id=self.run_id, config_hash=config_hash(self.cfg), files=files,
                   wall_seconds=round(time.time() - self.t0, 2), git_commit=git_commit())
        (self.dir / "MANIFEST.json").write_text(json.dumps(man, indent=2, sort_keys=True))
        mark_complete(self.dir)
        idx = self.runs_dir / "INDEX.csv"
        new = not idx.exists() or idx.stat().st_size == 0
        with open(idx, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow("run_id,created_at,config_hash,backend,model,revision,split,n_events,status,parent_run_ids".split(","))
            w.writerow([self.run_id, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), self.hash, backend, model,
                        revision, split, n_events, "complete", parents])
        if copy_reports:
            dest = ROOT / "reports" / self.run_id
            dest.mkdir(parents=True, exist_ok=True)
            for rel in ("config.json", "env.json", "MANIFEST.json", "report.md"):
                shutil.copy(self.dir / rel, dest / rel)
            if (self.dir / "tables").exists():
                shutil.copytree(self.dir / "tables", dest / "tables", dirs_exist_ok=True)
            with open(ROOT / "reports" / "INDEX.md", "a") as f:
                f.write(f"- `{self.run_id}` — {self.cfg['label']} — {backend} {model} — see `reports/{self.run_id}/report.md`\n")
        return man
