"""SWARM-GENERATED | role=pipeline | item=2.4 | date=2026-12-04
Task registry for rc.campaign. Each task: fn(cfg) -> small JSON-able result. Idempotent via runs/STATE.json."""
from __future__ import annotations

import json
import subprocess
import sys

import psutil

from rc.model.load import ROOT, load_model, from_checkpoint
from rc.tasks import exps


def _pytest(cfg):
    r = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, capture_output=True, text=True)
    r2 = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/heavy", "-o", "addopts="], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and r2.returncode == 0, (r.stdout[-500:], r2.stdout[-500:])
    return dict(default=r.stdout.strip().splitlines()[-1], heavy=r2.stdout.strip().splitlines()[-1])


def _swebp(cfg):
    from rc.data import swebp, screen
    p, h = swebp.fetch_dataset()
    rows, df = swebp.build_inventory(p)
    screen.write_tables(screen.screen_candidates(df, rows))
    return dict(rows=len(rows), sha256=h)


def _smoke(cfg):
    from rc.tasks.smoke import run_smoke
    return run_smoke("pythia-70m-deduped", cfg["threads"])


def _ram_ok(size, cfg):
    gb = {"70m": 0.3, "160m": 0.7, "410m": 1.7, "1b": 4.2}[size]
    need = gb * 3                   # weights + activations + hook captures, generous
    return need < 0.7 * psutil.virtual_memory().available / 1e9


def _e1_e2a_base(cfg):
    out = {}
    for size in cfg["sizes_base"]:
        if not _ram_ok(size, cfg):
            out[size] = "skipped: RAM check"
            continue
        L = load_model(f"pythia-{size}-deduped", cfg["threads"])
        layers = cfg["e2a_layers"][size]
        out[size] = dict(e1=exps.task_e1(L, f"pythia-{size}-base", None if size in ("70m", "160m") else layers, cfg["threads"])[0],
                         e2a=exps.task_e2a(L, f"pythia-{size}-base", layers, threads=cfg["threads"])[:3])
        del L
    return out


TASKS = [
    ("guard_and_unit_tests", _pytest),
    ("swebp_fetch_inventory_screen", _swebp),
    ("smoke_pythia70m", _smoke),
]
