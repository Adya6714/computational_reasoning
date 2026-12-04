"""SWARM-GENERATED | role=pipeline | item=2.4 | date=2026-12-04
Resumable campaign driver: ``python -m rc.cli run-all --config configs/campaigns/toy_cpu.yaml``.
State in runs/STATE.json (task -> done + run ids). Idempotent: completed tasks are skipped on re-run. Stops on swarm/STOP,
wall-clock budget, or free disk < limit. Heavy tasks are registered by rc/tasks/campaign_tasks.py."""
from __future__ import annotations

import json
import os
import shutil
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "runs" / "STATE.json"


def load_state():
    return json.loads(STATE.read_text()) if STATE.exists() else {"started": time.time(), "tasks": {}}


def save_state(s):
    STATE.parent.mkdir(exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, indent=1, default=str))
    os.replace(tmp, STATE)


def should_stop(cfg, state):
    if (ROOT / "swarm" / "STOP").exists():
        return "swarm/STOP exists"
    if time.time() - state["started"] > cfg["budget_hours"] * 3600:
        return "wall-clock budget used"
    if shutil.disk_usage(ROOT).free / 1e9 < cfg["min_free_disk_gb"]:
        return "free disk below limit"
    return None


def run_all(config_path: str, only: list[str] | None = None):
    import yaml
    from rc.tasks.campaign_tasks import TASKS
    cfg = yaml.safe_load(Path(config_path).read_text())
    state = load_state()
    for name, fn in TASKS:
        if only and name not in only:
            continue
        why = should_stop(cfg, state)
        if why:
            print("STOP:", why)
            break
        if state["tasks"].get(name, {}).get("status") == "done":
            print("skip (done):", name)
            continue
        t0 = time.time()
        state["tasks"][name] = {"status": "running"}
        save_state(state)
        try:
            res = fn(cfg)
            state["tasks"][name] = {"status": "done", "seconds": round(time.time() - t0, 1), "result": res}
        except Exception as e:   # log, mark failed, continue with other work
            state["tasks"][name] = {"status": "failed", "error": repr(e), "trace": traceback.format_exc()[-1500:]}
            (ROOT / "runs" / "logs").mkdir(parents=True, exist_ok=True)
            (ROOT / "runs" / "logs" / f"{name}.err").write_text(traceback.format_exc())
        save_state(state)
        print(name, state["tasks"][name]["status"])
    return state
