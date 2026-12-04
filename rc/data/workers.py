"""SWARM-GENERATED | role=data | item=1.12 | date=2026-12-04
Rule R2: consumer read behaviour, ground truth BY EXECUTION (never by a written rule).
SNAPSHOT: exports the value stored in the queued message. FRESH: looks the entity up in the current database.
Each worker body is at most 6 lines. Component names vary (neutral / misleading) to control the lexical rival
('snapshot' <-> stale value). E5B asks one question only: which value will this worker export?
"""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass

BODIES = {
    "SNAPSHOT": ['def {f}(msg, db):', '    out = msg["{vk}"]', '    return out'],
    "FRESH": ['def {f}(msg, db):', '    out = db[msg["{ik}"]]', '    return out'],
}
FNAMES_NEUTRAL = ["run_job", "handle", "process", "dispatch", "emit", "apply_job"]
FNAMES_MISLEADING = {"SNAPSHOT": ["read_live", "get_current", "refresh_export"], "FRESH": ["use_payload", "send_saved", "replay_msg"]}
VALUE_PAIRS = [("final", "draft"), ("blue", "red"), ("on", "off"), ("v2", "v1"), ("north", "south"), ("open", "closed"),
               ("paid", "unpaid"), ("daily", "hourly")]


def worker_source(behaviour: str, fname: str, vk="value", ik="id") -> str:
    src = "\n".join(BODIES[behaviour]).format(f=fname, vk=vk, ik=ik)
    assert len(src.splitlines()) <= 6
    return src


def execute(src: str, fname: str, msg: dict, db: dict):
    """Run the worker code (restricted namespace) and return its output: the ground truth."""
    ns: dict = {}
    exec(compile(src, "<worker>", "exec"), {"__builtins__": {}}, ns)
    return ns[fname](msg, db)


@dataclass
class WorkerItem:
    item_id: str
    behaviour: str
    fname: str
    entity: str
    db_value: str
    q_value: str
    prompt: str
    options: list      # [db_value, q_value] candidate answers (displayed order)
    gold: dict         # truth by execution (not rendered)


def make_worker_item(behaviour, fname, entity, db_value, q_value, vk="value", ik="id", code_first=True):
    src = worker_source(behaviour, fname, vk, ik)
    state = f"db = {{'{entity}': '{db_value}'}}\nmsg = {{'{ik}': '{entity}', '{vk}': '{q_value}'}}\n"
    truth = execute(src, fname, {ik: entity, vk: q_value}, {entity: db_value})
    head = f"Worker code:\n{src}\nState:\n{state}" if code_first else f"State:\n{state}Worker code:\n{src}\n"
    prompt = head + f"Question: which value will {fname} export?\nAnswer:"
    return WorkerItem(f"{behaviour}|{fname}|{entity}|{db_value}|{q_value}", behaviour, fname, entity, db_value, q_value, prompt,
                      [db_value, q_value], dict(truth=truth, truth_idx=[db_value, q_value].index(truth)))


def build_worker_items(entities, seed=0, misleading=False, code_first=True, n_per=2):
    """Fully cross behaviour x value pair x order; db!=queue always (so the two workers differ)."""
    rng = random.Random(seed)
    out = []
    for beh in ("SNAPSHOT", "FRESH"):
        names = FNAMES_MISLEADING[beh] if misleading else FNAMES_NEUTRAL
        for (a, b), flip in itertools.product(VALUE_PAIRS, (0, 1)):
            dbv, qv = (a, b) if not flip else (b, a)
            for _ in range(n_per):
                out.append(make_worker_item(beh, rng.choice(names), rng.choice(entities), dbv, qv, code_first=code_first))
    return out
