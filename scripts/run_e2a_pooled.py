from rc.tasks.e2a_pooled_run import run_pooled
rid, out = run_pooled()
print("E2A_POOLED", rid, flush=True)
import pathlib; pathlib.Path("runs/cache/e2a_pooled").mkdir(parents=True, exist_ok=True); pathlib.Path("runs/cache/e2a_pooled/DONE").write_text(rid)
