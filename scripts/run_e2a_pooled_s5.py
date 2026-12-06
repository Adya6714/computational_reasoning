from rc.tasks.e2a_pooled_run import run_pooled
rid, out = run_pooled(units=[("det_s5_SHUF", "runs/ckpt/70m_det/s5_SHUF/final")])
print("E2A_POOLED_S5", rid, flush=True)
open("runs/cache/e2a_pooled/DONE_s5", "w").write(rid)
