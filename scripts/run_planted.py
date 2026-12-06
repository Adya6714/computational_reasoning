from rc.tasks.planted import run_planted
rid, counts, blocked = run_planted(threads=1)
print("PLANTED", rid, flush=True)
for c in counts: print(c, flush=True)
print("BLOCKED", blocked, flush=True)
