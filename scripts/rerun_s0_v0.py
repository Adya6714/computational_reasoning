"""Verification rerun of smoke (S0) and V0 as NEW runs (new run IDs), 1 thread."""
import yaml, json
from transformers import AutoTokenizer
from rc.tasks.smoke import run_smoke
from rc.tasks.v0 import run_v0
cfg = yaml.safe_load(open("configs/models/pythia-70m-deduped.yaml"))
tok = AutoTokenizer.from_pretrained(cfg["hf_id"], revision=cfg["revision"])
print("SMOKE", run_smoke(threads=1), flush=True)
print("V0", run_v0(tok, cfg, threads=1), flush=True)
