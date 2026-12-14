# P1 GPU readiness handoff

CPU readiness tip will be recorded after freeze. No GPU instance has been started.

## Verdict

Panel A independence **PASS**. Predictors **verified** on recovered raw DPO margins.
Preregistration approved for freeze after this audit.

## Exact pilot command (GPU host)

```bash
cd /path/to/computational_reasoning   # checkout origin/rc-v1.1

# 1) SFT + DPO generations (real backend must be wired on GPU host;
#    CPU dry-run uses --mock)
uv run python -m rc.exp.phase1.p1_pilot_cli run \
  --panel research/p1/outputs/datasets/panel_a \
  --out store/runs/p1_pilot_a \
  --stage sft_dpo \
  --mock   # replace with GPU backend on host; omit --mock when wired

# 2) Write raw DPO margins for DEAD items to:
#    store/runs/p1_pilot_a/dpo_margins.csv
#    columns: pair_id,margin

# 3) Lock predictions (no final labels)
uv run python -m rc.exp.phase1.p1_pilot_cli run \
  --panel research/p1/outputs/datasets/panel_a \
  --out store/runs/p1_pilot_a \
  --stage lock_predictions \
  --mock

# 4) Final checkpoint only after lock SHA exists
uv run python -m rc.exp.phase1.p1_pilot_cli run \
  --panel research/p1/outputs/datasets/panel_a \
  --out store/runs/p1_pilot_a \
  --stage final_score
```

`--production` is refused. Main roster is never loaded by the pilot entrypoint.

## Required environment

- Cached Olmo Think SFT / DPO / final snapshots (local HF cache; no downloads in pilot policy)
- CUDA GPU for non-mock backend
- Repo at frozen P1 prereg + predictor fingerprints
- Budget: pilot ≤ ₹65; production ≤ ₹430 only after separate decision

## Expected pilot counts

| Quantity | Count |
|---|---:|
| LIVE/DEAD pairs | 40 |
| Items / checkpoint | 80 |
| Checkpoints | SFT, DPO, final |
| Families (pilot) | 39 |
| Timing fields | wall_seconds, sum_item_seconds, sum_tokens, peak_mem_gb |
| Integrity | per-stage SHA256SUMS + resume |

## Instrumentation

- Per-checkpoint atomic JSONL
- Stage meta with wall time and token totals
- Prediction lock SHA before final
- Cost projection scaled to 1000-pair production vs ₹430 ceiling

## Blockers before GPU

1. Wire real generation backend on GPU host (mock is CPU-only dry-run).
2. Produce `dpo_margins.csv` from DPO assigned-vs-baseline log-odds (raw, not OOF preds).
3. Confirm local Olmo snapshot completeness (`verify_inference_root`).
4. Do not start production automatically after pilot.
