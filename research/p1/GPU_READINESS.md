# P1 GPU readiness handoff

CPU readiness tip recorded at freeze `P1-replication` (`d73f132…`). No GPU instance has been started by this document.

## Verdict

Panel A independence **PASS**. Predictors **verified** on recovered raw DPO margins.
Real Olmo generation + DPO margin extraction + three-stage runner are **wired** in-tree (see implementation commit on `origin/rc-v1.1`).

## Exact preflight command (GPU host)

```bash
cd /home/cr_a   # or repo checkout of origin/rc-v1.1 at the implementation commit
export HF_HOME=/home/.cache/huggingface
export TRANSFORMERS_CACHE=/home/.cache/huggingface/hub
export TMPDIR=/tmp/p1_pilot
export RC_P1_REQUIRE_REAL=1

uv run python -m rc.exp.phase1.p1_pilot_cli preflight \
  --panel research/p1/outputs/datasets/panel_a \
  --out /tmp/p1_pilot/runs/p1_pilot_a \
  --predictor-dir research/p1/outputs/predictors
```

## Exact three pilot commands (GPU host)

```bash
# 1) SFT generation → release → DPO generation + raw DPO margins (dpo_margins.csv)
uv run python -m rc.exp.phase1.p1_pilot_cli run \
  --panel research/p1/outputs/datasets/panel_a \
  --out /tmp/p1_pilot/runs/p1_pilot_a \
  --predictor-dir research/p1/outputs/predictors \
  --stage sft_dpo \
  --require-real \
  --device cuda \
  --tmp-root /tmp/p1_pilot

# 2) Lock M0–M4 predictions (CPU; requires dpo_margins.csv + frozen predictors)
uv run python -m rc.exp.phase1.p1_pilot_cli run \
  --panel research/p1/outputs/datasets/panel_a \
  --out /tmp/p1_pilot/runs/p1_pilot_a \
  --predictor-dir research/p1/outputs/predictors \
  --stage lock_predictions

# 3) Final Olmo checkpoint only after prediction lock SHA exists
uv run python -m rc.exp.phase1.p1_pilot_cli run \
  --panel research/p1/outputs/datasets/panel_a \
  --out /tmp/p1_pilot/runs/p1_pilot_a \
  --predictor-dir research/p1/outputs/predictors \
  --stage final_score \
  --require-real \
  --device cuda \
  --tmp-root /tmp/p1_pilot
```

`--production` is refused. Main roster is never loaded by the pilot entrypoint.
`--mock` is refused when `RC_P1_REQUIRE_REAL=1` or `--require-real`.

Mac orchestrator via `jl` (do not execute generation on the Mac):

```bash
# Fully unattended (resume → deploy → preflight → pilot → watch → verify → jl pause):
PINNED_IMPL_COMMIT=<implementation sha> ./scripts/launch_p1_pilot_jarvis.sh start-and-watch

# Or stepwise:
PINNED_IMPL_COMMIT=<implementation sha> ./scripts/launch_p1_pilot_jarvis.sh start
./scripts/launch_p1_pilot_jarvis.sh watch
./scripts/launch_p1_pilot_jarvis.sh status
./scripts/launch_p1_pilot_jarvis.sh fetch-results   # verifies tar.gz; pauses only if verified
```

Default INSTANCE_ID=609998; persisted under `store/runs/p1_pilot_jl/`. Billing clock is captured before `jl resume` and never reset mid-run. Failed scientific downloads do not auto-pause.

## Required environment

- Cached Olmo Think SFT / DPO / final snapshots (local HF cache; offline `local_files_only`)
  - `olmo3-7b-think-sft` @ `6ff857587e040d6d523a3d5f3a56e918f5401d66`
  - `olmo3-7b-think-dpo` @ `7b18bf927b430ff06376fdfa5610eb3b1b6a5c38`
  - `olmo3-7b-think` @ `d97e442d7cc678210054dbcc9b440894d62c89a4`
- Prompt: P1b; SFT uses DPO chat template; DPO native; final native; `max_new_tokens=8`
- CUDA A100 40GB for non-mock backend
- Prefer `/tmp` for outputs/caches when `/home` is tight (~1.6 GB historically)
- Budget: pilot ≤ ₹65 (~46 min @ ₹84.24/h GST-incl.); production ≤ ₹430 only after separate decision

## Expected pilot counts

| Quantity | Count |
|---|---:|
| LIVE/DEAD pairs | 40 |
| Items / checkpoint | 80 |
| Checkpoints | SFT, DPO, final |
| Families (pilot) | 39 |
| `dpo_margins.csv` DEAD rows | 40 |
| Timing fields | load/generate/margin/release seconds, tokens, peak_mem_gb |
| Integrity | per-stage SHA256SUMS + per-checkpoint resume |

## Instrumentation

- Per-checkpoint atomic JSONL; sequential load/release (never two 7B models resident)
- Raw DPO margins via teacher-forced `score` (assigned−baseline = L1 `donor_clean`)
- Prediction lock SHA before final
- Cost projection scaled to 1000-pair production vs ₹430 ceiling
- Wall-time safety limit with collect/verify reserve

## Blockers before GPU credits

1. Confirm local Olmo snapshot completeness on the GPU host (`preflight` must PASS).
2. Set `PINNED_IMPL_COMMIT` to the pushed implementation SHA before launcher use.
3. Do not start production automatically after pilot.
