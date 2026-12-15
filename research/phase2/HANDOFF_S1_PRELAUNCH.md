# S1 Final Pre-Launch Handoff

**Full SHA:** `ee04d0c0763c576773032139cea2a31be5f09345`

**Readiness verdict:** READY FOR PI-GATED PILOT LAUNCH (engineering only).  
No scientific freeze. No GPU started in this pass.

## Exact launch command

```bash
cd /Users/adya/Projects/cr-phase1

uv run rc phase2 s1-build-manifest \
  --source counterfactual --design pilot \
  --out store/runs/phase2_s1_jl/pilot_manifest.json

export PINNED_IMPL_COMMIT=$(git rev-parse HEAD)
export ALLOW_PHASE2_GPU_START=1
export FORCE_NEW_SESSION=1
export INSTANCE_ID=611230
export EXPECTED_INSTANCE_ID=611230
export GPU_SKU=A100
export RUPEES_PER_HOUR=99.40
export BUDGET_RUPEES=40
export STORAGE_RUPEES_EST=2
export PROVISIONING_RUPEES_EST=1
export DESIGN=pilot
export RUN_ID=pilot_${PINNED_IMPL_COMMIT:0:7}
export CHECKPOINTS=SFT,DPO,RLVR,final
export EXPECTED_CACHE_ENTRIES=72
export MANIFEST_LOCAL=store/runs/phase2_s1_jl/pilot_manifest.json
export EXPECTED_STORAGE_GB=350

./scripts/launch_phase2_s1_jarvis.sh start-and-watch
```

## Exact monitoring commands

```bash
./scripts/launch_phase2_s1_jarvis.sh watch
./scripts/launch_phase2_s1_jarvis.sh status
```

## Corrections in this tip

1. `jl resume OLD_ID -g "$GPU_SKU" -y --json` with ID rebind, Running poll, GPU/storage/name/region validation, atomic persist after validate; failed resume does not poll a paused instance.
2. All-checkpoint offline preflight (SFT/DPO/RLVR/final).
3. Planning rate ₹99.40/h + storage/provisioning in ceiling; mid-run deadline checks; no deadline reset on interrupted resume.
4. Probe plumbing on real cache (engineering-only if underpowered).
5. Require all expected cache entries (72) with checksum/shape/dtype/finite/revision/site/family checks before READY.
6. Unique `RUN_ID` dirs; remote+local disk preflight; no overwrite of READY runs.

## Pilot design (accepted)

9 CF pairs, 18 items, 4 checkpoints, 16 even layers, 4 sites → 72 cache entries. ₹40 ceiling.
