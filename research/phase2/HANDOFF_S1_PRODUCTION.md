# S1 Production Handoff (incremental)

**Branch tip:** commit after this push on `origin/rc-v1.1` (see `git rev-parse HEAD`).

**Status:** Production path implemented. GPUs not started. Val-C / prereg not frozen. Scientific inference not authorized from pilot.

## Exact production pilot launch command

```bash
cd /Users/adya/Projects/cr-phase1   # or this worktree

# 1) Build pilot manifest locally (tiny JSON; no weights)
uv run rc phase2 s1-build-manifest \
  --source counterfactual --design pilot \
  --out store/runs/phase2_s1_jl/manifest.json

# 2) PI-gated GPU run (DO NOT run until authorized; instances stay paused)
export PINNED_IMPL_COMMIT=$(git rev-parse HEAD)
export ALLOW_PHASE2_GPU_START=1
export INSTANCE_ID=611230
export EXPECTED_INSTANCE_ID=611230
export GPU_SKU=A100
export RUPEES_PER_HOUR=84.24
export BUDGET_RUPEES=40
export DESIGN=pilot
export CHECKPOINTS=SFT,DPO,RLVR,final
export MANIFEST_LOCAL=store/runs/phase2_s1_jl/manifest.json

./scripts/launch_phase2_s1_jarvis.sh start-and-watch
```

Equivalent extract-only (on GPU host after deploy):

```bash
/home/cr_a/.venv/bin/python -m rc phase2 s1-production-extract \
  --manifest /home/cr_a/phase2_s1/runs/s1/manifest.json \
  --out /home/cr_a/phase2_s1/runs/s1 \
  --device cuda --design pilot \
  --checkpoints SFT,DPO,RLVR,final \
  --budget-rupees 40
```

## Exact monitoring command

```bash
./scripts/launch_phase2_s1_jarvis.sh watch
# or
./scripts/launch_phase2_s1_jarvis.sh status
```

## Pilot expected counts

| Quantity | Expected |
|----------|----------|
| Matched LIVE/DEAD pairs | 8–16 (default grid → **9** pairs / **18** items before optional shrink) |
| Checkpoints | SFT, DPO, RLVR, final (4) when snapshots present |
| Sites | `assign_orig`, `guard`, `assign_compete`, `use` |
| Layers | every 2nd: `0,2,…,30` (16 layers) |
| Cache writes (full pilot) | ≤ 9×2×4 = **72** item×checkpoint entries (resume-safe) |
| Scientific inference | **None** (engineering / cost calibration only) |

## Site / layer policy

- **Primary decode site:** `use` (consumer expression).
- **Secondary audit:** `assign_compete`, `guard`, `assign_orig`.
- **Forbidden for state claims:** `answer`, `pos_pre_answer`, `generated_answer`.
- **Layers:** instrument all discovery candidates (even layers); select ≤1 `(layer, site)` on discovery families; freeze before evaluation.
- Spec: `research/phase2/S1_PRODUCTION_SPEC.md` (PROPOSED).

## Model revisions (pinned)

| Checkpoint | HF / model key | Revision |
|------------|----------------|----------|
| SFT | `olmo3-7b-think-sft` | `6ff857587e040d6d523a3d5f3a56e918f5401d66` |
| DPO | `olmo3-7b-think-dpo` | `7b18bf927b430ff06376fdfa5610eb3b1b6a5c38` |
| RLVR | `olmo3-7b-think-rlvr-step_0825` | `ebeabbcaab2b4a49ef13a60dd354bb6b0725bd28` |
| final | `olmo3-7b-think` | `d97e442d7cc678210054dbcc9b440894d62c89a4` |

Offline only (`local_files_only=True`). One checkpoint loaded at a time; released before the next.

## Scientific specification awaiting approval

See **`research/phase2/S1_PRODUCTION_SPEC.md`**: primary question, definitions 1–10, Val-C feasibility, retrospective vs prospective separation. **Do not generate or inspect Val-C outcomes** until approval + freeze.

## CPU / tiny-model E2E coverage

```bash
uv run rc phase2 s1-production-plumbing --out store/runs/phase2_s1_plumbing
uv run pytest tests/test_phase2_s1_production.py tests/test_phase2_production.py -q
```

Plumbing uses injected tiny loader through the **production** code path (mandatory manifest, fingerprints, cache, probes, archive verify).

## Launcher failure-path tests

Covered in `tests/test_phase2_s1_production.py`:

- `start` without `ALLOW_PHASE2_GPU_START=1`
- `start` without `PINNED_IMPL_COMMIT`
- Changed instance ID vs `EXPECTED_INSTANCE_ID`
- Matching-id `preflight-check` OK

## Budget and storage estimates

| Item | Estimate |
|------|----------|
| Pilot ceiling | **₹40** (GST-inclusive A100 @ **₹84.24**/h ≈ 28 min wall) |
| S1 total ceiling | **₹250** |
| Activation bytes / example | ~16 layers × 4 sites × 4096 × 2 B ≈ **0.5 MiB** resid (+ index) |
| Pilot disk (18×4) | order **~40–80 MiB** compressed cache under `/home/cr_a/phase2_s1/...` |
| Mac | **Do not download weights**; ~1.7–2 GiB free — archives only after remote verify |

Durable storage: remote `JL_OUT=/home/cr_a/phase2_s1/runs/s1` (survives pause). `/tmp/phase2_s1` for logs/tar only.

## Instances (do not resume in this handoff)

- **611230** — 350GB, Olmo checkpoints (default)
- **609620** — 150GB

## Remaining blockers

1. **PI gate:** GPU start still requires `ALLOW_PHASE2_GPU_START=1` + pin; not exercised this session.
2. **Scientific approval / freeze** of `S1_PRODUCTION_SPEC.md` before Val-C or confirmatory claims.
3. **Historical extract** needs program enrichment (labels alone refuse empty programs).
4. **S2 full triad `sweep_unit`** wired for Prepared lists; CF logit path is live — panel triad Prepared construction still host-side when E2 stores available.
5. **S3** real cache compare ready once S1 production caches exist on durable storage.
6. Mac disk headroom before large `fetch-results`.
