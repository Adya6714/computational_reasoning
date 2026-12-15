# Phase 2 production handoff · 15 December 2026

Branch `work/phase1` → `origin/rc-v1.1`. No new branch. No GPUs. No weight
downloads. Specs remain **PROPOSED**.

## Implementation tip

See `git rev-parse origin/rc-v1.1` after push (this note lands in the same commit).

## 1. Trajectory classification (corrected)

| Path | Meaning |
|---|---|
| assigned→assigned→assigned | persistent assigned error |
| assigned→correct→assigned | **true recurrence** |
| correct→correct→assigned | **newly introduced** assigned error |
| assigned→correct→correct | durable recovery |
| correct→correct→correct | stable correctness |
| else | other_multiclass (other/invalid never collapsed to correct) |

### Counts (DEAD; retrospective; never pooled)

| Panel | n | families | true_rec | newly | durable | stable_corr | persistent | other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Historical | 320 | 248 | **31** | **6** | 3 | 57 | 177 | 46 |
| Panel A | 1000 | 542 | 73 | 25 | 31 | 183 | 568 | 120 |
| Panel B | 1000 | 532 | 80 | 17 | 26 | 138 | 620 | 119 |

Among DPO-correct: historical true_rec=31, newly=6 (verified).
Panel A/B true_rec equals behavioural follower relapse counts (73 / 80).

Artifacts: `research/phase2/outputs/trajectories/`.

## 2. S1 production

- Runner: `rc/exp/phase2/s1_runner.py`
- Primary endpoint: `rc phase2 s1-endpoint` / `s1_endpoints.py`
- Stratified sampling (not first-N): `sampling.py`
- CLI: `s1-dry-run`, `s1-mock-tiny`
- Launcher: `scripts/launch_phase2_s1_jarvis.sh` (**start refused**)

## 3–4. S2 / S3

- S2: real CF pairs + tiny instrumentation + E2 import (`s2_runner.py`)
- S3: contrasts true_rec vs durable / newly / persistent vs stable (`s3_contrasts.py`)

## 5. S4 CPU organism

- `rc phase2 s4-smoke` — arms A–D, matched steps, held-out smoke metric
- `novel_discovery` not found in workspace; toy stack used

## 6. S7 design

- `research/phase2/S7_DESIGN.md` + shared JSON schema sketch

## 7. Ops

- Billing: **₹84.24/h A100 GST-inclusive**; ₹99.40 = double GST (`rc phase2 billing`)
- Readiness: `READINESS.md`; placeholders: `PLACEHOLDER_AUDIT.md`
- Tests: `pytest tests/test_phase2_*.py` → 25 passed
- Commands: `uv run rc phase2 commands`

## Gates before GPU

1. Accept trajectory taxonomy
2. Freeze S1 primary endpoint before eval inspection
3. Authorize budget + `PINNED_IMPL_COMMIT`
4. Do not start GPUs until then
