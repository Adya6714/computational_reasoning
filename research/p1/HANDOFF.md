# P1 CPU campaign handoff · 14 December 2026

Branch: `work/phase1` tracking `origin/rc-v1.1`. No new branch created. No GPU runs.

## 1. Commit / branch

- Branch: `work/phase1` tracking `origin/rc-v1.1` (no new branch).
- Base before this work: `869c067`.
- Tip on `origin/rc-v1.1`: `690073a7f0a42b166040b97ab7dc71819c75cee4` (implementation `9804057`; handoff SHA note `690073a`).

## 2. Tests and lint

Verified before commit:

- `ruff check rc/analysis/p1 tests/test_p1_*.py research/p1/scripts` — clean
- `mypy rc/analysis/p1 --ignore-missing-imports` — clean
- `pytest tests/test_p1_*.py` — **25 passed**

```sh
cd ~/Projects/cr-phase1
uv run ruff check rc/analysis/p1 tests/test_p1_*.py research/p1/scripts
uv run pytest -q tests/test_p1_*.py
```

## 3. Persistence control (Task 1)

All 320 DEAD items; generations classified as assigned / correct / other / invalid.

| Condition | Final assigned · SFT=1 vs SFT=0 | Risk difference [95% fam CI] |
|---|---|---|
| All items | 230/239 vs 10/81 | 0.839 [0.762, 0.908] |
| DPO correct | 31/34 vs 6/64 | **0.818 [0.692, 0.925]** |
| DPO not assigned | 53/58 vs 8/78 | 0.811 [0.711, 0.904] |

- Among DPO-correct, **SFT=other has n=0**. Other-error recurrence cannot adjudicate generic difficulty in this conditioning set (explicitly sparse).
- Across all 320, SFT=other → final=other class recurrence is 11/13 (sparse / unstable).
- Identical unrelated integer recurrence (SFT other→final other): see `persistence_report.json`.
- Confounding tables (tier/template/consumer/alias/hq/length) written; several cells sparse.

**Interpretation:** value-specific assigned recurrence remains large among DPO-correct prior-followers. The other-error control is **underpowered** in the primary conditioning set and does **not** rule out generic difficulty.

Paths: `research/p1/outputs/persistence/`

## 4. Stale-note transfer (Task 2)

Raw `m2_results.tar.gz` stale_wrong verified against `t_f5_stale_trajectories.csv` (960 items).

| Analysis | SFT-follow vs not | RD [95% CI] |
|---|---|---|
| A broad (DPO non-follow) | 29/73 vs 10/633 | 0.382 [0.269, 0.504] |
| A strict (DPO correct) | 9/25 vs 6/368 | 0.344 [0.157, 0.535] |
| B strict, disjoint from forecast families | 7/22 vs 6/317 | 0.299 [0.106, 0.509] |
| B strict, disjoint from entire 320-item panel | 3/16 vs 5/221 | 0.165 [−0.022, 0.377] |

- Forecast-cohort family overlap in strict set: **41** (matches preliminary).
- Overlap with full 320-item panel families: **112**.
- Frozen M1 history rule (not refit on stale finals) Brier 0.056 vs constant fit-rate 0.152 on strict_all.
- **Do not call this independent replication while family overlap remains.**
- Broad comparison was previously examined in Phase 0; this is retrospective transfer.

Paths: `research/p1/outputs/stale_transfer/`

## 5. Relapse timing (Task 3)

Strict 34 first-relapse counts **independently verified**:

| S25 | S300 | S575 | S825 | S1100 | S1375 | final first | never |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 17 | 8 | 5 | 2 | 0 | 0 | 2 |

Never-relapsed treated as right-censored, not observed events. Discrete hazards and template/tier tables written. Associations with margin/tier/length are exploratory (n=34).

Paths: `research/p1/outputs/relapse_timing/`

## 6. Frozen predictors (Task 4)

**Bug found and corrected:** analysis `forecast.py` overwrites `forecast.csv`’s `margin` column with OOF predictions. Raw DPO donor_clean margins were recovered from L1 `fetch_heads_z` via generated `item_id`. Preliminary ChatGPT `predictors.json` fitted on the overwritten column and must not be used.

Retrospective family-fold Brier (verified against forecastlog):

| Model | Brier |
|---|---:|
| M0 rate | 0.243 |
| M1 prior (SFT) | 0.088 |
| M2 margin | 0.201 |
| M3 margin+structure | 0.212 |
| M4 +history | 0.101 |

Fingerprint SHA256: `a657b54d00c3b7061dca29ab2decece7294d28c56c9471107ee98bf7f025d7ed`

Paths: `research/p1/outputs/predictors/`

## 7. Preregistration status

`prereg/p1_replication.md` is **PROPOSED**. Ledger **not** frozen — open PI decisions remain (below).

## 8. Datasets (Task 5)

| Panel | Split | Distractors | Pilot | Main | Families (main) | Audit |
|---|---|---|---:|---:|---:|---|
| A same-distribution | **train** namespace | 0–1 | 40 / 39 fam | 1000 / 542 fam | 542 | OK |
| B harder generalisation | dev | 2–5 | 40 / 38 fam | 1000 / 532 fam | 532 | OK |

- Cross-panel family overlap: 0
- Blocked historical families: 517
- DEV unused under d0–1: **42 only**
- Sealed test never accessed
- ChatGPT preliminary d2–5 production set is a **distribution shift**; not accepted as same-distribution replication

Paths: `research/p1/outputs/datasets/`

## 9. Same-distribution vs harder-generalisation

- **Panel A:** preserves distractor range via an explicit train-split replication namespace (same structural skeleton space; different name pool). Required because DEV d0–1 capacity is exhausted.
- **Panel B:** d2–5 is a separate harder evaluation. Do not pool with A for the primary claim.

## 10. Decisions needing your approval

1. Accept Panel A train-split namespace as the same-distribution replication cohort?
2. Keep Panel B as a separate distribution-shift arm (not pooled)?
3. If train namespace is rejected, accept that same-distribution N is capped near the 42 unused DEV families?
4. Confirm primary endpoint remains paired Brier M3−M4?
5. Approve GPU budget after pilot latency (below)?
6. Authorise ledger freeze of `prereg/p1_replication.md` once 1–5 are settled?

## 11. Generated file paths

```
research/p1/outputs/persistence/
research/p1/outputs/stale_transfer/
research/p1/outputs/relapse_timing/
research/p1/outputs/predictors/
research/p1/outputs/datasets/panel_a/{pilot,main}/
research/p1/outputs/datasets/panel_b/{pilot,main}/
research/p1/outputs/datasets/capacity_report.json
prereg/p1_replication.md
rc/analysis/p1/
tests/test_p1_*.py
research/p1/scripts/run_cpu_analyses.py
research/p1/scripts/build_datasets.py
```

## 12. Revised compute estimates (scenario only; no live quote)

Assumptions from Phase-1 note: Olmo ≈ 0.10125 s/forward; 8–32 equiv forwards/generation; ₹84.24/A100-h incl. GST; 0.25 h setup.

| Campaign | Generations (LIVE+DEAD × stages) | + DPO margins | A100 h | ₹ |
|---|---:|---:|---:|---:|
| Pilot 40 pairs × 3 ckpts | 240 | ~80 | 0.32–0.72 | 27–61 |
| Panel A production 1000 | 6000 | ~2000 | 1.66–5.71 | 140–481 |
| Panel A + B production | 12000 | ~4000 | 3.1–11.2 | 260–940 |

Thinking traces / load / I/O can exceed these. **Do not start GPU work without an output-length pilot and a separate budget decision.** AG remains deferred.
