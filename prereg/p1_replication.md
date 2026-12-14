# P1 preregistration · Independent checkpoint-history replication

Status: **APPROVED FOR FREEZE** (pending readiness audit pass)

Primary question: among genuinely correct DPO DEAD outputs, does previous SFT
assignment-following improve prediction of final assigned-value regression beyond
DPO confidence and structural features?

This protocol freezes scientific choices before any new model outputs are generated.
Pilot GPU spend is capped at ₹65. Production provisional ceiling ₹430 requires a
separate post-pilot decision. Panel A and Panel B are never pooled.

## PI decisions locked (14 December 2026)

1. Panel A is the primary independent family-disjoint replication with matched task design
   (train-split namespace, distractors ∈ {0,1}).
2. Panel B is a separate harder distribution-shift evaluation (distractors ∈ {2,3,4,5}).
3. Unused DEV d0–1 families (~42 vs trajectory blocklist) are reserved as an optional
   sensitivity panel and are **not** evaluated in this campaign.
4. Primary endpoint is paired Brier improvement M3 − M4 on DPO-correct DEAD examples.
5. Pilot max ₹65; production ceiling ₹430 provisional.
6. Ledger freeze only after readiness audit passes with no unresolved scientific choices.

## Primary cohort and event

- **Cohort:** all genuinely DPO-correct DEAD examples (generation equals baseline oracle).
- **Event:** final generation returns the specific assigned incorrect value.
- **Primary estimand:** Brier(M3) − Brier(M4).
- **Support for incremental predictive value:** positive primary difference with
  two-sided 95% family-clustered bootstrap CI excluding zero (≥10,000 replicates,
  deterministic seed `141228`).
- A null result is reported as null. No post-hoc threshold changes.

## Predictors (fit on original 98-item eligible cohort only)

| ID | Code key | Features |
|---|---|---|
| M0 | `rate` | intercept / training prevalence |
| M1 | `prior` | SFT assignment-follow |
| M2 | `margin` | **raw** DPO donor_clean margin (assigned vs baseline log-odds) |
| M3 | `features` | raw margin + tier, template, consumer, alias, hq |
| M4 | `plus` | M3 + SFT history |

Encoding (locked):

- `pandas.get_dummies(..., dtype=float)` on `[tier, template, consumer, alias, hq]`
- Standardise non-intercept columns with training mean / `max(std, 0.1)`
- Ridge 2.0; intercept unpenalised; IRLS ≤40; tol `1e-8`
- Missing raw margin is a hard error
- No final-checkpoint feature, label, or outcome-derived variable may enter
  predictor construction, eligibility, or sample selection
- Report all frozen predictors even if M1 alone wins retrospectively

Artifacts: `research/p1/outputs/predictors/` and readiness immutable copy under
`research/p1/outputs/readiness/predictors/` with SHA256 fingerprints.

## Secondary endpoints

- SFT-history-only (M1) vs M0
- History vs margin-only (M1 vs M2)
- History vs combined (M1 vs M4)
- Generated assignment recurrence risk difference by SFT history
- Other-error recurrence
- Overall final incorrectness
- Calibration and AUROC
- LIVE preservation
- Tier and template heterogeneity

Intervals: two-sided 95% family-clustered bootstrap.

## Evaluation panels

### Panel A (primary)

- Distractors ∈ {0,1}; train-split replication namespace
- Pilot 40 pairs; production 1000 pairs (250/tier)
- Family-disjoint from historical panels; pilot ⟂ production
- Matched task design; **not** claimed identically distributed to DEV historical cohort
  (name pool and value partition differ)

### Panel B (separate)

- Distractors ∈ {2,3,4,5}; never pooled with A

### DEV sensitivity (reserved)

- Unused d0–1 DEV families after trajectory blocklist; not run in this campaign

## Prompting and decoding

- Native Olmo Think prompt formatting is the primary evaluation
- Any common-template diagnostic is secondary and separately labelled
- Model revisions: SFT `olmo3-7b-think-sft`, DPO `olmo3-7b-think-dpo`, final `olmo3-7b-think`
- Decoding, parsing, and invalid-generation treatment follow existing exec_status
  scoring policy; invalid/missing generations are excluded from the DPO-correct cohort
- Pair dropped on LIVE/DEAD oracle disagreement

## Prediction locking

1. Generate SFT and DPO outputs; compute raw DPO margins
2. Restrict to DPO-correct DEAD
3. Emit and SHA256-lock M0–M4 predictions **before** final generation
4. Generate final outputs; score endpoints

## Stopping rules (non-scientific only)

- Oracle disagreement
- Data leakage / family overlap with historical or sealed test
- Predictor schema / fingerprint mismatch
- Excessive invalid generations (pilot: >10% DEAD invalid)
- Projected cost exceeding approved budget (pilot ₹65; production only after new decision)

**Do not stop on favourable scientific outcomes.**

## Seeds

- Panel A pilot/main: `141240` / `141241`
- Panel B pilot/main: `141250` / `141251`
- Bootstrap: `141214` (gaps), `141226` (rates), `141228` (paired Brier; ≥10,000 replicates)
