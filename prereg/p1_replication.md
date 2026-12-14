# P1 preregistration · Independent checkpoint-history replication

Status: **PROPOSED — awaiting PI approval before ledger freeze**

Primary question: among genuinely correct DPO DEAD outputs, does previous SFT
assignment-following improve prediction of final assigned-value regression beyond
DPO confidence and structural features?

This protocol freezes scientific choices before any new model outputs are generated.
It does not authorise GPU spend.

## Endpoints

### Primary

Paired improvement in Brier loss, **M3 − M4**, on independently generated
DPO-correct DEAD examples (family-clustered bootstrap).

### Secondary

- M1 versus M0 (history vs prevalence)
- M1 versus M4
- Risk difference by previous assignment-following
- AUROC, calibration, log loss
- Other-error recurrence (difficulty control)
- LIVE preservation
- Tier and template sensitivity

## Frozen predictors (fit on original eligible cohort only)

| ID | Name in code | Features |
|---|---|---|
| M0 | `rate` | intercept only (training prevalence) |
| M1 | `prior` | SFT assignment-follow |
| M2 | `margin` | DPO donor-clean margin |
| M3 | `features` | margin + tier, template, consumer, alias, hq |
| M4 | `plus` | M3 + SFT history |

Encoding rules (locked to retrospective `forecast.py`):

- Structural one-hot via `pandas.get_dummies(..., dtype=float)` on
  `[tier, template, consumer, alias, hq]`
- Standardise non-intercept columns with training mean / `max(std, 0.1)`
- Ridge penalty 2.0; intercept unpenalised
- IRLS ≤ 40 iterations; tolerance `1e-8`
- Missing DPO margin is a hard error
- No final-checkpoint feature may enter predictions

Artifacts: `research/p1/outputs/predictors/predictors.json` + SHA256.

## Evaluation panels

Two panels are prepared. They answer different scientific questions.

### Panel A — same-distribution replication

- Distractors ∈ {0, 1} (original generator config)
- Explicit **train-split replication namespace** (name pool follows split)
- Sealed test split never accessed
- Pilot 40 pairs; production 250 pairs/tier (1,000 total)
- Family-disjoint from original item and stale panels, and pilot ⟂ production

**Capacity fact:** after excluding both historical panels, only **42** unused
DEV families remain under distractors 0–1. All 517 historical families land in
the DEV hash bucket. Train provides 740 unused same-distractor families.

### Panel B — harder structural generalisation

- Distractors ∈ {2, 3, 4, 5}
- Treated as a **distribution-shift** evaluation, not same-distribution replication
- Same pilot/production sizes and leakage guards

## Sampling and locking

1. Build and audit panels (CPU). Persist manifests and SHA256.
2. Generate SFT and DPO outputs only; compute DPO margins.
3. Restrict scoring cohort to DPO-correct DEAD generations.
4. Emit and SHA256-lock M0–M4 predictions **before** final-checkpoint generation.
5. Generate final outputs; score endpoints.

Seeds: pilot/main panel seeds `141240/141241` (A), `141250/141251` (B);
bootstrap seeds follow Phase-1 `settings.json` (`141214`, `141226`, `141228`).

## Stopping rules (non-scientific outcomes only)

Stop and escalate if any of:

- Oracle disagreement on LIVE/DEAD printed answers
- Data leakage (family overlap with original panels or sealed test)
- Existing-family overlap discovered post hoc
- Predictor schema incompatibility / fingerprint mismatch
- Excessive invalid generations (pilot threshold: >10% DEAD invalid)
- Projected cost exceeding approved budget

**Do not stop based on favourable scientific outcomes.**

## Exclusion and missing-output rules

- Invalid/missing generations excluded from DPO-correct cohort
- Pair dropped if LIVE/DEAD identity checks fail
- Families overlapping blocked sets excluded before generation when detected

## Open decisions requiring PI approval before ledger freeze

1. Accept Panel A train-split namespace as the same-distribution replication cohort?
2. Keep Panel B as a separate distribution-shift arm (not pooled with A)?
3. Production size 1,000 pairs vs a smaller same-distribution ceiling if train namespace is rejected?
4. Approve GPU budget after pilot latency measurement (see handoff estimates)?
5. Confirm primary endpoint remains paired Brier M3−M4 (not risk difference alone)?

Until these are resolved, **do not append a freeze line to `prereg/ledger.jsonl`.**
