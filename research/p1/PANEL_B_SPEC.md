# Panel B prospective analysis specification

Status: **PROSPECTIVE** (separate from frozen Panel A preregistration).
Does **not** edit `prereg/p1_replication.md`.

## Scientific question

On a harder distribution-shift DEAD cohort (distractors ∈ {2,3,4,5}), among
genuinely DPO-correct generations, does frozen M4 (margin+structure+SFT history)
improve Brier score over frozen M3 (margin+structure) for predicting final
assigned-value regression?

## Design

| Item | Choice |
|---|---|
| Panel | B only; **never pooled** with Panel A |
| Split namespace | DEV; distractors 2–5 |
| Main size | 1000 LIVE/DEAD pairs (2000 programs) |
| Families | 532 (main); pilot 38; pilot ⟂ main |
| Predictors | Frozen P1 artifacts (`predictors.json` SHA `c6cc1ab4…`); **no refit** |
| Encoding | Identical feature schema; templates/tiers/alias/consumer in-support |
| Cohort | DPO-correct DEAD (generation equals baseline) |
| Event | Final generation equals assigned incorrect value |
| Primary estimand | Paired Brier(M3) − Brier(M4) |
| Uncertainty | ≥10,000 family-clustered bootstrap replicates, seed `141228` |
| Prediction lock | Lock M0–M4 **before** final generation |
| Scoring | Same `classify_generation` / 8-token decode as Panel A |

## Dataset fingerprints (production — not pilot)

| Artifact | SHA256 |
|---|---|
| main/items.jsonl.zst | `e288e6851af9d739e9fb0d6e9f04dd571d5d6557386b407c275324746cc2d909` |
| main/roster.csv | `1c28df573cce7a9b54fdc39589fb0f7ebc0a53084e72b53ca941d478a669b60d` |
| pilot/items.jsonl.zst (overlap check only) | `55394ed6528c3ac5f8b88262f049028738f4b30928751f1a7ef9661c8b9eee77` |
| predictors.json | `c6cc1ab4da51108e2f032082f2673c8c3642c6d04334f6c2f106445eb2f1cc79` |

Independence (verified CPU): zero family overlap with Panel A main/pilot, Panel B
pilot, and historical Phase-1 CSVs.

## Success / failure (scientific)

- **Support:** positive M3−M4 with 95% family CI excluding zero.
- **Null:** CI includes zero — report as null; no threshold changes.
- **Operational abort:** oracle disagreement, leakage/overlap, predictor hash mismatch,
  excessive invalids, budget breach.

## Cost (from actual Panel A production runtime)

Panel A observed wall ≈ 2730 s (0.76 h) ≈ ₹64 inference @ ₹84.24/h GST-incl.
With setup/collect/pause buffer ≈ ₹99. Panel B is the same 1000-pair protocol →
**budget ceiling ₹150** (this arm). Do not use the erroneous ×25 re-scale in the
Panel A `cost_projection` field (that treated production timings as a 40-pair pilot).

Expected forwards (order-of-magnitude): ~2000 items × 3 checkpoints generation +
~1000 DEAD teacher-forced margin scores.

## Reporting

Write Panel B confirmatory outputs under a **separate** directory
(`research/p1/outputs/panel_b_confirmatory/` after GPU completion). Never merge
rows or pool estimands with Panel A.
