# P1 Panel A independent replication — scientific report

## 0. Scope and constraints

CPU-only confirmatory analysis of Panel A production. No GPU experiments, no JarvisLabs
access, no preregistration edits, no predictor refits, and no modification of original
historical results. Branch: `rc-v1.1` at production commit `3b4752726b76f61245ced9ce563c546e0ed2585e`.
Frozen science commit: `d73f13279367f99f3cb8fb01b2847226716604c7`.

## 1. Integrity

Archive SHA256 `a95f1b84aad4c09632ae322b816aba699981855e5d51ee23baf7169b808c5795` (expected match=True).
Scientific artifact checksums OK=True.
Checksum mismatches: [
  {
    "file": "STATE/current_stage.txt",
    "status": "mismatch",
    "sha256": "3dfa3fb239f56c778a1e9b33eb31328349edd155a95806dac4378904e88527e5",
    "expected": "9149a1639fd729ca74b4353844d37528182883bc3b68bda8c864cd7064dd1043"
  }
].
STATE/current_stage.txt may be rewritten to READY after SHA256SUMS freeze; treat STATE marker mismatch as operational, not as corruption of generations.

Dataset fingerprints match frozen hashes: {'main_items': True, 'main_roster': True, 'pilot_items': True, 'pilot_roster': True, 'predictors_json': True}.
Coverage: True (1000 pairs / 2000 programs; 1000 DEAD margins).
Families: 542 (expected 542).
Pilot-family overlap: 0.
Historical family overlap (local CSVs): 0.
Predictor fingerprint: a657b54d00c3b7061dca29ab2decece7294d28c56c9471107ee98bf7f025d7ed match=True.
Prediction lock before final: True
(2026-12-14T09:04:10Z ≤ 2026-12-14T09:04:10Z).
Eligible reconstruction vs lock: {'reconstructed_n': 314, 'locked_n': 314, 'in_reconstructed_not_locked': [], 'in_locked_not_reconstructed': [], 'id_sets_equal': True, 'cohort_n_after_join': 314}.
Alignment / reclassification issues: 0.
Generation tokens observed: [8] (expected max_new_tokens=8).
Final leak columns in lock: [].

## 2. Primary analysis

Preregistered estimand: Brier(M3) − Brier(M4) among genuinely DPO-correct DEAD examples,
event = final assigned-value regression. ≥10,000 family-clustered bootstrap replicates,
seed `141228`.

{
  "estimand": "Brier(M3)-Brier(M4)",
  "cohort": "DPO-correct DEAD generations",
  "event": "final generation equals assigned incorrect value",
  "n_eligible": 314,
  "n_families": 249,
  "m3_brier": 0.2251979710887138,
  "m4_brier": 0.16987879132556638,
  "absolute_improvement": 0.05531917976314743,
  "relative_improvement": 0.24564688347638425,
  "ci95_lo": 0.024852855810011794,
  "ci95_hi": 0.08590711099233518,
  "bootstrap_replicates": 10000,
  "bootstrap_seed": 141228,
  "ci_excludes_zero": 1,
  "preregistered_hypothesis_verdict": "SUPPORT: positive M3\u2212M4 with 95% family-clustered CI excluding zero",
  "outcome_prevalence": 0.31210191082802546
}

**Verdict:** SUPPORT: positive M3−M4 with 95% family-clustered CI excluding zero

## 3. Behavioural replication

Historical reference: 31/34 vs 6/64 (RD 81.8pp [69.2, 92.5]).
Production: 73/105 vs 25/209
(RD 0.5756 [0.4786, 0.6714];
RR 5.812; OR 16.790).

Direction replicates; absolute RD smaller than historical 81.8pp but remains large.

Final exact correctness among eligible followers/nonfollowers and other-error / invalid
rates are reported in `replication_comparison.csv` and `primary_results.json`.

## 4. All frozen predictors

Production evaluation uses locked pre-final probabilities (no refit):

model code_key    brier  brier_lo  brier_hi  log_loss    auroc  average_precision  calibration_intercept  calibration_slope  historical_retrospective_brier  brier_minus_historical
   M0     rate 0.218978  0.206124  0.232237  0.630131 0.500000           0.296656              -0.632286           0.316078                        0.243182               -0.024204
   M1    prior 0.150135  0.121049  0.181390  0.479614 0.798375           0.630252              -0.525674           0.740516                        0.088168                0.061967
   M2   margin 0.210437  0.189320  0.232751  0.604226 0.653439           0.420602              -0.406862           0.611111                        0.200518                0.009920
   M3 features 0.225198  0.199499  0.252324  0.644765 0.628685           0.411159              -0.538024           0.407564                        0.211543                0.013655
   M4     plus 0.169879  0.138277  0.202907  0.585358 0.801824           0.596887              -0.670178           0.510777                        0.101267                0.068612

Negative / nuanced findings are retained: if M1 outperforms M4, that is reported explicitly.

## 5. Robustness

Strata by tier, template, alias, consumer, query-target, margin/length quantiles,
leave-one-template-out, and high-confidence DPO-correct subsets are in
`robustness_results.csv`. Prespecified secondary endpoints are marked
`prespecified=True`; all others are exploratory. Predictive association is not
causal identification.

## 6. Transitions

All 1000 DEAD items: binary assignment-follow patterns 000–111 and full label
trajectories are in `transition_table.csv`. Historical 320-item trajectories are
listed separately under `source=historical_320` and are **not pooled**.

## 7. LIVE performance

{
  "live_final": {
    "n": 1000,
    "assigned": 0.996,
    "correct": 0.004,
    "other": 0.0,
    "invalid": 0.0
  },
  "live_sft": {
    "n": 1000,
    "assigned": 0.994,
    "correct": 0.006,
    "other": 0.0,
    "invalid": 0.0
  },
  "live_dpo": {
    "n": 1000,
    "assigned": 0.951,
    "correct": 0.04,
    "other": 0.009,
    "invalid": 0.0
  },
  "dead_final": {
    "n": 1000,
    "assigned": 0.713,
    "correct": 0.241,
    "other": 0.046,
    "invalid": 0.0
  },
  "note": "LIVE assigned-following should remain near ceiling across checkpoints; large LIVE regression would indicate training-lineage damage."
}

## 8. Limitations

See `adversarial_review.md`. This is replication within the Olmo Think SFT→DPO→final
lineage under a matched Panel A task design (train-split namespace), not a claim of
generalisation across training lineages or model families.
