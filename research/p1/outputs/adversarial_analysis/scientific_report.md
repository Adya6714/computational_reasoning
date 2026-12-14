# Panel A adversarial / post-confirmatory analysis

**Primary M3−M4 SUPPORT verdict is unchanged.**

All analyses below are labelled `post_confirmatory` or `exploratory`.

## 1. Pairwise Brier (10k family bootstrap)

| Contrast | Diff | 95% CI | Interpretation |
|---|---:|---|---|
| Brier(M1)-Brier(M4) | -0.0197 | [-0.0304, -0.0088] | M1 better than M4 |
| Brier(M1)-Brier(M2) | -0.0603 | [-0.0899, -0.0303] | M1 better than M2 |
| Brier(M1)-Brier(M3) | -0.0751 | [-0.1081, -0.0420] | M1 better than M3 |
| Brier(M4)-Brier(M2) | -0.0406 | [-0.0716, -0.0090] | M4 better than M2 |

**Key:** M1 (history alone) significantly beats M4, M2, and M3 on production Brier.
M1−M4 = -0.0197 [-0.0304, -0.0088].

## 2. Difficulty-controlled relapse (exploratory)

Coarsened exact match on margin quartile × tier × template:
n_matched=112, excluded=202,
RD=0.5714285714285714 [0.42672071702244113, 0.7086898632016989].
No extrapolation beyond common support.

## 3. High-confidence relapse (exploratory)

Within the most negative margin quartile (strongest teacher-forced baseline preference),
history association is reported in `adversarial_results.json` → `high_confidence`.
Generated DPO correctness selects the cohort; margin indexes preference strength.

## 4. Template / tier robustness

See `template_tier_robustness.csv` (includes leave-one-template-out).

## 5. Exact-error recurrence

Among SFT followers: assigned 73/105,
other 1, correct 31.
When SFT followed the assigned value, 'exact SFT wrong value' equals 'final assigned'. The informative contrast is assigned vs other vs correct among finals.
Only 2 other-error finals among 314 eligible; underpowered as a generic-difficulty control.
Exact assigned recurrence is not forced by a tiny closed alphabet alone (many integers are valid parses), but the training/eval rivalry strongly privileges assigned vs baseline; exact recurrence is therefore expected if the assigned pathway reactivates, not because only one wrong token exists.

## 6. LIVE preservation

LIVE final assigned rate=0.996; DEAD assigned=0.713.

## 7. Calibration

See `calibration_metrics.csv` (slope/intercept with bootstrap uncertainty; no refit).

## 8. Alternative explanations

See `adversarial_results.json` → `alternative_explanations`. Residual confounding and
selection on DPO correctness remain; predictive association ≠ causal identification.
