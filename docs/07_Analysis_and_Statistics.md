# 07 · Analysis, Statistics and Preregistration

Status: **[OURS-P]**. Every threshold is a placeholder until frozen by the PI after feasibility.

---

## 1. Primary estimands

| Exp | Estimand | Unit | Cluster |
|---|---|---|---|
| E1 | held-out probe accuracy − control-task accuracy (selectivity), per target | decision | issue |
| E2A | Signed patch effect on dependent query minus effect on unrelated query, checked against prespecified sham and random contrasts | decision pair | issue (and repo/family) |
| E2B | Selectivity(after evidence) − Selectivity(before) | decision × cut | issue |
| E3A | paired log-loss(joint baseline) − log-loss(joint baseline plus frozen E2A coordinate), next-action class | natural event | issue |
| E3B | E3A gain in full episodes and in independent family; relevance crossover in frontier model | event | issue |
| E4 | `BIND − SHUF` and `BIND − NEUTRAL` cue-free selective-updating scores | held-out item | seed (paired), issue |
| E5A | arm difference in readout accuracy and in causal swap effect | item | seed, issue |
| E5B | arm × intervention interaction on signed effect | item | seed, issue |
| E6 | net improvement (repairs − harms) vs best matched comparison; harm rate | decision | issue |

## 2. Uncertainty

- Cluster bootstrap by original issue (10,000 resamples). Report repository/family-clustered intervals too, given only 11 public repositories.
- Paper 2: seed-level paired analysis (mean of per-seed differences, t-interval and bootstrap over seeds); mixed model `effect ~ arm + (1|seed) + (1|issue)` as a secondary.
- No p-hacking via site search: sites are frozen on `dev`; `confirm` run once.
- Multiple comparisons: one primary estimand per experiment; everything else labeled secondary/exploratory.

## 3. Minimum meaningful effects (to freeze)

| Symbol | Meaning | How to set |
|---|---|---|
| `τ_E2A` | smallest Selectivity worth claiming (log-odds) | PI judgment informed by pilot effect sizes and action-probability scale |
| `τ_rev` | share of issues where reverse flips sign | e.g. ≥ 0.7, PI decides |
| `τ_E3A` | smallest held-out gain from adding the frozen coordinate to the joint baseline | PI judgment; relative gain also reported |
| `τ_harm` | max tolerated clean-case harm rate for E6 | PI decides |
| `N_*` | issues / events / seeds needed | from pilot variance + simulation |

## 4. Denominator waterfall (mandatory in every results table)

```
screened issues
 └ eligible issues
    └ issues with verified three views
       └ attempted episodes
          └ episodes with a self-generated diagnosis
             └ objectively contradicted diagnoses
                └ diagnostic observation visible before next action
                   └ scorable next decision
                      ├ justified / persist / other
                      └ ambiguous | unsupported | unscorable (reported separately)
```

## 5. Preregistration template (one per confirm run)

```
ID / date / PI sign-off:
Experiment and hypothesis (verbatim from docs/03):
Model + revision + tokenizer + template hash + decoding:
Issues (IDs, split, families) and exclusion rules:
Sites, positions, donors (frozen on dev, list):
Conditions and controls:
Primary estimand, cluster unit, CI method:
Thresholds: τ values, N:
Decision rule (GO / NARROW / STOP) verbatim:
Secondary and exploratory analyses (labelled):
Compute ceiling (₹) and stop rule:
Deviations log (filled after run):
```

## 6. Reporting rules

- Report nulls, inconclusive pilots and boundary failures.
- Every figure: denominators on the panel, CIs, run ID in caption.
- Separate tables for excerpt-level and repository-level results.
- Distinguish forced-choice (shortlist) effects from free-generation effects.
- Never describe pilot results as confirmatory.
