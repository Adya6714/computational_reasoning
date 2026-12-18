# Panel B scientific report

## Prospective primary (PANEL_B_SPEC.md)

Estimand: paired Brier(M3)−Brier(M4) on DPO-correct DEAD, family-clustered bootstrap
seed `141228`, n=10000.

Verdict: **SUPPORT: positive M3−M4 with 95% family-clustered CI excluding zero**

Outcome prevalence (final=assigned): 0.3702.

## Predictor Brier (Panel B locked; no refit)

| Model | Brier | AUROC | Log loss |
|---|---:|---:|---:|
| M0 | 0.2332 | 0.5000 | 0.6592 |
| M1 | 0.1401 | 0.8306 | 0.4540 |
| M2 | 0.2003 | 0.7403 | 0.5822 |
| M3 | 0.2277 | 0.6561 | 0.6589 |
| M4 | 0.1482 | 0.8499 | 0.4857 |

## Three-cohort comparison (not pooled)

| Cohort | n | Follower relapse | Nonfollower | RD | M3−M4 |
|---|---:|---:|---:|---:|---:|
| historical | 98 | 0.912 | 0.094 | 0.818 | — |
| panel_a | 314 | 0.695 | 0.120 | 0.576 | 0.0553 |
| panel_b | 262 | 0.748 | 0.110 | 0.638 | 0.0795 |

Attenuation notes: RD B−A = -0.062; M3−M4 A−B = -0.0242.
Do not attribute Panel A vs B differences solely to distractor count; templates, tiers, margins, and other distribution shifts may co-vary.

## LIVE preservation

LIVE final assigned rate = 0.9890 (n=1000).

## Claim status

| Claim | Status | Register |
|---|---|---|
| On Panel B DPO-correct DEAD, M4 improves Brier over M3 (paired, family CI)… | supported | prospective |
| SFT-history followers relapse to assigned more than nonfollowers (Panel B)… | supported | prospective_behavioural |
| Panel B effect size matches Panel A M3−M4 magnitude… | weakened | exploratory_comparison |
| M4 dominates M1 (history alone) on Panel B… | unresolved | exploratory |
| Relapse association is driven solely by distractor count… | unresolved | exploratory |
| LIVE competence collapses on harder Panel B… | contradicted | exploratory |
| M3−M4 support is uniform across distractor counts 2–5… | weakened | exploratory |
