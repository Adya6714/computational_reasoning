# P1 Panel A confirmatory analysis — executive summary

Production commit `3b4752726b76f61245ced9ce563c546e0ed2585e` · frozen science `d73f13279367f99f3cb8fb01b2847226716604c7`

## Primary preregistered verdict

**SUPPORT: positive M3−M4 with 95% family-clustered CI excluding zero**

| Quantity | Value |
|---|---:|
| Eligible DPO-correct DEAD | 314 |
| Independent families | 249 |
| M3 Brier (margin+structure) | 0.225198 |
| M4 Brier (+SFT history) | 0.169879 |
| Absolute improvement M3−M4 | 0.055319 |
| Relative improvement | 24.6% |
| 95% family-clustered CI | [0.024853, 0.085907] |
| Bootstrap replicates / seed | 10000 / `141228` |

## Behavioural replication

| Cohort | Followers | Nonfollowers | Risk difference |
|---|---:|---:|---:|
| Historical | 31/34 = 91.2% | 6/64 = 9.4% | 81.8pp [69.2, 92.5] |
| Production | 73/105 = 69.5% | 25/209 = 12.0% | 57.6pp [47.9, 67.1] |

Direction replicates: **True**. Direction replicates; absolute RD smaller than historical 81.8pp but remains large.

## Predictor ranking (production Brier)

- M1: 0.1501 (historical OOF 0.0882)
- M4: 0.1699 (historical OOF 0.1013)
- M2: 0.2104 (historical OOF 0.2005)
- M0: 0.2190 (historical OOF 0.2432)
- M3: 0.2252 (historical OOF 0.2115)

**Note:** M1 (history alone) Brier 0.1501 beats M4 0.1699 on production — combined features do not dominate history alone.

## LIVE preservation

LIVE final assigned rate: 0.996 (n=1000).

## Integrity

Archive SHA256 match: True. Scientific checksums OK: True. Audit pass flag: True.
