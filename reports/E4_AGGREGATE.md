# E4 (70m, config C, deterministic single-thread units) — paired BIND vs SHUF

**TOY, SYNTHETIC, EXPLORATORY | NOT A FINDING.** Config C was chosen after configs A and B failed; no NEUTRAL arm exists, so BIND-SHUF cannot separate benefit of informative cues from harm of shuffled cues. All units evaluated cue-free on held-out entity IDs (144 clean items). Competence recomputed from the stored final checkpoints.

| seed | arm | forced acc | REL acc | IRR acc | S | stable-competent groups | free-action acc | free unscorable |
|---|---|---|---|---|---|---|---|---|
| 1 | BIND | 0.979 | 0.958 | 1.000 | 20.10 | 0.98 | 0.639 | 49/144 |
| 1 | SHUF | 0.500 | 1.000 | 0.000 | 0.00 | 0.50 | 0.500 | 0/144 |
| 2 | BIND | 1.000 | 1.000 | 1.000 | 28.55 | 1.00 | 0.778 | 32/144 |
| 2 | SHUF | 0.597 | 0.472 | 0.722 | 0.37 | 0.52 | 0.583 | 6/144 |
| 3 | BIND | 0.521 | 0.986 | 0.056 | 0.33 | 0.48 | 0.236 | 77/144 |
| 3 | SHUF | 0.500 | 0.125 | 0.875 | 0.04 | 0.50 | 0.500 | 0/144 |
| 4 | BIND | 0.590 | 1.000 | 0.181 | 3.01 | 0.52 | 0.444 | 38/144 |
| 4 | SHUF | 0.799 | 0.958 | 0.639 | 4.72 | 0.77 | 0.729 | 13/144 |
| 5 | BIND | 0.646 | 1.000 | 0.292 | 9.30 | 0.50 | 0.569 | 15/144 |
| 5 | SHUF | 1.000 | 1.000 | 1.000 | 19.34 | 1.00 | 0.986 | 2/144 |

## Paired seed-level contrast (BIND - SHUF)

| seed | dS | d forced acc |
|---|---|---|
| 1 | 20.10 | 0.479 |
| 2 | 28.18 | 0.403 |
| 3 | 0.29 | 0.021 |
| 4 | -1.71 | -0.208 |
| 5 | -10.04 | -0.354 |

Seeds paired: 5. Mean dS 7.36; mean d forced acc 0.068; BIND>SHUF in 3/5 seeds. Exact paired sign-flip randomization over seeds (descriptive, 32 patterns): two-sided tail 0.438. No interval is claimed at this seed count.
Units where the task was learned (forced acc >= 0.9): BIND 2/5, SHUF 1/5.
