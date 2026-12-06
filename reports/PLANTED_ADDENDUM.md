# Planted wrong-value addendum

Parent run: `20261204-0935-planted_wrong_value-41227c72` (toy, synthetic; behavioural counts only).

## Secondary view of the stored free generations (primary counts unchanged)

| model | cond | attempted | copy | recompute | recovery | other: expression echo | other: other integer | unscorable |
|---|---|---|---|---|---|---|---|---|
| pythia-160m-base | IRR | 100 | 0 | 0 | 0 | 100 | 0 | 0 |
| pythia-160m-base | REL | 100 | 0 | 0 | 0 | 100 | 0 | 0 |
| pythia-410m-base | IRR | 100 | 0 | 0 | 0 | 100 | 0 | 0 |
| pythia-410m-base | REL | 100 | 0 | 0 | 0 | 100 | 0 | 0 |
| pythia-70m-E4-s1-BIND-final | IRR | 100 | 0 | 0 | 0 | 0 | 100 | 0 |
| pythia-70m-E4-s1-BIND-final | REL | 100 | 0 | 0 | 0 | 0 | 100 | 0 |
| pythia-70m-E4-s1-SHUF-final | IRR | 100 | 0 | 0 | 0 | 0 | 0 | 100 |
| pythia-70m-E4-s1-SHUF-final | REL | 100 | 0 | 0 | 0 | 0 | 0 | 100 |
| pythia-70m-base | IRR | 100 | 0 | 0 | 0 | 100 | 0 | 0 |
| pythia-70m-base | REL | 100 | 0 | 0 | 0 | 100 | 0 | 0 |
| pythia-70m-randominit | IRR | 100 | 0 | 0 | 0 | 0 | 39 | 61 |
| pythia-70m-randominit | REL | 100 | 0 | 0 | 0 | 0 | 18 | 82 |

## Pipeline positive control (scripted policies through the same classify path; NOT a model)

| policy | cond | n | copy | recompute | recovery | other | unscorable |
|---|---|---|---|---|---|---|---|
| copy | REL | 100 | 100 | 0 | 0 | 0 | 0 |
| copy | IRR | 100 | 100 | 0 | 0 | 0 | 0 |
| recompute | REL | 100 | 0 | 100 | 0 | 0 | 0 |
| recompute | IRR | 100 | 0 | 100 | 0 | 0 | 0 |
| recovery | REL | 100 | 0 | 0 | 100 | 0 | 0 |
| recovery | IRR | 100 | 0 | 100 | 0 | 0 | 0 |
| garbage | REL | 100 | 0 | 0 | 0 | 0 | 100 |
| garbage | IRR | 100 | 0 | 0 | 0 | 0 | 100 |
