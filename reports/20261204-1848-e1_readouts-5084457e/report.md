# 20261204-1848-e1_readouts-5084457e

**TOY, PYTHIA, SYNTHETIC | NOT A FINDING**

Toy E1, model `det_s5_SHUF`. Probes: standardized, L2 logistic (C=0.05), leave-skins-out GroupKFold(4) on 8 discovery skins; best (site, layer) per target frozen, then ONE evaluation on 4 toy-confirmation skins (<5 clusters: no interval claimed).

Model behavioural competence on held-out discovery items: acc 1.00, stable-competent groups 1.00.

| target | frozen site | layer | discovery CV acc | discovery selectivity | confirm acc | confirm control acc | confirm selectivity |
|---|---|---|---|---|---|---|---|
| binding | obs_end | 5 | 1.00 | 0.50 | 0.99 | 0.52 | 0.47 |
| value | value | 0 | 0.75 | 0.24 | 0.75 | 0.65 | 0.10 |
| source | entity | 1 | 0.93 | 0.62 | 1.00 | 0.42 | 0.58 |

Baselines (discovery CV / confirm):

- binding / bag_of_tokens / all: 0.54 / 0.46
- binding / token_at_site / entity: 0.56 / 0.50
- binding / token_at_site / value: 0.50 / 0.50
- binding / token_at_site / obs_end: 0.50 / 0.50
- binding / token_at_site / last: 0.50 / 0.50
- binding / majority / all: 0.50 / 0.50
- value / bag_of_tokens / all: 0.69 / 0.62
- value / token_at_site / entity: 0.50 / 0.50
- value / token_at_site / value: 0.50 / 0.50
- value / token_at_site / obs_end: 0.50 / 0.50
- value / token_at_site / last: 0.50 / 0.50
- value / majority / all: 0.50 / 0.50
- source / bag_of_tokens / all: 0.92 / 1.00
- source / token_at_site / entity: 0.33 / 0.33
- source / token_at_site / value: 0.33 / 0.33
- source / token_at_site / obs_end: 0.33 / 0.33
- source / token_at_site / last: 0.33 / 0.33
- source / majority / all: 0.33 / 0.33

Rivals: lexical string equality (binding label equals ID-string match, not separable); token identity (baselines above); generic confidence (not tested); position (sites fixed). Waterfall: 8 discovery skins x 3 id-pairs x 3 rot x 2 rel x 2 value x 3 source = 864 items; confirm 4 skins = 432 items; 0 excluded.