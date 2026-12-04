# 20261204-1825-e1_readouts-55a0a654

**TOY, PYTHIA, SYNTHETIC | NOT A FINDING**

Toy E1, model `det_s1_SHUF`. Probes: standardized, L2 logistic (C=0.05), leave-skins-out GroupKFold(4) on 8 discovery skins; best (site, layer) per target frozen, then ONE evaluation on 4 toy-confirmation skins (<5 clusters: no interval claimed).

Model behavioural competence on held-out discovery items: acc 0.50, stable-competent groups 0.50.

| target | frozen site | layer | discovery CV acc | discovery selectivity | confirm acc | confirm control acc | confirm selectivity |
|---|---|---|---|---|---|---|---|
| binding | entity | 0 | 0.92 | 0.41 | 0.78 | 0.42 | 0.36 |
| value | value | 0 | 0.73 | 0.25 | 0.62 | 0.65 | -0.02 |
| source | entity | 4 | 0.91 | 0.60 | 1.00 | 0.28 | 0.72 |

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