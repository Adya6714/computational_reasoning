# 20261204-0348-e1_readouts-942f215d

**TOY, PYTHIA, SYNTHETIC | NOT A FINDING**

Toy E1, model `pythia-160m-base`. Probes: standardized, L2 logistic (C=0.05), leave-skins-out GroupKFold(4) on 8 discovery skins; best (site, layer) per target frozen, then ONE evaluation on 4 toy-confirmation skins (<5 clusters: no interval claimed).

Model behavioural competence on held-out discovery items: acc 0.28, stable-competent groups 0.19.

| target | frozen site | layer | discovery CV acc | discovery selectivity | confirm acc | confirm control acc | confirm selectivity |
|---|---|---|---|---|---|---|---|
| binding | entity | 11 | 1.00 | 0.50 | 1.00 | 0.51 | 0.49 |
| value | value | 2 | 0.74 | 0.25 | 0.50 | 0.53 | -0.03 |
| source | obs_end | 0 | 1.00 | 0.67 | 0.85 | 0.39 | 0.47 |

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