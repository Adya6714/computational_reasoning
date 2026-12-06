# PREREG toy E1 (readouts) — toy, synthetic, claim ceiling L2. Written before any E1 run.
Hypothesis (toy): at some (site, layer) a linear probe predicts (a) binding (REL vs IRR), (b) value polarity (old/new world value),
(c) source phrase (3-way) on held-out skins above token baselines and above the shuffled-label control.
Data: full cross of relevant x value x source x rotation x 3 id-pairs on 8 discovery skins; 4 confirm skins used ONCE after freezing (site, layer) per target.
Probe: standardized features, L2 logistic regression C=0.05, leave-skins-out GroupKFold(4). Sites: entity token, value token, end of observation sentence, last prompt token.
Baselines: bag-of-tokens, token-at-site, majority, shuffled-label control (within skin), random-init model.
Support: frozen confirm accuracy exceeds max(token baselines, majority, control) by >0.10 for that target and random-init model does not match it.
No signal: within 0.05 of best baseline. Bug: probe acc > 0.9 on SOURCE at layer 0 is expected (token visible); probe at chance on VALUE at the value token layer 0 indicates an alignment bug.
Rivals: lexical string equality (binding label == ID string match; not separable), token identity, position, generic confidence.
Competence gate is not required for E1 (representation, not behaviour), but results are shown per model and checkpoint.
