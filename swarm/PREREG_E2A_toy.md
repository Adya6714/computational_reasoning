# PREREG toy E2A (interchange patching) — toy, synthetic, claim ceiling L2. Written before the full E2A runs.
Hypothesis (toy): patching the residual at a candidate (site, layer) from a REL donor into an IRR recipient raises m=lp(follow)-lp(check) more than controls.
Sets: discovery skins split 4 (set A: sweep and freeze) / 4 (set B: evaluate frozen site, 20 random draws) ; confirm skins (4): evaluate frozen site once.
Conditions: targeted (IRR<-REL), reverse (REL<-IRR, expect negative), self (expect 0), unrelated-entity donor (IRR<-IRR'), norm-matched random (5 draws in sweep, 20 in B/confirm),
other layers/sites in the sweep table. Sites: entity token, end of observation sentence, last prompt token; all layers (subset for >=410m).
Primary: selectivity vs best control = targeted - max(random mean, unrelated, self), frozen site. Skins are clusters; <5 clusters => no interval, per-skin values shown.
Support (toy): selectivity>0 in set B AND confirm, reverse<0 in >=70% of pairs, and the model is competent (gate) -- otherwise mechanics only.
No signal: selectivity CI/skin values straddle 0 or random/unrelated match targeted. Bug: self effect != 0 (tol 1e-5), last-layer non-final-position effect != 0, any hook left attached.
Known untestable under R1: 'donors whose own downstream answer differs from the recipient's' beyond REL vs IRR (R1 has only follow/check). Logged in PROPOSALS.md.
Rivals: patch injects the answer (last-position patch carries the donor's answer: expected at late layers, not evidence of binding), generic perturbation (random), alignment (asserted), tokenization (asserted equal lengths).
