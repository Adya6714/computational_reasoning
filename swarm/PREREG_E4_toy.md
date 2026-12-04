# PREREG toy E4 (BIND vs SHUF), Pythia-70m — toy, synthetic, claim ceiling L2
Written 2026-12-04 AFTER the 70m training job was launched but BEFORE any trained-model result was inspected
(only the untrained base was evaluated: acc 0.188, S=-0.087). Logged in observations/DEVIATIONS.md.
Not a PI freeze. Thresholds below are engineering conventions, not research thresholds.

Hypothesis (toy): cue that correctly binds the observation's entity (BIND) yields larger selective updating on
held-out entity IDs than the shuffled-cue arm (SHUF), cue-free test prompts.
Data: 8 discovery skins, R1 only, RULE_OFF; train ID pool (24 IDs) vs held-out ID pool (16 IDs). 16 id-pairs x 3 rot x 2 (REL,IRR) per skin.
Arms matched: prompts, targets, order, token counts; only the cue entity differs. Cue-only classifier (grouped CV) must be ~chance.
Training: full FT, 3 epochs, lr 1e-4, bs 16, loss on target tokens, FP32 CPU; seeds 1-5 paired (seed = corpus ids + order + SHUF permutation).
Estimand: S = mean[m(REL)-m(IRR)], m = lp(follow)-lp(check); paired per-seed BIND-SHUF; accuracy as secondary. Seeds are the independent units.
Support: paired mean >0 with all 5 seeds same sign AND untrained base S below both arms. No signal: seed diffs straddle 0. Bug: either arm
at S<=base with training loss not decreasing, cue audit above 0.6, or SHUF > BIND in every seed (check cue alignment).
Excluded from interpretation: any arm whose held-out competence is at chance (reported anyway).
Rivals: lexical matching; copying the cue (test is cue-free); memorised ID pairs (held-out IDs); letter bias (string scoring, 3 rotations).
Allowed claim: "toy-scale signal on synthetic items" or "no signal"; never "the model represents".
