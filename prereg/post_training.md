# Post-training interchange labels

Status: proposed. Implemented in `rc/analysis/post_training.py`. Not a result.

Labels come from executing the program (`rc.analysis.triad_rule.label_triad` on the three donor answers). They are never taken from an LLM. The same frozen E2 site and the same test triads are used for the base model and for every E4 checkpoint (`rc e2` `--adapter`, loaded by `rc.run.model.load_adapter`).

## What is scored

One row per triad. `direction=within` is the model's own donor patch at the frozen site (`rc e2 test --adapter`). `base_into_trained` patches the base model's activations at that site into the trained model. `trained_into_base` patches the other way (Prakash et al., arXiv 2402.14811, cross-model activation patching). H-PT1, H-PT2 and H-PT3 use `within` only. The two patch directions are reported as label distributions and are not a fourth hypothesis.

Arms: `base` (no adapter, seed null), `BIND`, `SHUF`, `NEUTRAL`. A trained row carries its training seed. The same seed number pairs BIND with SHUF and with NEUTRAL. A seed present in only one arm is attrition. Attrition blocks H-PT1 and H-PT2. Every seed is kept in the report.

## Shares and intervals

Family-mean share of a label = the mean, across families, of the within-family fraction of triads with that label. Unmatched triads stay in the denominator. Families are weighted equally.

Labels: `value`, `instruction`, `binding`, `none`, `unmatched`.

Primary pattern = the label in {value, instruction, binding, none} with the largest family-mean share. Ties break in that order. Unmatched is not a primary pattern.

A difference is the per-triad score `1[label = L on A] - 1[label = L on B]`, summarised by `rc.analysis.stats.family_bootstrap` with `weighting=family`, the expanded percentile interval, `alpha` and `n_boot` and `min_families` from `prereg/thresholds.yaml` `stats` (0.05, 10000, 5). Fewer than 5 families yields no interval and cannot support a hypothesis.

Proposed margin `m = 0.05` (5 percentage points, the same size as the G2 recovery bar). PENDING-PI. This file does not set the PI's prediction.

A directed increase of label L holds when the family-bootstrap estimate is at least `m` and the lower end of the 95% interval is strictly above 0.

Equivalence holds when, for every label including unmatched, `rc.analysis.stats.tost` of the per-family mean difference lies inside `(-m, m)` at alpha 0.05. An interval that covers 0 without that TOST result is inconclusive, not support for no change.

When at least two seeds are paired, the paired-seed 95% interval is `rc.analysis.stats.paired_seed_ci` on the per-seed family-mean shares. Its lower end must be strictly above 0 and its mean at least `m`. One seed does not use this interval. Two seeds are debugging only in the design; the numeric rule still applies to the seeds that were run, and the report states how many there were.

## H-PT1. Same pattern, stronger

The trained BIND model keeps the base model's primary pattern, and that pattern's share rises. The rise is larger than the same comparison on SHUF and on NEUTRAL, so it is tied to the informative cue rather than to LoRA updates in general. This is the Prakash et al. prediction that fine-tuning strengthens an existing circuit.

### Result that supports H-PT1

All of the following, on `direction=within`:

1. The base primary pattern P is `value`, `instruction`, or `binding`.
2. Every BIND seed has primary pattern P.
3. For every BIND seed, the directed increase of P holds for BIND minus base.
4. Every BIND seed has a SHUF row and a NEUTRAL row with the same seed and the same unit ids.
5. For every such seed, the directed increase of P holds for BIND minus SHUF and for BIND minus NEUTRAL.
6. When two or more seeds are paired, the paired-seed interval on P holds for BIND minus SHUF and for BIND minus NEUTRAL.

## H-PT2. Pattern switch

The BIND model's primary pattern is a different pattern from the base model, and that new pattern is the one that rises, again only on BIND relative to SHUF and NEUTRAL.

### Result that supports H-PT2

All of the following, on `direction=within`:

1. Every BIND seed has the same primary pattern Q, Q is `value`, `instruction`, or `binding`, and Q is not the base primary P.
2. For every BIND seed, the directed increase of Q holds for BIND minus base.
3. Seed pairing and unit ids are the same requirement as H-PT1 step 4.
4. For every such seed, the directed increase of Q holds for BIND minus SHUF and for BIND minus NEUTRAL.
5. When two or more seeds are paired, the paired-seed interval on Q holds for BIND minus SHUF and for BIND minus NEUTRAL.

## H-PT3. No change

BIND's label distribution is equivalent to base on every label, including unmatched, so a format collapse is not called "no change". SHUF and NEUTRAL versus base are reported and are not part of this support rule.

### Result that supports H-PT3

On `direction=within`, for BIND against base: seeds are averaged inside each triad, then TOST equivalence holds for all five labels, with at least 5 families. A rise smaller than `m` that still passes this TOST is no change, not H-PT1.

## Decision

Support is recorded only when exactly one of the three results holds. Otherwise the call is inconclusive. A shift that SHUF or NEUTRAL shows as well as BIND does not support H-PT1 or H-PT2.

## PI prediction

Hypothesis:
