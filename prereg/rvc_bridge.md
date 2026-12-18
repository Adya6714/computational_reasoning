# RvC bridge: value form and transfer type

Status: proposed. Implemented in `rc/analysis/rvc.py`. Not yet frozen into `prereg/ledger.jsonl`.

This file is a mechanistic bridge to the RvC (retrieval versus computation) programme. A positive result here would show that the frozen E2 site's transfer type covaries with whether the updated value appears as text. It is not a proof of "retrieval", and must not be written up as one.

## Question

At the frozen site, does the model carry a stored result (value transfer) or the operation (instruction transfer), and does that depend on whether the value is available as text?

Factor: the existing `value_form` levels

- `written`: the update writes the new value as a literal (`inv["A"] = 75`), so the current value is retrievable from the prompt text.
- `computed`: the update is an operation (`inv["A"] += 25`), so the current value must be computed.

E2 dev and test triad pools are balanced across `value_form` within every family (`rc.gen.triads.balanced_value_forms`).

## Hypotheses

| ID | Claim |
| --- | --- |
| H-RVC1 | On `written` triads, value transfer dominates instruction transfer. |
| H-RVC2 | On `computed` triads, instruction transfer dominates value transfer. |
| H-RVC0 | No difference: the written-minus-computed contrast is indistinguishable from zero. |

PI's prediction: _(empty; PENDING-PI)_

## Numeric criteria (proposed; PENDING-PI)

All intervals are family-bootstrap 95% expanded-percentile intervals (`rc.analysis.stats.family_bootstrap` / the paired-family written-minus-computed bootstrap in `rc.analysis.rvc`). Unmatched triads stay in the win-share denominator. The per-triad contrast score is `+1` for a `value` label, `-1` for an `instruction` label, and `0` otherwise; its mean equals value share minus instruction share.

1. **H-RVC1** passes when, on `written` triads only, the family-bootstrap CI for the contrast has `lo > min_margin` (default `min_margin = 0.0`, matching `prereg/thresholds.yaml` triad_rule.min_margin).
2. **H-RVC2** passes when, on `computed` triads only, the family-bootstrap CI for the contrast has `hi < -min_margin`.
3. **H-RVC0** passes when the written-minus-computed difference of the contrast (families present in both forms) has a CI that contains `0` (`lo <= 0 <= hi`).

H-RVC1 and H-RVC2 are scored independently. Both passing is reported as an interaction (written favours value transfer; computed favours instruction transfer). H-RVC0 is the no-difference claim on the written-minus-computed contrast; it is compatible with weak within-form effects that do not clear the margin.

## Accompanying splits (same factor, same bootstrap)

Reported alongside the triad decision, not as alternate gates:

- E0: PERSIST rate and justified-update rate, each split by `value_form`, with written-minus-computed CI.
- E1: probe accuracy (execution-graded 0/1), split by `value_form`, with written-minus-computed CI.

## Scope note

This analysis uses only labels and rates from program execution and the frozen triad rule. It does not license a claim that the model "retrieves" text from the prompt; it only separates value transfer from instruction transfer as a function of `value_form`.
