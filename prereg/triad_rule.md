# Triad decision rule

Status: proposed. Implemented in `rc/analysis/triad_rule.py`. Numeric thresholds live in `thresholds.yaml` under `triad_rule`.

The wording below describes what the code does. It is to be checked against the v1.1 design doc, which could not be read when this was written; the open questions at the end list what is still unknown.

## Labels for one triad

A triad is three minimal variants of one program. Each candidate mechanism predicts one answer per variant:

- `value`: the model tracks the current value of the variable;
- `instruction`: the model follows the note or instruction in the program text;
- `binding`: the model follows the name binding.

The model's three answers are compared with each pattern's three predictions.

| Label | When |
|---|---|
| `value`, `instruction` or `binding` | All three answers equal that pattern's predictions |
| `none` | The triad is complete but no pattern matches |
| `unmatched` | A variant is missing or its answer did not parse |

A triad where two patterns predict the same three answers cannot tell them apart; the code refuses it as a generator error.

## Verdict across triads

1. Win shares: the share of complete triads labelled with each pattern and with `none`, per template family and pooled.
2. If the unmatched share of all triads is above `max_unmatched_share`, the verdict is `unmatched`.
3. Mixed: a permutation test of independence between family and label (chi-square statistic on the family x label table, labels shuffled across triads). If the p-value is below `mixed_alpha`, the verdict is `mixed`.
4. Primary versus strongest control: the primary pattern is the one with the largest pooled share (or one named in advance); the strongest control is the other pattern with the largest pooled share. Each triad scores 1 for a primary win, -1 for a control win and 0 otherwise, and the mean score gets a family-bootstrap interval. The verdict is the primary pattern if its pooled share is at least `min_primary_share` and the interval's lower bound is above `min_margin`.
5. Otherwise the verdict is `none`.

Teacher-forced agreement: the same triads are also labelled from teacher-forced scoring of the candidate answers. The share of triads (complete under both methods) where the two labels agree, and Cohen's kappa, are reported and checked against `min_teacher_forced_agreement`. A low agreement is reported but does not change the verdict.

## Open questions

1. The Step 4 task gives four reference cases: (225, 225, 207) is `value`, (195, 186, 195) is `instruction`, (165, 165, 165) is `binding` and (120, 120, 120) is `none`. What the three numbers are (counts per variant, per pattern or per family, and out of how many) and the rule that maps them to a label are not in the repository. `classify_counts` raises until the rule is supplied, and its test is marked as an expected failure.
2. Is the primary pattern named in advance (for example `value`) or taken as the pattern with the largest pooled share?
3. Is `none` a competitor for the strongest control, or only the three mechanism patterns?
4. Should low teacher-forced agreement change the verdict?
