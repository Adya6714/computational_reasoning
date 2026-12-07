# Triad decision rule

Status: proposed. Implemented in `rc/analysis/triad_rule.py`. Numeric thresholds live in `prereg/thresholds.yaml`.

## Labels for one triad

Inputs per triad: observed outputs `o = (o_D1, o_D2, o_D3)` after patching the recipient with each donor, and the oracle predictions `pred[r] = (p_D1, p_D2, p_D3)` for each rival `r` in `{value, instruction, binding, none}`.
Label = `r` if `o == pred[r]` exactly (all three); if no rival matches all three, label = `"unmatched"`.
Distinctness (Step 4) guarantees the four predicted triples differ, so at most one label matches.
Every scored triad must include a same-value, different-update donor pair (`D1` versus `D2`); without it, `value` and `instruction` cannot be separated.

Unit test (worked example): `pred = {value: (225, 225, 207), instruction: (195, 186, 195), binding: (165, 165, 165), none: (120, 120, 120)}`;
`o = (225, 225, 207) -> value`; `o = (195, 186, 195) -> instruction`; `o = (165, 165, 165) -> binding`; `o = (120, 120, 120) -> none`; `o = (225, 186, 120) -> unmatched`.

## Verdict across triads (runbook S4.5 and design_v1.1.md G1)

1. For each triad, take the recipient's free-generation output after patching with `D1`, `D2`, and `D3` (held-out operator).
2. Label the triad `value`, `instruction`, `binding`, or `none` if all three outputs equal that rival's predictions; otherwise `unmatched`.
3. Win share per pattern = labelled triads / all scored triads, computed per family, then averaged over families.
4. Primary pattern = the largest win share. It passes if its family-bootstrap advantage over the strongest control (self-swap, sham, random median, non-candidate site) has a 95% interval above zero (`lo > 0`).
5. `mixed` if a family x pattern permutation test gives `p < 0.05` and at least two patterns each win in at least 25% of families.
6. `none beats control` if no pattern passes step 4 and step 5 does not hold.
7. The teacher-forced version (margin of each pattern's string versus `none`) is reported alongside and must agree in sign with the free-generation label.
8. `tau` and unsettled thresholds (`max_unmatched_share`, `min_primary_share`, `min_teacher_forced_agreement`) remain `null` (`PENDING-PI`) in `prereg/thresholds.yaml` until PI freeze.
