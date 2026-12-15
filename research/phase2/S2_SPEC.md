# S2 — Causal computational state selection (PROPOSED)

Status: **PROPOSED**. Budget ceiling ₹400. No freeze. No GPU started.

## Question

Same-checkpoint: which representations are causally used for the generated
answer versus merely available? Distinguish availability (S1) from causal use.

## Design

Controlled counterfactual program pairs with factorial interventions that
independently vary:

- Original value
- Assigned value
- Guard truth
- Variable binding
- Distractor position
- Downstream operation

Programs must require a **new computation** for the correct final output
(e.g. consumer `x+3`), not mere copying of a visible candidate.

## Intervention arms

| Arm | Role |
|---|---|
| Clean recipient | Baseline |
| Clean donor | Baseline |
| Identity / sham patch | Hook fires; tensor unchanged |
| Guard representation patch | Site-specific |
| Assignment representation patch | Site-specific |
| Read-site patch | Site-specific |
| Selected attention output patch | Component |
| MLP output patch | Component |
| Random layer/site controls | Specificity |
| Norm-matched random controls | Specificity |

Require **bidirectional** interventions.

## Measures

- Counterfactual interchange accuracy
- Generated exact-answer changes
- Teacher-forced margin changes
- Correct-state restoration / incorrect-state induction
- LIVE preservation / general degradation
- Transfer to held-out operations and templates

## Splits and controls

- Separate discovery and evaluation families (immutable SHA256).
- Do not claim a unique circuit without specificity controls.
- Instrumentation tests must verify actual tensor changes at valid positions.
- Reuse G1/L1 tests to avoid prior silent head-indexing and tokenizer
  alignment bugs (`rc.exp.phase1.g1`, `tokenizer_align`, head-patch tests).

## Endpoints

| Endpoint | Type |
|---|---|
| Bidirectional interchange accuracy − sham | Primary |
| LIVE preservation under successful DEAD restoration | Primary |
| Transfer to held-out ops/templates | Secondary |
| Random/norm-matched controls | Specificity |

## Reuse

`rc.run.hooks` patch/sham/capture, `rc.exp.e2_interchange.Engine`,
`rc.run.das`, Phase-1 L1 residual patch layers, G1/G2 head instruments.

## Falsification

- Successful decode (S1) but null interchange after controls → availability
  without causal use.
- Interchange succeeds equally at random sites → non-specific effect; no
  localization claim.
