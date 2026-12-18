# S5 — Mechanism-informed reliability intervention (DESIGN ONLY · PROPOSED)

Status: **DESIGN ONLY**. No production implementation until S1–S3 review.
Budget not authorized.

## Motivation

RQ4: can interventions targeted at causal computational-state failures improve
reliability beyond generic fine-tuning or output suppression?

## Candidate intervention classes (proposed)

1. Representation-targeted: patch / train to restore correct-state features at
   S2-validated sites.
2. Suppression-targeted: reduce causal effect of assigned-error features while
   monitoring LIVE preservation.
3. Routing / compensating: train alternative computation paths; test whether
   stale computations remain available (interchange after intervention).

## Dependencies

- S1 decodability maps; S2 causal sites; S3 developmental diagnosis (A–E).
- Negative steering Phase-1 result (adverse DEAD margins; LIVE failure) as a
  **cautionary prior** — not a template to repeat without redesign.
- Separate discovery / evaluation families; LIVE/DEAD joint endpoints.

## Primary proposed endpoints (when authorized)

- DEAD relapse risk reduction with LIVE preservation
- Persistence of stale-state availability under interchange
- Transfer across templates/consumers

## Gate to implement

Require written diagnosis from S1–S3 (which of A–E dominates) and an explicit
intervention that matches that diagnosis. Reject symptom-only output shaping
as the sole arm.
