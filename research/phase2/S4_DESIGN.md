# S4 — Controlled learning dynamics model organism (DESIGN ONLY · PROPOSED)

Status: **PROPOSED · CPU implementation started** (`rc/exp/phase2/s4_organism.py`,
`rc phase2 s4-smoke`). Full scientific runs still require design review / budget.
No GPU.

## Motivation

Isolate post-training dynamics that produce temporary correction then relapse
under controlled data, architecture, and optimization — a model organism for
RQ3/RQ4 without confounding from opaque industrial post-training mixtures.

## Proposed organism

- Tiny transformer (CPU-trainable) with explicit state-tracking task family
  matching exec_status factors (assignment, guard, competing write, consumer).
- Training stages mirroring SFT → preference → RL-style reward on correct
  execution, with controllable pressure to reuse stale assignments.
- Planted / removable circuits for known incorrect computations.

## Dependencies

- S1–S3 methods validated on real Olmo (so organism metrics transfer).
- Toy stack: `rc.toy`, Phase-1 `tiny` fixtures, E4 LoRA tooling patterns.
- Clear mapping from organism observables to Olmo claims (analogy table).

## Risks

- Organism may not share failure modes with Olmo Think.
- Overfitting design to desired narrative (pre-register organism predictions).

## Gate to implement

PI review of: task family, stage schedule, primary endpoints, and analogy
limits. Then a separate budget decision.
