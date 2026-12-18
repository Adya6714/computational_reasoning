# S6 — Independent checkpoint-lineage behavioural replication (DESIGN ONLY · PROPOSED)

Status: **DESIGN ONLY**. No production implementation in this pass.
Cross-lineage (e.g. Tülu 3) was **NO-GO** in Phase-1 closure (download,
tokenizer, new protocol). Revisit only after protocol readiness.

## Motivation

Test whether SFT-history → final assigned relapse generalises beyond Olmo Think
post-training, keeping behavioural claims separate from Qwen mechanisms.

## Design sketch

- Pre-register predictors analogous to P1 M0–M4 on a lineage-specific
  discovery cohort.
- Family-disjoint prospective panels; never pool with Olmo Panel A/B.
- Require tokenizer/digit-alignment audit before any generation spend
  (lessons from Phase-1 AG/L1/G1).

## Dependencies

- Frozen Olmo behavioural effect sizes as *prior expectations*, not as
  evaluation data.
- Cross-lineage feasibility memo: `research/p1/CROSS_LINEAGE_FEASIBILITY.md`.
- Dedicated budget and snapshot preflight.

## Gate to implement

PI approval after: (1) snapshot + tokenizer readiness, (2) protocol draft
with claim boundaries vs Olmo, (3) budget separate from S1–S3.
