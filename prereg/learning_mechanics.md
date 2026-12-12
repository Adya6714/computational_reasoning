# Learning Mechanics Directions 10 and 12

Status: proposed. Implemented in `rc/analysis/funcmap.py` (Direction 10) and
`rc/analysis/lowrank.py` (Direction 12). Not yet frozen into `prereg/ledger.jsonl`.

These analyses contribute falsifiable instances of Simon, Kunin et al. (arXiv 2604.21691)
Directions 10 and 12 on StaleState-Py E4 arms. Write-ups must say **contributes a
falsifiable instance**. They must never say a direction is **resolved**.

Labels and grades come only from program execution (cue-free recovery, oracle answers).
They are never taken from an LLM. SVD of each LoRA delta is a cheaper stand-in for SPD
(Bushnaq, Braun and Sharkey, arXiv 2506.20790); it does not replace method-3 SPD.

## Ideas

| ID | Claim source | Module |
| --- | --- | --- |
| Direction 10 | Simon, Kunin et al., arXiv 2604.21691 | `rc/analysis/funcmap.py` |
| Direction 12 | Simon, Kunin et al., arXiv 2604.21691 | `rc/analysis/lowrank.py` |

## Hypotheses

| ID | Claim |
| --- | --- |
| H-LM10 | Across BIND / SHUF / NEUTRAL arm pairs (and seeds within an arm), linear CKA and functional correspondence (linear map fit on training operators, cross-model interchange on held-out operators) dissociate: high CKA with low functional score, or the reverse. Only the functional metric tracks which pairs both recover on cue-free stale-note trials. |
| H-LM12 | On the one FULL-BIND seed saved every 2% of steps, the cue-free recovery gain arrives as a step aligned with growth of one dominant LoRA-delta singular component (SVD stand-in for SPD). A smooth rise spread across many components is the informative negative. |

PI's prediction: _(empty; PENDING-PI)_

## Numeric criteria (proposed; PENDING-PI)

Default bootstrap settings follow `prereg/thresholds.yaml` `stats` when intervals are
reported (`alpha = 0.05`, `n_boot` as there, `min_families = 5`). Pairwise Direction-10
scores that are not family-clustered use the fixed operator split declared before the
test read.

1. **H-LM10** passes when both of the following hold on the pre-registered arm/seed pairs:
   - At least one pair shows dissociation under the proposed thresholds in
     `rc.analysis.funcmap.dissociation` (default: `cka_test >= 0.8` with
     `functional_cosine <= 0.3`, or `cka_test <= 0.3` with `functional_cosine >= 0.8`).
   - Across pairs, the absolute Spearman correlation of `functional_cosine` with the
     paired recovery gap (mean cue-free stale accuracy of the two models) exceeds the
     absolute Spearman correlation of `cka_test` with that same gap by a margin
     `min_margin` (default `min_margin = 0.05`, PENDING-PI).
2. **H-LM12** passes when `rc.analysis.lowrank.report_step_alignment` returns
   `aligned=true` on the dense FULL-BIND seed-0 checkpoints with the fixed 200-item
   cue-free recovery slice (`checkpoint_dense.eval_n`), using `window = 1` checkpoint.
   The post-jump mean top singular-value share must be at least the pre-jump mean
   (one component concentrating). Failure modes that still count as an informative
   negative: smooth multi-rank rise (`aligned=false` with no single dominant jump).

`min_margin`, dissociation thresholds, and `window` remain proposed until PI freeze.

## PI prediction

Hypothesis:

_(empty; PENDING-PI)_

## Checkpoint schedule (Direction 12)

Default E4 runs keep `checkpoint_fractions: [0.0, 0.10, 0.25, 0.50, 1.0]`.
One run only — `data_arm: BIND`, `module_arm: FULL`, `seed: 0` — uses
`checkpoint_dense.every: 0.02` in `configs/campaigns/e4_qwen.yaml`.
