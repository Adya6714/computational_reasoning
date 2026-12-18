# Representation analyses (helix, J-lens, MLP neurons)

Status: proposed. Implemented in `rc/repr/`. Not yet frozen into `prereg/ledger.jsonl`.

These analyses ask how the queried variable's value is written in the residual stream and MLP
neuron basis on StaleState-Py items, and whether those coordinates are causally used for
PERSIST versus SWITCH_JUSTIFIED behaviour. Labels and grades come only from program execution
(`rc.analysis.triad_rule`, E0 outcomes). They are never taken from an LLM.

## Ideas

| ID | Claim source | Module |
| --- | --- | --- |
| I1 | Kantamneni & Tegmark, arXiv 2502.00873 | `rc/repr/helix.py` |
| I2 | Gurnee et al., arXiv 2607.15495 | `rc/repr/jlens.py` |
| I3 | Arora et al., arXiv 2601.22594; Anthropic neuron-basis 2026 | `rc/repr/neurons.py` |
| I4 | Prakash et al. lookbacks (ICLR 2026) | `rc/repr/lookback.py` |

Logging prerequisite (E0 one-pass cache): residual stream at every layer at `pos_update`, every
`pos_note_k`, `pos_read`, and `pos_pre_answer`; MLP post-activation neurons at `pos_read` and
`pos_pre_answer`; fp16; 8 MB/item budget (`rc.run.cache.MAX_ITEM_BYTES`). Metrics are unchanged.

### J-lens fit (I2; first-order Gurnee approx)

Per layer we store a `[K, d_model]` matrix of rows. For each target token `k` in a configurable
set (default: digit strings `0`–`9` and first tokens of the integers `0`–`200`), one backward
pass computes

`s_k = sum_{t'} W_U[k] · h_final,t'`

with **no final RMSNorm**, then reads `∂s_k / ∂h_{l,t}` at every layer. Causality gives
`t' >= t` automatically. Each source position `t` is divided by `(T - t)`; rows are averaged
over positions then prompts. Skipping the final norm is a first-order approximation of
Gurnee et al. (arXiv 2607.15495) that keeps the map linear so one VJP covers all layers.
Outer-product residual estimators are not used.

### Attribution pairs

`rc gen e0-items --pairs` writes `pairs.jsonl.zst` alongside the main E0 file: for every
`stale_wrong` item, a twin with `note=none` (identical otherwise) linked by `pair_id`. E0
round-1 balance is unchanged.

## Hypotheses

| ID | Claim |
| --- | --- |
| H-I1a | At mid layers on `pos_read`, the helix fit (T = 2, 5, 10, 100 + linear) explains more residual variance than the shuffled-value control. |
| H-I1b | Helix-subspace patches on E2 triads produce a higher instruction-transfer win share than orthogonal-complement patches of the same rank. |
| H-I1c | The geometric instruction prediction (recipient helix rotated by the donor's update amount) matches the triad_rule `instruction` label more often than a value-copy baseline. |
| H-I2a | On items whose true and stale first digits differ, the J-lens true-minus-stale margin at mid layers is higher on SWITCH_JUSTIFIED trials than on PERSIST trials. |
| H-I2b | The logit-lens baseline (J = I) shows a smaller PERSIST-versus-SWITCH separation than the fitted J-lens at the best mid layer. |
| H-I3a | Ablating the top-k stale-writing MLP neurons at `pos_read` / `pos_pre_answer` reduces the PERSIST rate more than ablating k random neurons. |
| H-I3b | The top-k stale-writing neurons' down-projection vectors have a higher J-lens share on the stale-value first token than random directions. |
| H-I3c | On an E4 LoRA checkpoint, the share of down-projection delta norm on those top-k neurons exceeds the share on k random neurons. |
| H-I4a | At the frozen E2 site, address-only DAS interchange yields a higher `binding` win share (triad_rule) than a matched-rank random subspace. |
| H-I4b | Payload-only DAS interchange yields a higher `value` win share than a matched-rank random subspace. |
| H-I4c | Interchanging address and payload together moves binding and value rates above either subspace alone (or above clean), with family-bootstrap support. |

PI's prediction: _(empty; PENDING-PI)_

## Numeric criteria (proposed; PENDING-PI)

All intervals are family-bootstrap 95% expanded-percentile intervals
(`rc.analysis.stats.family_bootstrap`, `weighting=family` unless noted). Default
`alpha = 0.05`, `n_boot = 4000`, `min_families = 5`. Fewer than 5 families yields no interval and
cannot support a hypothesis.

1. **H-I1a** passes when, averaging over a pre-registered mid-layer band, mean `r2_helix - r2_shuffled` has family-bootstrap `lo > 0` (item-level R² differences clustered by family when multiple items share a family; otherwise site-level mean with a sign check against the PCA baseline reported alongside).
2. **H-I1b** passes when the family-bootstrap CI for (instruction win share under `helix_only`) − (instruction win share under `ortho_only`) has `lo > min_margin` (default `min_margin = 0.0`).
3. **H-I1c** passes when the agreement rate of the geometric instruction prediction with `instruction` labels exceeds the value-copy baseline by a CI with `lo > 0`.
4. **H-I2a** passes when the family-bootstrap CI for (SWITCH_JUSTIFIED mean J-lens margin) − (PERSIST mean J-lens margin) at the pre-registered layer has `lo > 0`. The first-digit filter and its keep-rate are logged (`rc.repr.jlens.filter_first_digit_items`).
5. **H-I2b** passes when the H-I2a contrast for the fitted J-lens exceeds the same contrast for the logit lens by a CI with `lo > 0`.
6. **H-I3a** passes when the family-bootstrap CI for (PERSIST-rate change under top-k ablation) − (change under random-k ablation) has `hi < 0` (top-k reduces PERSIST more). Default `k = 50`.
7. **H-I3b** passes when mean J-share excess over random directions has `lo > 0`.
8. **H-I3c** passes when LoRA delta-norm excess of top-k over random has `lo > 0` (seed-averaged when multiple E4 seeds exist).
9. **H-I4a** passes when the family-bootstrap CI for (binding rate under `address`) − (binding rate under `random_address`) has `lo > 0`.
10. **H-I4b** passes when the family-bootstrap CI for (value rate under `payload`) − (value rate under `random_payload`) has `lo > 0`.
11. **H-I4c** passes when at least one of (binding under `both`) − (binding under `address`) or (value under `both`) − (value under `payload`) has family-bootstrap `lo > 0`, or both exceed clean by CIs with `lo > 0`.

`min_margin`, mid-layer band, and `k` remain proposed until PI freeze.

## PI prediction

Hypothesis:
