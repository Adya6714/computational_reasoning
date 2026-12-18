# Developmental ordering across Olmo Think stages

status: proposed

Source: docs/design_v1.1.md (C2 baseline; E3B / S9.8 Olmo stage replay). Analysis code:
`rc/analysis/developmental.py`. This file is not frozen; do not append to `prereg/ledger.jsonl`
until the PI signs.

## Checkpoints (public, not randomized)

Training order on Hugging Face (verified 2026-12-08):

| Order | Stage | Config | HF id |
| --- | --- | --- | --- |
| 1 | SFT | `configs/models/olmo3-7b-think-sft.yaml` | `allenai/Olmo-3-7B-Think-SFT` |
| 2 | DPO | `configs/models/olmo3-7b-think-dpo.yaml` | `allenai/Olmo-3-7B-Think-DPO` |
| 3 | RLVR | `configs/models/olmo3-7b-think.yaml` | `allenai/Olmo-3-7B-Think` |

Weight `revision` stays `RESOLVE_AT_GPU` until the first GPU pin. Tokenizer revisions are pinned
for CPU digit and Step-2 alignment checks. Requires `transformers >= 4.57.0`.

## Digit tokenization (Olmo tokenizer)

Unlike Qwen3 (one token per digit), Olmo's GPT-2 BPE encodes whole integers as single tokens on
the probed set (`"40"`, `"75"`, `"100"`, `"225"` each -> 1 token). Same-width integer swaps
therefore keep per-line token counts. A 12-family / 36-triad probe under the Olmo tokenizer had
**0% align rejections** (5 collision rejections only). Step-2 alignment is accepted for Olmo;
pools used for Olmo runs should still be generated with `--model-config` pointing at an Olmo
YAML so manifests record the Olmo tokenizer revision.

## Hypotheses (proposed)

H-D1 (competence): Each stage passes the same E0 band used for Qwen (clean accuracy, stale
persist, justified update), or the stage is reported as failing G0 and excluded from mechanistic
claims.

H-D2 (readability before use): Across SFT -> DPO -> RLVR, the first stage where E1 probe accuracy
(family mean) exceeds the readability threshold precedes the first stage where E2 primary-pattern
win share exceeds the use threshold. Operationally: per family,
`lag = index(first E2 above use) - index(first E1 above read)`; family-mean lag has bootstrap 95%
CI with lower bound >= 0, and the share of families with lag >= 0 is reported.

H-D3 (descriptive component signature): If a later stage shows cue-free recovery / triad wins that
an earlier stage lacks, the E5 component signature (when available) is reported as descriptive
only; stages are not a randomized arm contrast.

Default thresholds (PENDING-PI): E1 readability `0.5`; E2 use `0.25` primary-pattern share.
Site for E2: Qwen G1 layer mapped by `layer / num_layers` into Olmo's 32 layers, plus local sweep
offsets `{-2,-1,0,1,2}` (`configs/campaigns/olmo_e2_dev.yaml`).

## PI prediction

(empty — fill before any Olmo test-family read)

- Predicted ordering (H-D2):
- Predicted winning E2 pattern at RLVR (value / instruction / binding / mixed / none):
- Notes / limits:

## Dry-run cost (CPU estimate, no spend)

From `rc.analysis.developmental.dry_run_cost` defaults and campaign YAML budget blocks:

| Job | Hours (est.) | Rs with 18% GST (est.) |
| --- | --- | --- |
| E0 x 3 checkpoints | 7.5 | ~890 |
| E2 mapped sweep (±2) | 3.5 | ~347 |
| E2 three-checkpoint replay | 4.0 | ~475 |
| **Total** | **15.0** | **~1,712** |

Replace with measured timings before any JarvisLabs spend. No GPU, cloud, or paid API in this
prereg file's engineering path.
