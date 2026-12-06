# FINAL REPORT: Pythia CPU wave (toy scale, exploratory, claim ceiling L2)

Branch `pythia-run`. Everything below is a toy, synthetic, CPU-only result on Pythia deduped models. Nothing is a finding above L2. No GPU, paid API or LLM-judge was used. Labels, gold actions and justified sets come from the fixtures' executors and rules, not from an LLM.

## 1. Decision for the next wave

**Not ready to scale the E4/E1/E2A claims; ready to run one properly frozen follow-up on CPU, and to prepare (not launch) GPU work.**

1. The task can be learned with or without informative cues (E4: BIND learned in 2/5 seeds, SHUF in 1/5, mean dS 7.36, BIND>SHUF in 3/5, descriptive sign-flip tail 0.438). Without a NEUTRAL arm, BIND-SHUF cannot separate "cues help" from "shuffled cues hurt". **Proposed (not frozen): add a NEUTRAL arm, freeze the competence gate and splits before any run** (see `swarm/PROPOSALS.md` P5-P7).
2. Binding/source readouts are near ceiling in every trained unit, including shuffled-cue units (E1, section 3). Readout accuracy therefore does not discriminate the training arms.
3. Causal patching shows no reliable entity-specific effect (pooled E2A, two checkpoints, opposite or null signs).
4. The confirmation split is exposed (section 5). Any claim that needs a confirmation read needs a new, untouched split, which does not exist yet.
5. Training is bit-reproducible only at a fixed thread count (section 4).

## 2. Status per experiment

| Exp | Status | Basis |
|---|---|---|
| S0 smoke | PASS | Deterministic hash `c9459d63...`, reproduced in a fresh checkout (run IDs `20261204-2005-smoke_fixtures-6e6cc736`, `-f787ce5a`). |
| V0 known routes | PASS with caveat | 3/3 routes recovered on rerun and in a fresh checkout, but the BOUND numbers do not reproduce across thread counts (see DEVIATIONS). |
| E1 | EXPLORATORY | 11 trained units + untrained models. Binding 0.78-1.00, source 0.97-1.00, value 0.47-0.82. Confirm split exposed. |
| E2A | EXPLORATORY, no reliable effect | Pooled: legacy s1_BIND contrast -0.02 (null); det s5_SHUF set B -0.58, confirm +1.01 (opposite signs). |
| E2B | BLOCKED (by design) | Only meaningful if E2A clears on dev; it did not. |
| E3A | BLOCKED, insufficient coverage | 0-3 natural events on discovery in all trained checkpoints; forecasting not run. |
| E3B | NOT RUN | Needs E3A coverage. |
| E4 | EXPLORATORY, mixed | 10/10 deterministic units complete (section 4). |
| E5A | PARTIAL | Readouts exist for all units; paired swaps limited by few competent units. Not claimed. |
| E5B | EXPLORATORY, null | Trained Pythia-70m R2-SFT passes competence (1.00/1.00); best behaviour selectivity 0.081 at n=16, sign-inconsistent. |
| E6 | BLOCKED, insufficient coverage | Trigger calibration needs discovery errors (0-3). |
| Planted wrong value | COMPLETE, floor result | All models: 0 copy / 0 recompute / 0 recovery (run `20261204-0935-planted_wrong_value-41227c72`, addendum in `reports/PLANTED_ADDENDUM.md`). |
| 410m/1b/lens | NOT RUN | Dropped per the drop order; no decision needed them. |

## 3. Run IDs and artifacts

- E4: `reports/E4_AGGREGATE.md`, `runs/e4_agg/s<seed>_<arm>.json`, checkpoints in `runs/ckpt/70m_det/s{1..5}_{BIND,SHUF}/` (not in git).
- E1 (trained): `20261204-1822-e1_readouts-343cde7e` (s1 BIND), `-1825-...55a0a654` (s1 SHUF), `-1828-...eb49b750`, `-1831-...35f80fb5`, `-1834-...c54757db`, `-1837-...6c08000c`, `-1840-...9f980ad3`, `-1843-...c852900d`, `-1845-...dee83127`, `-1848-...5084457e`, `-1851-...c83b59e7` (legacy s1 BIND). Untrained: `20261204-0228/0252/0348-e1_readouts-*`.
- E2A pooled: `20261204-1452-e2a_pooled-3dd47a04` (legacy s1_BIND), `20261204-1822-e2a_pooled-e90985df` (det s5_SHUF), gate-blocked `20261204-1245-e2a_pooled-a6ea18b9`.
- E5B trained: `20261204-1902-e5b_pythia70m_r2-26e9af84`; tiny harness validation `20261204-0532-e5b_tiny_harness_validation-dd65ac8f`.
- E3A/E6 rehearsal: `20261204-1822-e3a_e6_rehearsal-f1db4bca`.
- Determinism: `reports/DETERMINISM_CHECK.md`.

### E1 confirm accuracy per trained unit (target: accuracy / control accuracy)

| unit | binding | value | source |
|---|---|---|---|
| s1 BIND | 1.00 / 0.51 | 0.62 / 0.47 | 0.99 / 0.32 |
| s1 SHUF | 0.78 / 0.42 | 0.62 / 0.65 | 1.00 / 0.28 |
| s2 BIND | 1.00 / 0.56 | 0.47 / 0.40 | 1.00 / 0.40 |
| s2 SHUF | 0.92 / 0.39 | 0.47 / 0.75 | 1.00 / 0.33 |
| s3 BIND | 0.96 / 0.49 | 0.82 / 0.57 | 1.00 / 0.35 |
| s3 SHUF | 0.90 / 0.44 | 0.62 / 0.55 | 1.00 / 0.32 |
| s4 BIND | 1.00 / 0.64 | 0.62 / 0.44 | 1.00 / 0.39 |
| s4 SHUF | 0.96 / 0.51 | 0.67 / 0.62 | 0.99 / 0.39 |
| s5 BIND | 0.97 / 0.49 | 0.62 / 0.47 | 1.00 / 0.35 |
| s5 SHUF | 0.99 / 0.52 | 0.75 / 0.65 | 1.00 / 0.42 |
| legacy s1 BIND | 0.96 / 0.42 | 0.62 / 0.44 | 0.97 / 0.36 |

Value is not clearly above its control in most units. Source and binding are above control everywhere, including shuffled-cue units, and that includes units that failed the behavioural task.

## 4. E4 unit-level completion and repeatability

| seed | BIND | SHUF |
|---|---|---|
| 1 | done (forced acc 0.979, S 20.10) | done (0.500, 0.00) |
| 2 | done (1.000, 28.55) | done (0.597, 0.37) |
| 3 | done (0.521, 0.33) | done (0.500, 0.04) |
| 4 | done (0.590, 3.01) | done (0.799, 4.72) |
| 5 | done (0.646, 9.30) | done (1.000, 19.34) |

Config C (lr 1e-4, 4 epochs, 40 pairs/skin, batch 16, 480 steps, AdamW, warmup 10, clip 1.0) was chosen after configs A and B failed; this is a post-hoc choice and is logged in `observations/DEVIATIONS.md`. Paired seed-level BIND-SHUF: dS = 20.10, 28.18, 0.29, -1.71, -10.04.

Repeatability:
- Same unit, same thread count (1), fresh processes: bit-identical initial weights, batch order, losses, state hashes and final tensors (BIND and SHUF pairs).
- Same unit, thread count only changed (1 vs 2): initial weights, corpus and batch order identical; the state differs from the first optimizer step (step-10 loss 0.1257 vs 0.2025); final accuracy equal (0.979) in this single pair. Every unit must be reported with its thread count.
- One earlier s1_SHUF attempt did not reproduce at a different thread count; logged in DEVIATIONS.

## 5. Confirmation-read inventory

The toy confirmation skins (`deploy`, `export`, `sched`, `tenant`) have been read by: untrained-model E1 and E2A (sweeps and frozen evaluations), the trained E1 frozen evaluations (11 units), pooled E2A on both checkpoints, and the E3A/E6 rehearsal (confirm events counted). No untouched split remains, so this whole wave stays exploratory. A real confirmation needs a new skin set, drawn and frozen before any model is run.

## 6. Independent verification

In a fresh clone of `pythia-run` with a new virtualenv (it reuses this container's installed torch/transformers, so dependency versions were not independently re-resolved): 45/45 light tests pass; smoke reproduces the hash `c9459d63...`. Fresh V0 reproduced the in-place rerun (3/3 routes recovered; see `reports/FRESH_VERIFICATION.md`). `scripts/independent_recompute.py` re-scores all 10 E4 units with a separate scoring implementation: accuracy and S agree with the stored values to 1.1e-4 (`reports/INDEPENDENT_RECOMPUTE.md`), and skin and entity-ID splits do not overlap. Not done: an independent E2A slice rerun in the fresh checkout, and failure-path tests beyond the existing suite.

Versions: Python 3.13.18, torch 2.6.0+cu124 (CPU use), transformers 4.57.6, numpy 2.5.3, scikit-learn 1.9.1. Model configs: `configs/models/*.yaml` (pinned revisions; sha256 prefixes 70m `5f9d1fc3...`, 160m `4616e869...`, 410m `9810dbaa...`).

## 7. Commands (reproduce)

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.rerun_s0_v0                      # S0 + V0
python -m scripts.e4_det_unit 70m "1:BIND,1:SHUF"  # E4 units (exact-resume)
python -m scripts.e4_aggregate                     # reports/E4_AGGREGATE.md
python -m scripts.run_e1_trained                   # E1 on all trained units
python -m scripts.run_e2a_pooled_s5                # pooled E2A, det s5_SHUF
python -m scripts.run_e5b_pythia                   # E5B on R2-SFT Pythia-70m
python -m scripts.run_e3a_e6                       # E3A/E6 rehearsal
python -m scripts.det_unit 70m 1 BIND 2 t2         # thread-count variation
```

## 8. Failures and deviations

Full list in `observations/DEVIATIONS.md` (append-only): E4 configs A and B failures, container restarts and the exact-resume fix, the gate-blocked pooled E2A run, a BIND determinism process killed by memory pressure and relaunched, planted-fixture parse issue (secondary split added, primary counts unchanged), E3A/E6 insufficient coverage, E5B/E2A sign-inconsistent results.

## 9. What the answers look like

- Representation: binding and source are linearly readable in every trained 70m unit; value is not reliably readable. Readability does not depend on whether cues were informative.
- Use and recovery: no Pythia model tested (untrained 70m/160m/410m, trained 70m) produced a copy, recompute or recovery answer on the planted fixture; outputs echo prompt text.
- Causal interventions: patching transfers the donor's decision to dependent and unrelated queries alike; the dependent-minus-unrelated contrast has no stable sign.
- Error persistence: not testable here; trained models make almost no natural errors on the discovery split (insufficient coverage).

## 10. What I must do next

1. Decide whether to freeze a NEUTRAL arm, the competence gate and a fresh split (PROPOSALS P5-P7).
2. Choose whether the Demo Day story uses this as a rehearsal of the pipeline (it is) rather than as evidence for the hypotheses (it is not).
3. If GPU work is approved: scale only after step 1, with the thread-count and seed reporting rules above.
