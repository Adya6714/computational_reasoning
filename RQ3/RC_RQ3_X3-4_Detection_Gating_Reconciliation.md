# Experimental Protocol X3-4: Why Detection Rarely Leads to Correction (Detection-Gating Reconciliation)

- **Status:** design for PI review under RQ3-PI-01. Nothing frozen. Not scheduled.
- **Register position:** DR-15 deferred this. Kept by RQ3-PI-01 (open conflict in the decision log).
- **Maps to:** RQ3 dossier R3-3 / U3.
- **Links:** RQ1 E3 (is correctness attached to the value code?); RQ4 (steering targets).
- **Depends on:** X3-0 pass; X3-1 events; X3-2 result (which injection type is valid).

---

## 0. At a glance

| Item | Content |
|---|---|
| **Claim it would let us make** | "Error signals in model M1 [do / do not] causally gate whether a wrong value is used. Where steering on them works, it is because [the signal is measured at the error step / the decision is written in few layers / …], and where it fails it is because [trace-level signal / redundancy / timing]." |
| **Question** | Several 2026 papers find error signals decodable but useless as levers (Yuan, Goel, Basu, Nwadike, Varma & Singh), while others make them work (Phan, Kumaran, Agarwal). Which conditions explain the difference? |
| **How it serves RQ3** | RQ3 asks when errors are "**detected**, corrected …". This experiment tests whether detection is causally connected to correction, and under what conditions. It is the R7 category (detected, not corrected) made mechanistic |
| **Benchmarks** | B-DGEN (core); X3-1 natural events; likelihood-matched injections (per X3-2) |
| **Tools to build** | Probe suite at three levels (G11); steering module with random and positive controls; redundancy index; timing sweep |

---

## 1. Scientific objective

**Background.**
- **Decodable, not usable:**
  - Yuan 2605.09502: AUROC up to 0.96, five fixes fail (F).
  - Goel 2608.07528: detection above 0.98, failure prediction about 0.5 (F).
  - Basu 2603.18353: fixes mostly break as much as they fix (F).
  - Nwadike 2610.25464 (A).
  - Varma & Singh: verbal corrections decorative (A).
- **Usable:**
  - Phan 2603.16331: critique vector steering helps (A/F).
  - Kumaran 2604.22271: causal rescue of detection (A).
  - Agarwal 2611.07478: sign-error steering 13/14 on Llama-70B; Phi-4 unsteerable because of redundancy (A, checked).
- **Candidate explanations from those papers:**
  - (E1) **signal level:** a trace-level signal (last token) vs a step-local one at the error position;
  - (E2) **timing:** validation happens before the result is encoded (Bertolazzi, the validation gap);
  - (E3) **redundancy:** the decision is written across many layers (Agarwal);
  - (E4) **off-policy contrast artefact:** directions fitted on injected-vs-clean contrasts index "anomaly present" (Phan's setup).

**Hypotheses.**
- **H4a (signal level):** step-local error directions measured at W or C are causally upstream of recovery when recovery occurs; trace-level directions are not.
- **H4b (redundancy):** steering success decreases with the number of layers that carry the wrong decision (redundancy index).
- **H4c (timing):** steering is effective only within a layer and position window at or before the readout of the value, not after.
- **H4d (contrast artefact):** directions fitted on arbitrary-injection contrasts transfer poorly to natural events; directions fitted on natural events do transfer.

**Competing explanation (null):** error signals are purely diagnostic in this model (Yuan's conclusion). Every steering condition then performs at the level of random directions.

**Intended inference:** which (if any) of E1 to E4 explains the usable-vs-unusable split *in one model and task*, with controls.

## 2. Design overview

- **Unit:** event (natural or likelihood-matched injected), clustered in items.
- **Factors:**

| Factor | Levels |
|---|---|
| Direction source | Step-local at W; step-local at C; trace-level (last token); Nguyen-style final-step probe; Phan-style difference of means (injected-and-recovered vs clean) |
| Fit population | Natural events; arbitrary injections; likelihood-matched injections |
| Steering position / timing | Before W (P); at W; at C; after C (several tokens later) |
| Steering layer band | Early, mid, late (chosen on discovery) |
| Strength α | Sweep within natural activation range (dose) |
| Event redundancy index | Continuous (Section 3) |

- **Outcome per steered event:**
  - rescue (wrong → correct);
  - break (when applied to a correct run: correct → wrong);
  - value-tracking change at C.

## 3. Data and sampling

- **Benchmarks:**
  - B-DGEN items and X3-1 natural events;
  - likelihood-matched injections at the same nodes (X3-2 arm L);
  - arbitrary injections (arm A) only for fitting the H4d contrast.
- **Redundancy index per event (new measure):**
  - the number of layers at W or C whose single-layer residual patch from the matched correct run shifts the consumer output toward f(v) by more than a threshold;
  - plus the joint-vs-single patch ratio (direct vs total effect).
  - This adapts Agarwal's "written across ~15 layers" observation.
- **Splits:**
  - discovery: direction fitting, layer bands;
  - confirmation: steering tests.
  - Separate items for each fit population, to stop leakage.

**Tools and code to build**

| Tool | Work |
|---|---|
| G11 probes | Directions at W, C and trace-level; Nguyen-style probe; Phan-style difference of means; control tasks; text-only baseline (Villuri) |
| Steering module (new) | Adds α·u at chosen (layer, position); natural-range α; norm-matched random directions; orthogonal-complement control |
| Redundancy index script (new) | Per-layer and joint patch scans on each event |
| Positive-control steering task | A planted feature with a known causal direction (e.g. a sign/operator direction on D-GEN replicating Agarwal-style sign flips) to show the steering pipeline works |

## 4. Controls and baselines

| Control | Alternative it addresses |
|---|---|
| Norm-matched random directions, same layer and position | Any perturbation rescues |
| Orthogonal-complement steering | Effect is in the direction, not the magnitude |
| Break rate on correct runs | "Fixes" that are just answer-flipping noise |
| Prompting baseline (restate-and-check instruction) | Steering is no better than asking |
| Resampling baseline from the same prefix | Steering is no better than resampling |
| Positive-control steering task | A steering null caused by pipeline failure |
| Text-only probe baseline | Directions read surface features (Villuri) |
| Difficulty and no-CoT solvability covariates | Probes index difficulty |

## 5. Measurements

- **Net rescue** = rescues − breaks (per 100 events), per condition.
- **Specificity:** net rescue vs the random-direction condition.
- **Dose-response** over α.
- **Probe AUROC** per direction (for interpretation only, not as the outcome).
- **Redundancy index** per event.

## 6. Analysis plan

- **Primary H4a:** net rescue, step-local vs trace-level directions, at matched norm and best band (confirmation split). Mixed-effects model with item random effects.
- **Primary H4b:** logistic regression of rescue on redundancy index (pre-declared negative slope).
- **Secondary:**
  - H4c timing curve;
  - H4d transfer matrix (fit population × test population);
  - comparison with prompting and resampling baselines.
- **Multiple comparisons:** many direction × position × layer cells. Max-statistic permutation in discovery; only the pre-declared contrasts are confirmatory.
- **Visualisation:** net-rescue heatmap (direction × position); rescue vs redundancy.

## 7. Power and feasibility

- **Missing inputs:** event counts per population; rescue variance; how many events have high vs low redundancy.
- **Compute [planning assumption]:** 4 to 8 A100-40GB hours (steering sweeps).
- **Risk:** if rescue is rare everywhere, only the null (CE) can be supported. Equivalence tests are needed.

## 8. Falsification criteria and decision gates

**Pre-checks:**
- X3-0 passed;
- the positive-control steering task works;
- the X3-2 decision on the injection type is in hand.

| Pattern | Interpretation |
|---|---|
| Step-local > trace-level with CI, and rescue falls with redundancy | Reconciles the literature: E1 and E3 explain it |
| Steering works only in a window before readout | E2 (timing) |
| Directions fitted on arbitrary injections fail on natural events; natural-fitted ones work | E4 (contrast artefact). Phan's critique vector may index anomaly |
| All conditions ≈ random (equivalence) **and** the positive control works | Error signals are diagnostic only in M1 (Yuan's result replicated with stronger controls) |
| Positive control fails | No interpretation. Fix the pipeline |

## 9. Reproducibility checklist

Record:
- direction vectors and fit splits;
- α grid;
- positions and layers;
- random-direction seeds;
- redundancy scans;
- rescue and break counts per event.

## 10. Risks and open decisions

- **Many cells, few events:** pre-declare 2 to 3 confirmatory contrasts only.
- **Steering may change behaviour frequency, not error repair** (Venhoff). Value-tracking at C is required as the outcome, not verbal markers.
- **Overlap with RQ4:** a successful steering condition is a candidate fix. RQ4 owns generalisation and compute-matched comparison.
- **Register conflict:** DR-15 deferred this experiment. It needs a scheduling decision.

## 11. PI approval checklist

- [ ] Hypotheses H4a to H4d and the confirmatory contrasts
- [ ] Redundancy index definition
- [ ] Positive-control steering task
- [ ] Net rescue (rescues − breaks) as the primary outcome
- [ ] Equivalence margin for the null
- [ ] Scheduling relative to DR-15

## Key references
- Yuan et al. 2605.09502.
- Goel et al. 2608.07528.
- Basu et al. 2603.18353.
- Nwadike et al. 2610.25464.
- Varma & Singh (NeurIPS 2026 workshop).
- Phan et al. 2603.16331.
- Kumaran et al. 2604.22271.
- Agarwal, Tariq J. & Rajbhar 2611.07478.
- Bertolazzi et al. 2502.11771.
- Villuri et al. 2609.04582.
- Venhoff et al. 2506.18167.
