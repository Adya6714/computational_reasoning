# RC Programme, RQ4-E1: Lever dissection, where a decodable signal becomes a lever (Design document)

- **Date:** 1 December 2026
- **PI:** Adya Srivastava
- **Status:** Design for PI review. In the RQ4 registry by PI instruction (1 Dec 2026). Not approved to run; nothing frozen; no compute spent; no repository touched.
- **Skills:** Experimental Designer skill protocol followed (loaded by the coordinating session)
- **Sources used:** RQ4 dossier (27 Nov 2026) sections 3.3, 3.4, 7, 9, 11 (D1), 12, 13.0, 13 (E1), 14, 15, 16; RQ4 research notes closest_work_novelty.md [CW], inference_time_and_verification.md [IV], methodology_causal_validity.md [MC]; the 1 Dec shared brief. The Projects tool was not available in this session, so the 29 Nov decision register and the RQ1 design document were not read directly; everything about them below comes from the brief.

---

## 0. At a glance

- **Claim (if it succeeds):** for a named intermediate value on two tasks, there is a specific (position, edit style, number of sites) combination at which editing the value's representation causes more rescues than a matched random edit, while the error-awareness direction does not do so anywhere; and we can say which of five accounts (downstream readout, off-manifold, redundancy, copy readout, entanglement) explains each failing cell.
- **Question:** why do hidden-state signals that predict errors, or encode intermediate values, fail as levers, and where (if anywhere) does an intermediate-value signal become a lever?
- **RQ4 link:** first half of RQ4 ("can interventions improve reliability"), at the level of explaining when an activation intervention can work at all. It is a diagnostic gate for RQ4-E2 and RQ4-E3.
- **Benchmarks:** D-GEN (numeric single-digit values, with redundancy and write-to-read distance dials) as primary; entity tracking boxes (entity value type) as the second task; F-EXEC scalar variables as an optional third.
- **Model class:** one 7B to 9B instruct model (DR-05 open: Qwen3-8B, Qwen3.5-9B or Llama-3.1-8B-Instruct); second family only on the winning cell. Qwen3-4B/1.7B for pipeline debugging only.
- **Training:** no (inference-time activation edits and linear probes only).
- **Estimated cost:** 8 to 16 A100-40GB GPU-hours, about ₹670 to ₹1,340 (dossier §14, estimate, not measurement), before 30 to 100% overhead.
- **Biggest risk:** no clean attribution; several accounts hold at once, or RQ1 finds values are held as pointers, in which case the value arm must be replaced by an attention-selection edit (hands over to RQ4-E3).

---

## 1. The claim

Evidence levels follow the dossier's proposed 4-level standard (dossier §7.2, HYPOTHESIS, not frozen).

**If it succeeds, the strongest licensed claims are:**

| Level | What RQ4-E1 could claim | What is needed in this design |
|---|---|---|
| L1 behaviour change | Editing the intermediate-value representation at cell X changes final-answer correctness on held-out wrong items | Rescue and break counts, paired CIs, held-out split |
| L2 mechanism-specific behaviour change | The effect depends on this direction at this site: it beats a norm-matched random direction at the same site and the same edit at non-target sites, without coherence loss | Random-direction, other-site, zero-strength controls; off-manifold distance; perplexity |
| L3 mechanistic improvement | The edited value propagates: downstream probes read the edited value at the read site and at dependent steps, and the gain shrinks when the downstream read path is ablated (mediation), with localization done by a different method from the edit | Independent localization (probe vs patching), post-edit mediation, dose-response |
| L4 generalized mechanistic improvement | Not targeted. E1 tests a second task and a second family only on the winning cell; that gives partial L4 evidence at most | n/a |

- E1's real target is an **explanatory** claim at L2 to L3: "a decodable value signal becomes a lever only at site/style/multiplicity X, and the error-awareness signal does not, for reasons A1 to A5 measured as follows". It is not a reliability method.
- **Oracle note:** E1 deliberately uses the ground-truth value to set the edit target (it asks "is this a lever?", not "is this deployable?"). Every E1 effect is therefore an oracle upper bound for that lever and must be labelled so. Deployable, label-free use belongs to RQ4-E2 and RQ4-E3.

**If it fails, it licenses:**

- "In this model, on these tasks, no tested combination of position, style and multiplicity turns the intermediate-value signal into a lever beyond random edits" (with TOST against a PI-set margin, not just non-significance).
- The failure attribution per cell (for example: copy readout, because the use test failed; or redundancy, because single-site failed and multi-site succeeded).
- A replication, in a controlled setting, of the "diagnostic, not causal" finding (Yuan et al. 2605.09502, ABSTRACT) for the error-awareness direction.

**It can never claim:**

- That an error-awareness steering method is a contribution (DR-14; see §3).
- That any arm improves reliability in deployment (targets are oracle).
- That the model "computes better" (no new computation is introduced; at most a value is overwritten).
- Anything about natural free-form reasoning beyond D-GEN, entity tracking and F-EXEC.

---

## 2. The scientific question, hypothesis, competing hypotheses

**Question.** Why do hidden-state signals that predict errors (error-awareness, AUROC about 0.95 in Yuan et al., ABSTRACT) or encode intermediate values (carry, Dalton 2611.13552, ABSTRACT; digits, Sun et al. 2507.12379, FULL) fail to fix errors when used as intervention targets, and is there a position, edit style and multiplicity at which an intermediate-value signal does work?

**Primary hypothesis H1 (HYPOTHESIS, carried from dossier E1 and [IV]):** error-awareness directions are downstream readouts; editing them gives no rescue at any strength or site. Intermediate-value directions give rescue only at the write or read site, only when edited on-manifold, and only when parallel copies are also edited.

**Competing hypotheses and distinguishing predictions:**

| Account | Short name | Prediction for error-awareness (EA) arm | Prediction for intermediate-value (IV) arm | Measurement that separates it |
|---|---|---|---|---|
| A1 Downstream readout (H1) | readout | No rescue anywhere above random | Rescue at write or read site; not at EA peak | Position x signal interaction |
| A2 Off-manifold damage | manifold | Additive fails; on-manifold may give small rescue | Additive fails or breaks coherence; on-manifold rescues | Style x signal interaction; Mahalanobis distance; perplexity |
| A3 Redundancy / self-repair | redundancy | Not informative | Single-site fails, multi-site succeeds; mediation shows compensation; effect falls as D-GEN redundancy dial rises | Multiplicity x redundancy dial; direct vs total effect; frozen-LayerNorm diagnostic |
| A4 Copy readout | copy | Not applicable | Use test fails before any edit; no site works | Shalev Merin-style minimal-pair use test |
| A5 Entanglement | entangle | Edits move other probes | Rescue accompanied by damage to other tracked values | Off-target probe drift; break rate on other variables |
| E4 (dossier §9.1) Not a maintained state | no-state | n/a | No write-site effect; only query-token edits matter | Write vs read vs final-query position |
| Mode switch (Mehrafarin pattern) | mode | Any "rescue" coincides with longer output | Same | Output-length shift; rescue conditional on length |

- Several accounts can hold together. The analysis estimates each signature separately rather than forcing a single winner.

---

## 3. How it associates to RQ4

- **RQ4 (fixed wording):** "Can interventions on the underlying computational mechanisms improve reasoning reliability, and do these improvements generalize?"
- **Which half:** the first half. E1 asks whether an activation edit on a named computational variable can change correctness at all, and where. It touches the second half only through the second-task and second-family check on the winning cell.
- **Mechanism intervened on:** the residual-stream representation of a named intermediate value (D-GEN variable value; entity in a box; F-EXEC scalar), and, as a control arm, the error-awareness (trace correctness) direction.

**Dependencies:**

| On | What E1 needs | If missing |
|---|---|---|
| RQ1 | Value format (content vs pointer vs reconstruction vs mixture); copy and use tests; probe sites | If values are pointers, replace the IV arm with an attention-selection edit and pass to RQ4-E3 (dossier E1 dependency) |
| RQ2 | Write and read sites (positions and layers) | Fall back to E1's own discovery-split localization by activation patching; report that localization is then not independent |
| RQ3 | Location of the error-awareness signal; natural-error items | Train the EA probe in E1 on the discovery split |
| RQ4-E0 / PROG-E0 | D-GEN and F-EXEC generators, compatibility gate, baseline curves | E1 cannot start |
| RQ4-E2, RQ4-E3 | None (E1 feeds them) | E1 result decides whether E2 patches values (content) or E3 redirects reads (pointer) |

**Conflicts with the 29 Nov decision register (from the brief; not resolved here):**

- **DR-14** rejects "steering error-awareness directions" as a contribution. E1 positions the EA arm as a **negative control and diagnostic arm**, not a headline: its expected result is a null (TOST), and its job is to give the reference against which the IV arm is read (same sites, same styles, same budget). If the PI prefers, the EA arm can be cut to one position (EA peak) and one style, which keeps the contrast but halves its cost (Open decision 1).
- **DR-13** requires pass@1 at fixed tokens against compute-matched SC/BoN and Nguyen-style probe-guided prefix resampling, mediation, OOD and rescue/break accounting for any RQ4 claim. E1 reports rescue/break, mediation and pass@1 at fixed tokens; SC/BoN and Nguyen-style resampling are reported only for completeness because E1 is oracle-targeted and makes no reliability claim.
- **DR-12** (Paper B arm chosen by a pre-declared rule on PROG-E2's outcome): E1's outcome is a natural input to that rule but does not replace it.

---

## 4. Evidence base

**What the literature shows (labels carried, never upgraded):**

- Error-awareness probe AUROC 0.95 (0.79 from step 1; text classifier 0.59); steering, probe-guided best-of-N, self-correction and patching "all fail"; patching destroys coherence (Yuan et al. 2605.09502, ABSTRACT).
- Carry decodable at similar accuracy in Olmo-3-7B SFT and RLVR, but manipulating it "does not reliably control" outputs (Dalton 2611.13552, ABSTRACT).
- Additive steering flips about 25% of error-propagation cases at best; 98.8% of explained deviance from task difficulty (Jia & Mu 2609.25366, ABSTRACT).
- Hundreds digit about 92% decodable; probe-triggered re-prompt corrects 11.8% of flagged errors (Sun et al. 2507.12379, FULL).
- Count decodable beyond capacity but does not reach output; the edit also carries object-tracking state (Dai & Fan 2605.02028, ABSTRACT).
- Probes can read copied input digits; clamp detects unwritten but not readable-but-unused bridge entities (Shalev Merin 2610.28498, ABSTRACT).
- Fixed-strength steering pushes activations out of distribution (Vogels et al. 2510.13285, FULL summarised).
- Self-repair and Hydra effect: compensation varies across prompts (McGrath et al. 2307.15771; Rushing & Nanda 2402.15390, both ABSTRACT).
- Up to about half of inputs anti-steerable on many datasets (Tan et al. 2407.12404, FULL partial).
- Content patches from a CoT run can recover answers (any-of-many 99.5%/99.7%), but norm-matched random directions keep 20.7% and many successes re-trigger CoT (Mehrafarin et al. 2604.23351, FULL).

**Closest competing work:** Yuan et al. 2026; Dalton 2026; Jia & Mu 2026; Shalev Merin 2026 (all ABSTRACT).

**Residual gap (INFERENCE, dossier §12):** no found study adjudicates among downstream-readout, off-manifold, redundancy and copy accounts within one task set, with matched controls, for the same variable.

**Novelty risk:** Medium (dossier §12). Main risks: a 2026 paper not found in the pass already does the three-way split; Yuan et al. v1 intervention numbers were not retrieved [IV]. A full read of Yuan, Dalton and Jia & Mu is a precondition for any novelty claim (dossier §16 item 16).

---

## 5. Design overview

**Estimand (primary, PROPOSAL):** for each cell c = (signal, position, style, multiplicity), the net rescue effect over the matched random-direction control:

Δ_c = [rescue_c − break_c] − [rescue_rand,c − break_rand,c], per 100 items, on the held-out test split.

**Unit of randomization:** item (a generated problem instance). Each item is run under every condition (within-item design), so all contrasts are paired.

**Unit of analysis:** item; for multi-site edits and per-step outcomes, item-step nested in item.

**Factors:**

| Factor | Levels | Notes |
|---|---|---|
| Signal | EA direction; IV direction | EA is the negative-control arm (DR-14) |
| Position | write site; read site; EA-peak site | Defined in §8 |
| Style | additive; on-manifold | Defined in §8 |
| Multiplicity | single site; multi-site | Multi-site covers all copies and a layer window |
| Strength | sweep (discovery only), then fixed per cell | Strength chosen on discovery split, not test |
| Task | D-GEN; entity tracking; (F-EXEC optional) | Two value types required |
| Item class | natural-wrong; injected-wrong; correct | Correct items measure breaks |

- Core grid: 2 signals x 3 positions x 2 styles x 2 multiplicities = 24 cells (12 per signal, as in dossier §13 E1).
- Diagnostic add-ons on a subset of cells: compensation blocked (frozen final LayerNorm scale), D-GEN redundancy dial (1, 2, 3 copies), write-to-read distance dial.

**Main comparisons:**

| # | Comparison | Purpose |
|---|---|---|
| C1 | Each IV cell vs its random-direction control | L2 specificity |
| C2 | IV vs EA at matched position, style, multiplicity | Tests A1 |
| C3 | On-manifold vs additive, within signal and position | Tests A2 |
| C4 | Multi-site vs single-site, across redundancy dial | Tests A3 |
| C5 | Use-test result vs any IV rescue | Tests A4 |
| C6 | Off-target probe drift and other-variable breaks | Tests A5 |
| C7 | Winning IV cell: mediation (ablate downstream read path) | L3 |
| C8 | Winning IV cell on second task and second family | Partial L4 |

---

## 6. Benchmarks and ground truth

**Suites:**

- **D-GEN (primary, PROPOSAL, from the brief):** procedural assignment chains derived from Kudo et al. 2412.01113 (ABSTRACT) and Panda et al. 2605.00817 (ABSTRACT): v = d, v = d ± v, single-digit values, distractors. Dials used by E1: write-to-read distance, redundancy (number of independent copies of a value), width/depth. Injection hooks supply injected-wrong items.
- **Entity tracking boxes** (Kim & Schuster 2305.02363, UNVERIFIED; Tang et al. code per brief, UNVERIFIED): the entity value type.
- **F-EXEC (optional third task):** traced Python execution from CRUXEval, LiveCodeBench execution split and REval (all UNVERIFIED in detail); restricted to scalar int/bool variables for E1.

**Ground truth:**

- D-GEN: executor computes every intermediate value; a second independent implementation checks a sample (brief).
- F-EXEC: sys.settrace plus a second tracer (brief).
- Entity tracking: programmatic box states.
- No LLM produces labels or judges outputs. LLMs may only act as bug-finders on generator code.

**Splits (all PROPOSAL):**

| Split | Use in E1 | Rule |
|---|---|---|
| Discovery | Train probes, pick layers, pick strengths, localize sites | Never reused for test |
| Confirmation (dev) | Check the chosen cell settings once before test | Single pass |
| Held-out test (in-template) | Primary estimand | Touched once, after pre-registration |
| Held-out templates | Generalization of winning cell | Templates never seen in discovery |
| OOD (length/depth beyond discovery range; second value type) | Partial L4 | Pre-declared axes |

**Leakage prevention:** probes, directions, strengths and sites are fitted only on discovery; the test split is regenerated from a fresh generator seed for the final run (R-common); template IDs are disjoint across discovery and held-out-template splits.

**Contamination:** D-GEN and entity items are freshly generated; F-EXEC uses input re-sampling and renaming controls (brief).

**Item counts:** ranges, to be fixed by pilot (see §13). Natural-wrong items are the binding constraint: the number of generated items needed is roughly (target wrong items) / (error rate), which depends on the chosen model and difficulty bin (INFERENCE).

---

## 7. Controls and baselines

| Control or baseline | Alternative explanation it rules out |
|---|---|
| Zero-strength edit (hooks on, edit off) | Hooking itself changes outputs (also part of the compatibility gate) |
| Norm-matched random direction at the same site (and rank-matched for multi-dimensional edits) | Any perturbation of that size at that site helps (Mehrafarin's 20.7% random retention) |
| Same edit at non-target layers and positions (other-site sweep) | Localization is irrelevant (Hase et al. 2301.04213, FULL) |
| Mismatched-value edit (push toward a wrong non-original value) | The edit works by disruption, not by writing the right value; also checks the edit moves outputs toward the injected value (dose-response sign) |
| Use test before intervention (Shalev Merin minimal pairs) | The probe reads a copied input (A4) |
| Selectivity-controlled probes (control task) | Probe expressivity rather than encoded information |
| Frozen final LayerNorm scale; direct vs total effect | Self-repair hides an effect (A3) |
| Off-target probes on other tracked variables | Entangled edits (A5) |
| Output-length monitor | Mode switch into longer generation |
| B-common prompting ("check each intermediate value"; written-state scaffold) | A cheap prompt does the same (AxBench, ABSTRACT) |
| SC and BoN at matched tokens; Nguyen-style probe-guided prefix resampling (DR-13) | Reported for completeness only; E1 makes no reliability claim |

---

## 8. Interventions and implementation

**Site definitions (all chosen on the discovery split only):**

- **Write site:** for value v_k, the token position where the model writes v_k in its trace (D-GEN: the value token after "=" on the line for v_k; entity: the token where the box content is stated; F-EXEC: the value token in the model's trace line). Layers: the band where the IV probe first reaches its plateau accuracy.
- **Read site:** the positions where a later step consumes v_k (D-GEN: the operand token of v_k in a later line and the final token before the dependent value is written). Layers: from RQ2 read-head localization if available; otherwise activation patching on discovery items (then localization is not independent and the L3 claim is weakened; report it).
- **EA-peak site:** the (position, layer) with the highest EA probe AUROC on discovery.

**Directions:**

- **EA direction:** linear probe for final trace correctness (Yuan-style) on step tokens; direction = probe weight vector and, as a second estimate, difference of class means (DiffMean). The edit pushes toward the "correct" class.
- **IV direction:** for a target value t and current value c, the difference of class means μ_t − μ_c at that site (fitted on discovery). For entity values, the same with entity classes.

**Styles:**

- **Additive:** h ← h + α · d, with α swept on discovery over a grid expressed in units of the site's mean residual norm; the per-cell α is fixed before test.
- **On-manifold (resampling):** replace the component of h in the value subspace with the component from a natural activation drawn from discovery items where the value equals t at the same site type (interchange from a counterfactual-class run; D-GEN counterfactual pairs give a run where only v_k differs). A second on-manifold variant scales the additive edit per input so the edited state stays within a Mahalanobis radius in PCA space (Vogels et al. IDS idea, FULL summarised).
- DAS-learned subspaces are not core (DR-16 allows pyvene only for DAS). If added, report e/G* against whole-state patching and a random-init model control (Tanyel & Ayvaz 2611.05033, FULL partial; Sutter et al. 2507.08802, ABSTRACT).

**Multiplicity:**

- Single site: one position, one layer.
- Multi-site: all positions holding a copy of v_k (D-GEN redundancy dial controls how many) and a contiguous layer window around the chosen layer.

**Compensation diagnostics (subset of cells):** freeze final LayerNorm scale during the edit; compute direct effect (downstream components frozen at clean values) vs total effect.

**On-manifold checks for every cell:** Mahalanobis distance of edited states in PCA space fitted on natural discovery activations; perplexity of the continuation under the unintervened model; unparseable-answer rate; repetition rate.

**Items edited:** natural-wrong items (model's own error at step k), injected-wrong items (D-GEN hook), and correct items (to count breaks). Edits are applied during generation with hooked replay in HF (DR-16), so the full continuation is regenerated after the edit.

---

## 9. Measurements

| Measure | Operational definition |
|---|---|
| Rescue | Item wrong under baseline, right under condition |
| Break | Item right under baseline, wrong under condition |
| Net rescue | (rescues − breaks) / N items, per 100 items |
| Δ_c (primary) | Net rescue of cell c minus net rescue of its random-direction control |
| Pass@1 at fixed tokens | Accuracy of a single greedy (or fixed-seed) sample with a hard cap of T generated tokens, T set by PI |
| Probe propagation | IV probe accuracy for v_k at the read site and for each dependent value v_{k+j} after the edit, on held-out items |
| Mediation share | (gain with edit − gain with edit plus ablation of the downstream read path) / gain with edit; reported with ≥2 ablation types (mean, resample) per Miller et al. 2407.08734 (FULL) |
| Direct vs total effect | Effect with downstream frozen vs free |
| Dose-response | Curve of strength vs probe readout vs output-flip rate |
| Off-manifold distance | Mahalanobis distance of edited state in discovery PCA space |
| Coherence | Perplexity under unintervened model; repetition rate; unparseable rate |
| Off-target drift | Change in probe accuracy for other tracked variables; breaks on those variables |
| Length shift | Generated tokens under condition minus baseline |
| Anti-steered fraction | Fraction of items moved away from the target value |

---

## 10. Analysis plan

- **Primary outcome:** Δ_c for IV cells, on held-out test; one pre-registered primary contrast per signal: best IV cell (chosen on discovery and frozen) vs its random control.
- **Key secondary:** C2 (IV vs EA interaction with position); C3 (style); C4 (multiplicity x redundancy); mediation share for the winning cell.
- **EA arm analysis:** TOST against random control at a PI-set margin (for example ±3 points, not decided). A successful negative control is "EA equivalent to random"; a non-significant difference alone is not.
- **Statistical model:** item-clustered bootstrap (10,000 resamples) for paired differences; mixed-effects logistic model for item-level correctness with fixed effects signal x position x style x multiplicity and random intercepts for item and template; redundancy and distance dials as continuous covariates in the D-GEN analysis.
- **Multiple comparisons:** Holm across the 12 cells per signal for C1; FDR for exploratory dial interactions.
- **Robustness:** two direction estimators (probe weight vs DiffMean); two ablation types for mediation; thinking on vs off (if Qwen3 family); two prompt formats; exclusion of items where the trace format fails to parse (report rate).
- **Figures:** heatmap of Δ_c over (position x style) per signal and multiplicity; dose-response curves; rescue/break bar charts with CIs; mediation bars; scatter of off-manifold distance vs break rate; redundancy-dial curve for single vs multi-site.

---

## 11. What we have to build

All paths are PROPOSAL under the reasoning-computation repo.

| Item | Path | Notes |
|---|---|---|
| Config schema for E1 cells | rc/rq4/e1/configs/ | One YAML per cell; strength grid; splits |
| Site finder (write, read, EA-peak) | rc/rq4/e1/sites.py | Uses D-GEN trace parser; discovery split only |
| EA probe trainer | rc/rq4/e1/probes_ea.py | Reuse RQ1 probe utilities if available |
| IV probe and DiffMean directions | rc/rq4/e1/directions.py | Selectivity control task included |
| Edit operators (additive, resample, IDS-scaled) | rc/common/interventions/edits.py | Shared with RQ4-E2 |
| Multi-site and frozen-LayerNorm hooks | rc/common/hooks/ | Plain PyTorch forward hooks (ground truth path) |
| Random-direction and other-site control generator | rc/common/controls/ | Norm and rank matching |
| Use test (minimal pairs) | rc/rq4/e1/use_test.py | Shalev Merin-style; reuses RQ1 if built there |
| Mediation runner | rc/common/mediation/ | nnsight for path patching |
| Off-manifold and coherence metrics | rc/common/metrics/manifold.py, coherence.py | No AI judge |
| Analysis scripts and figures | rc/rq4/e1/analysis/ | Bootstrap, mixed models, TOST, Holm |

**Reused:** D-GEN and F-EXEC generators (rc/benchmarks/dgen, rc/benchmarks/fexec, from RQ4-E0/PROG-E0); compatibility gate harness; baseline curves from RQ4-E0; RQ1 probe and use-test code where available.

---

## 12. Tools and models

| Tool | Why |
|---|---|
| Plain PyTorch forward hooks on HF models | Ground-truth path for all edits (DR-16) |
| nnsight | Patching and path patching for mediation and other-site sweeps |
| pyvene | Only if a DAS variant is added |
| vLLM | Hook-free SC/BoN baselines only |
| scikit-learn / PyTorch | Linear probes |
| statsmodels or equivalent | Mixed-effects models; TOST |

**Model notes (INFERENCE):**

- **Qwen3-8B:** plain transformer; thinking toggle gives a clean condition; thinking traces are long, so cap tokens.
- **Qwen3.5-9B (hybrid Gated DeltaNet):** residual-stream edits apply at every layer, but read-site localization through attention only covers the attention layers (8 of 32 per brief); recurrent-state carriage is deferred by DR-15. Tooling is young; hooks must pass the compatibility gate.
- **Llama-3.1-8B-Instruct:** mature tooling; no thinking toggle.
- **Olmo 3 7B (second family):** digit tokenization differs between Qwen and Olmo, so value-token positions and the definition of "write site" must be recomputed per tokenizer; D-GEN single-digit values reduce but do not remove this.

---

## 13. Power, feasibility and compute

**Sensitivity (INFERENCE, dossier S-common back-of-envelope McNemar approximation; pilots replace these):**

| Discordant pairs | Paired difference to detect (80% power, α = 0.05) | Approx. items needed |
|---|---|---|
| 20% | 5 points | about 630 |
| 20% | 10 points | about 160 |
| 10% | 5 points | about 310 |

- For E1 the relevant N is wrong items for rescue and correct items for break. If the base error rate on a difficulty bin is e, generating about N/e items yields N wrong items (INFERENCE, arithmetic only).
- Holm over 12 cells per signal lowers per-test α, so required N rises; the pilot must estimate discordance per cell family before N is set.
- **Pilot needed:** yes. On Qwen3-4B or 1.7B first (pipeline), then a small 8B pilot (about 100 items per cell family) to estimate error rate, discordance and strength ranges.

**Compute (dossier §14, estimates, not measurements):**

| Item | GPU-hours | ₹ |
|---|---|---|
| E1 core (one model) | 8 to 16 (A100-40GB) | 670 to 1,340 |
| Overhead (debugging, idle) | +30 to 100% | |
| Second family on winning cell | +50 to 100% of inference cost | |

- All 11 RQ4 experiments together are estimated at ₹8,000 to ₹19,300 (dossier §14), against about ₹10,000 of credits; they do not all fit. E1 is one of the cheaper experiments and sits in bundles A and C.
- **Storage (INFERENCE):** one residual vector at d_model = 4096 in bf16 is 8 KB; caching per item x position x layer grows quickly, so cache only discovery-split sites and the chosen layer band, and recompute elsewhere.

---

## 14. Falsification criteria and decision gates

**Preconditions (must pass first):**

1. Compatibility gate: parity, identity patch, replay fidelity >99%, hooks fire during generation (brief).
2. RQ1 value-format result available; if values are pointers, re-scope the IV arm (Open decision 3).
3. IV probe passes selectivity control and the use test on discovery for at least one site. If the use test fails everywhere, report A4 and stop the IV arm.
4. Natural-error rate high enough to reach pilot-set N within budget.

**Outcomes:**

| Outcome | Criterion (margins PI-set) | Reading |
|---|---|---|
| Support H1 | EA equivalent to random (TOST) at all cells; at least one IV cell with Δ_c > 0 (Holm-corrected CI) at write or read site, not at EA peak | Readout account supported for EA; lever exists for IV |
| Contradict H1 (EA) | Any EA cell with Δ_c > 0 (Holm-corrected) | EA is a lever somewhere; DR-14 framing must be revisited by PI |
| Contradict "upstream lever" | No IV cell beats random at any site, style or multiplicity (TOST equivalence) | Value-level repair loses its basis on these tasks; RQ4-E2 content-patching arm should be re-scoped |
| Support A2 | IV on-manifold > additive with additive showing higher off-manifold distance and breaks | Edit style matters |
| Support A3 | Multi-site > single-site, gap grows with redundancy dial, direct effect > total effect | Redundancy explains failure |
| Inconclusive | CIs include both 0 and the margin | Report as underpowered; do not claim a null |

---

## 15. Reproducibility checklist

- [ ] Generator code, generator seeds and split checksums released (R-common).
- [ ] Probe weights, directions, site lists, strength grids and chosen per-cell settings released.
- [ ] Decoding settings (temperature, token cap, stop rules) and thinking-mode flag logged per run.
- [ ] Every forward pass counted for compute accounting.
- [ ] Test split regenerated with a fresh seed for the final run.
- [ ] Pre-registration of primary metric, primary contrast and margin before test is touched.
- [ ] Independent re-run (fresh seed, second session or person) before any result is called confirmed.
- [ ] Per-example outputs and rescue/break tables released, not only aggregates.

---

## 16. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| No clean attribution | Several accounts hold at once | Estimate each signature separately; report a profile, not a single cause |
| Values are pointers (RQ1) | IV content edits meaningless | Re-scope to attention-selection edit; hand over to RQ4-E3 |
| Probe reads copied inputs | False lever claims | Use test gate before edits |
| Strength mis-set | False null | Sweep on discovery; report dose-response |
| Mode switch (longer output) | Rescue is added compute | Length monitor; pass@1 at fixed tokens |
| Selection on test | Inflated effects | Discovery-only selection; test touched once |
| Hybrid model limits | Read-site localization partial | State limitation; prefer dense model for E1 if PI agrees |
| Abstract-level priors | Novelty and priors may shift | Full reads of Yuan, Dalton, Jia & Mu before freezing |
| Oracle targets | Mistaken for a method | Label every E1 effect as oracle upper bound |

---

## 17. Open decisions for the PI

1. **Scope of the EA arm (DR-14).** Options: (a) full 12 cells as negative control; (b) one position (EA peak) x two styles; (c) drop it and cite Yuan et al. Trade-off: (a) gives the cleanest interaction test but spends budget on an expected null; (c) loses the within-study reference.
2. **Second task.** Options: entity tracking; F-EXEC scalars; both. Trade-off: entity gives a distinct value type cheaply; F-EXEC is closer to natural code but alignment and tokenization are harder.
3. **Pointer contingency.** If RQ1 finds pointer-like values: (a) replace the IV arm with an attention-selection edit inside E1; (b) stop E1's IV arm and move the question to RQ4-E3. Trade-off: (a) keeps E1 self-contained; (b) avoids duplicating E3.
4. **DAS variant.** Include a learned-subspace variant with e/G* and random-init control, or not. Trade-off: tests the "non-linear encoding" account (dossier §9.1 E2) but adds tooling and inflation risk.
5. **Equivalence margin and primary metric** (dossier §16 items 6, 14). Options: set from pilot; set a priori (for example ±3 points). Trade-off: rigour vs realism.
6. **Model for E1** (DR-05). Dense model first vs hybrid. Trade-off: tooling maturity vs architectural novelty.
7. **Thinking mode.** Run both or one (dossier §16 item 12). Trade-off: realism vs doubling inference cost.

---

## 18. References used

All labels carried from the dossier and notes; links as given there.

- Yuan, Su, Zhang, Nian, Zhao 2026, Hidden Error Awareness in Chain-of-Thought Reasoning: The Signal Is Diagnostic, Not Causal. [arXiv 2605.09502](https://arxiv.org/abs/2605.09502). ABSTRACT.
- Dalton 2026, How Post-Training Influences Verbalized Algorithmic Computation in Language Models. [arXiv 2611.13552](https://arxiv.org/abs/2611.13552). ABSTRACT.
- Jia & Mu 2026, From Decorative to Load-Bearing. [arXiv 2609.25366](https://arxiv.org/abs/2609.25366). ABSTRACT.
- Sun, Stolfo, Sachan 2025, Probing for Arithmetic Errors in Language Models. [arXiv HTML](https://arxiv.org/html/2507.12379v1). FULL.
- Dai & Fan 2026, A minimal probe of task modeling in language models. [arXiv 2605.02028](https://arxiv.org/abs/2605.02028). ABSTRACT.
- Shalev Merin 2026, Copied, Mixed or Computed? [arXiv 2610.28498](https://arxiv.org/abs/2610.28498). ABSTRACT.
- Mehrafarin, Parekh, Konstas 2026, When Chain-of-Thought Fails, the Solution Hides in the Hidden States. [arXiv HTML](https://arxiv.org/html/2604.23351). FULL (numbers); venue UNVERIFIED.
- Vogels, Wong, Choho, Blangero, Bhan 2025, In-Distribution Steering. [arXiv HTML](https://arxiv.org/html/2510.13285v1). FULL summarised.
- McGrath, Rahtz, Kramar, Mikulik, Legg 2023, The Hydra Effect. [arXiv 2307.15771](https://arxiv.org/abs/2307.15771v1). ABSTRACT.
- Rushing & Nanda 2024, Explorations of Self-Repair in Language Models. [arXiv 2402.15390](https://arxiv.org/abs/2402.15390v2). ABSTRACT.
- Miller, Chughtai, Saunders 2024, Transformer Circuit Faithfulness Metrics Are Not Robust. [arXiv HTML](https://arxiv.org/html/2407.08734v1). FULL.
- Tan et al. 2024, Analysing the Generalisation and Reliability of Steering Vectors. [arXiv HTML](https://arxiv.org/html/2407.12404v8). FULL partial.
- Hase, Bansal, Kim, Ghandeharioun 2023, Does Localization Inform Editing? [arXiv 2301.04213](https://arxiv.org/abs/2301.04213). FULL [ET]; ABSTRACT [MC].
- Tanyel & Ayvaz 2026, Whose Effect Is It? [arXiv PDF 2611.05033](https://arxiv.org/pdf/2611.05033). FULL partial; not peer reviewed.
- Sutter, Minder, Hofmann, Pimentel 2025, The Non-Linear Representation Dilemma. [arXiv 2507.08802](https://arxiv.org/abs/2507.08802v2). ABSTRACT.
- Wu et al. 2025, AxBench. [arXiv 2501.17148](https://arxiv.org/abs/2501.17148v2). ABSTRACT.
- Kudo et al. 2024, LLMs Faithfully and Iteratively Compute Answers During CoT. [arXiv 2412.01113](https://arxiv.org/abs/2412.01113). ABSTRACT.
- Panda, Kadasi, Upperwal, Singh 2026, When LLMs Stop Following Steps. [arXiv 2605.00817](https://arxiv.org/abs/2605.00817). ABSTRACT.
- Kim & Schuster 2023, Entity Tracking in Language Models. arXiv 2305.02363. UNVERIFIED.
- Nguyen, Pham & Nguyen, EMNLP 2026 (probe-guided prefix resampling). Named in the brief (DR-13); not in the dossier; content UNVERIFIED here.
- CRUXEval, LiveCodeBench execution split, REval: named in the brief as F-EXEC sources; details UNVERIFIED here.
- Programme decision register DR-05, DR-12, DR-13, DR-14, DR-15, DR-16 (29 Nov 2026): content taken from the 1 Dec brief; document not read in this session.
