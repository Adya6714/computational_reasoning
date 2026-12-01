# Experimental Protocol X3-5: Does the Type of Error Decide Its Fate?

- **Status:** design for PI review under RQ3-PI-01. Nothing frozen. Not scheduled.
- **Register position:** DR-15 deferred this ("thin cells"). Kept by RQ3-PI-01 (open conflict).
- **Maps to:** RQ3 dossier R3-5 / U5.
- **Links:** X3-3 (origin class); RQ1 E5 (staleness and interference); RQ2 (operation selection).
- **Depends on:** X3-0 pass; X3-2 decision on the injection type; G1 error-type traps.

---

## 0. At a glance

| Item | Content |
|---|---|
| **Claim it would let us make** | "In model M1, operation slips are recovered [more / less] often than operand-selection errors and stale-value errors, and the difference is explained by [whether the correct sources remain intact and re-readable / origin class / dependency position]." |
| **Question** | Do different kinds of error (wrong arithmetic, wrong operand, out-of-date value) spread or get fixed at different rates, and why? |
| **How it serves RQ3** | It links RQ3's "how errors **arise**" to "whether they **propagate or are recovered**". The taxonomy in the RQ3 dossier (O2, O3a, O4) predicts different fates; nobody has tested this within one model |
| **Benchmarks** | B-DGEN with planted error-type conditions (the generator defines the type, to avoid circular labels) |
| **Tools to build** | G1 trap templates (main new work); type-specific harvest; likelihood-matched injection per type |

---

## 1. Scientific objective

**Background.**
- Per-type mechanisms exist in separate papers:
  - **stale values:** Guo et al.;
  - **sign and operation slips:** Agarwal et al.; Sun et al.; Nikankin et al.;
  - **binding and operand selection:** Mixing Mechanisms;
  - **domain-specific error signatures:** CRV.
- Dziri et al. separate local, propagation and restoration errors behaviourally.
- **No within-model, cross-type comparison of fate exists.**

**Types (operationally defined by the generator, not by the mechanism):**

| Type | Generator trap | Program definition of the error |
|---|---|---|
| T-OP (operation slip, O4) | Harder operations (carries, multiplication of larger operands) on correct operands | Emitted value ≠ v, although the parents were emitted correctly and the intended operation is correct |
| T-SEL (operand selection, O2) | Two similarly named or recently mentioned variables; the correct operand is the less salient one | Emitted value = op(wrong existing variable, …) for some existing variable |
| T-STALE (stale value, O3a) | Reassignment of a variable before use | Emitted value equals a superseded earlier value of the same variable |

**Hypotheses.**
- **H5a:** T-OP is recovered more often than T-SEL and T-STALE. Reason: after an operation slip, the correct sources remain intact and re-readable (recomputation is available), whereas T-SEL and T-STALE corrupt *which* sources get read.
- **H5b:** the type effect is mediated by the recovery route. T-OP recoveries are mostly R4 (recomputation), while T-SEL and T-STALE recoveries need a disagreement signal (consistency-gating from X3-1).
- **H5c:** the type effect is partly explained by origin class (X3-3). T-STALE is mostly O-NS (per Guo), T-OP mixed.

**Competing explanations.**
- **CE1, position not type:** fate depends on dependency position and error magnitude, not type. Control: match position and magnitude across types.
- **CE2, difficulty not type:** items with traps are harder overall. Control: within-item designs where the same item can produce more than one type.

**Intended inference:** type-level fate differences in M1 on D-GEN, and their mediation by route and origin class.

## 2. Design overview

- **Unit:** event, clustered in items.
- **Factors:** error type (3 levels); error source (natural, from type-targeted harvest; likelihood-matched injection per type if natural yield is low, depending on X3-2); dependency position (depth to answer: matched bands); magnitude band (for T-OP).
- **Outcomes:**
  - behavioural fate (R1, recovered, R6);
  - panel route for recovered events;
  - origin class (X3-3 tests, on a subset).

## 3. Data and sampling

- **Benchmark:** B-DGEN with three trap families; items designed so that two types can occur in the same item where possible (within-item comparison).
- **Harvest:** a separate type-targeted harvest (G7) because trap items differ from X3-1's items. k samples per item from the pilot.
- **Count:** events per type cell set by power simulation for the T-OP vs T-SEL contrast in recovery rate. **The register's "thin cells" concern is real.** If natural yield is too low for a type, fall back to likelihood-matched injection for that type, only if X3-2 supports its validity.
- **Splits:** discovery and confirmation by template.

**Tools and code to build**

| Tool | Work |
|---|---|
| G1 trap templates (new) | Salience-controlled operand-selection traps; reassignment traps with controllable distance; operation-difficulty dial |
| Type labeller (new, program-only) | Assigns T-OP / T-SEL / T-STALE / other from the trace and the executor (checks whether v′ equals an existing variable's value, a superseded value, or neither) |
| G7, G8, G9 | As in X3-1 and X3-2 |

## 4. Controls and baselines

| Control | Alternative it addresses |
|---|---|
| Position and magnitude matching across types | CE1 |
| Within-item multi-type items; item random effects | CE2 (difficulty) |
| Coincidental-match control: v′ that equals another variable's value by chance under T-OP | Mislabelling an operation slip as a selection error |
| No-CoT solvability covariate | Recovery explained by prior competence |
| X3-0 / X3-2 checks | Instrument and injection validity |

## 5. Measurements

- **Recovery rate per type.**
- **Response-route distribution** per type.
- **Origin-class distribution** per type (subset).
- **Propagation depth** (how many downstream nodes follow v′) per type.

## 6. Analysis plan

- **Primary (H5a):** mixed-effects logistic of recovery on type, with position, magnitude and no-CoT solvability as covariates and item random intercepts. Pre-declared contrast T-OP vs (T-SEL ∪ T-STALE).
- **Secondary (H5b):** route distribution by type (multinomial).
- **Secondary (H5c):** origin class by type (shared with X3-3).
- **Robustness:** natural-only vs natural + injected; thinking mode.

## 7. Power and feasibility

- **Missing inputs:** natural yield per type; recovery base rates.
- **Compute [planning assumption]:** 8 to 15 A100-40GB hours (separate harvest per type).
- **Feasibility risk:** the highest of the extensions on yield. A pilot decides whether natural-only is possible.

## 8. Falsification criteria and decision gates

**Pre-checks:**
- X3-0 passed;
- the type labeller's agreement with manual PI audit on a sample is at or above a PI-set level;
- per-type minimum events reached (or the injection fallback approved).

| Hypothesis | Supports | Contradicts | Inconclusive |
|---|---|---|---|
| H5a | T-OP recovery > others, CI excludes 0 after covariates | Equivalence within margin | Wide CI or unmet yields |
| H5b | Type effect shrinks when route is added as mediator | No mediation | |

## 9. Reproducibility checklist

Record:
- trap template versions;
- the labeller version;
- per-type harvest seeds;
- matching rules;
- event IDs;
- panel outputs.

## 10. Risks and open decisions

- **Natural yield per type may be very unequal.** The injection fallback depends on X3-2.
- **Type labels can be ambiguous** (v′ coincidentally equals another variable). The coincidental-match control and an "other" class handle this.
- **Overlap with RQ1 E5** (staleness, interference). Share the trap generator; RQ1 measures representation, X3-5 measures fate.
- **Register conflict:** DR-15 deferred this experiment.

## 11. PI approval checklist

- [ ] Three types and their program definitions
- [ ] Generator-defined types (not mechanism-defined)
- [ ] Injection fallback rule for low-yield types
- [ ] Matching rules (position, magnitude)
- [ ] Scheduling relative to DR-15

## Key references
- Guo et al. 2609.38866.
- Agarwal, Tariq J. & Rajbhar 2611.07478.
- Sun et al. (EMNLP 2025).
- Nikankin et al. (ICLR 2025).
- Gur-Arieh, Geva & Geiger (ICLR 2026).
- Dziri et al. (NeurIPS 2023).
- Zhao et al. CRV 2510.09312.
- RQ3 dossier §3.2.
