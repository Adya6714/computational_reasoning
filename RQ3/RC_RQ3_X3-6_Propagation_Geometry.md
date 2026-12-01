# Experimental Protocol X3-6: Propagation Geometry: How Dependency Structure Shapes Error Spread

- **Status:** design for PI review under RQ3-PI-01. Nothing frozen. Not scheduled.
- **Register position:** MODIFY ("moderator inside PROG-E2"). RQ3-PI-01 keeps it standalone.
  - **Proposal:** the behavioural phase is standalone and cheap; the mechanistic phase reuses X3-1's panel.
- **Maps to:** RQ3 dossier R3-6 / U6, with the in-trace dormant-error question U10 folded in.
- **Links:** RQ1 E4 (dependency representation); RQ2 (dependency resolution).
- **Depends on:** the behavioural phase needs only the gate and the generator; the mechanistic phase needs X3-0 and X3-1.

---

## 0. At a glance

| Item | Content |
|---|---|
| **Claim it would let us make** | "In model M1, an error's downstream reach [falls / does not fall] with the distance at which it is next used and [rises / falls] with fan-out. Distant values are [re-read from text / re-derived from sources / carried latently]. After controlling for difficulty within item, errors [do / do not] also contaminate steps that do not depend on them." |
| **Question** | How far does a wrong value spread, which structural properties of the computation control that, and how is the wrong value carried across distance? |
| **How it serves RQ3** | This is RQ3's "**persist and propagate**" as a function of computation structure, plus the open contradiction about early-vs-late damage (Bansal vs Dissecting Failure Dynamics / FoE) |
| **Benchmarks** | B-DGEN with depth, look-back distance and fan-out dials (Panda-derived look-back k); B-FEXEC for realism |
| **Tools to build** | Grid generator (G1 dials); value-tracking analyser; contamination analyser; path patching on high-fan-out reads (G9) |

---

## 1. Scientific objective

**Background.**
- **Dziri et al.:** errors compound with graph depth (behavioural; independence theory).
- **Panda et al. 2605.00817:** accuracy falls from 63% to 20% from 5 to 95 steps.
- **Bansal et al. (ICML 2026, track uncertain):** amplification factor 3.29 to 7.79; later-injected errors do more downstream damage.
- **ReasoningFlow (EMNLP 2026):** only 14.4% of erroneous steps reach a wrong answer.
- **Dissecting Failure Dynamics / FoE:** decisive errors start early.
- **Xiao et al.:** errors persist latently while disappearing from outputs (multi-turn memory).
- **No mechanistic account** of how structure shapes propagation within one trace.

**Hypotheses.**
- **H6a (distance attenuation):** value-tracking propagation (downstream = f(v′)) declines with write-to-read distance, because distant consumers re-derive rather than re-read.
- **H6b (fan-out):** high-fan-out nodes propagate to more consumers, but each consumer's propagation probability is lower than for fan-out-1 nodes (re-derivation or redundancy).
- **H6c (contamination):** after within-item control of difficulty, steps that do **not** depend on the wrong node show elevated error rates (non-dependent contamination, P3 in the dossier taxonomy).
- **H6d (position, origin vs damage):** natural errors originate disproportionately early, while injected errors cause more downstream damage when inserted late. Both observations hold, and they measure different things (a1a contradiction 1).
- **H6e (dormant errors, U10):** some errors that do not appear downstream in text still bias downstream computation. Their consumers show a logit shift toward f(v′) even when they emit f(v).

**Competing explanations.**
- **Independent compounding:** per-step error probability is constant and independent.
- **Difficulty clustering:** errors co-occur because some items are harder, with no causal cascade.
- **Positional artefacts:** late positions are generally less reliable (context length).

**Intended inference:** structural determinants of propagation in M1; mechanism of long-distance carriage; separation of origin position from damage position.

## 2. Design overview

- **Phase 1, behavioural (standalone):** an orthogonal grid.
  - **Depth to answer:** 1, 2, 4, 6.
  - **Write-to-read distance:** 0, 2, 5, 10 intervening lines (neutral fillers keep the variable count fixed).
  - **Fan-out:** 1, 2, 4.
  - **Injection position:** early, middle, late (same node type).
  - Uses likelihood-matched injections (per X3-2) plus natural events from the grid harvest.
  - Outcome: value-tracking at every downstream node; error rates at non-dependent nodes.
- **Phase 2, mechanistic (reuses the X3-1 panel):** for distant and high-fan-out reads:
  - path patching from consumer heads to W vs to S;
  - P transplant;
  - logit shift toward f(v′) at consumers that emit the correct value (H6e).

## 3. Data and sampling

- **Benchmark:** B-DGEN grid items, derived from Panda's look-back procedures and Kudo's assignment chains; B-FEXEC programs binned by dependency distance and fan-out (from the tracer's def-use graph) for a realism check.
- **Within-item design:** the same base item is instantiated at multiple distances or injection positions where the grid allows.
- **Counts:** per grid cell from power simulation. The grid is large, so Phase 1 uses a fractional-factorial subset pre-declared by the PI.
- **Splits:** discovery for Phase 2 site selection; confirmation for all tests.

**Tools and code to build**

| Tool | Work |
|---|---|
| G1 grid generator | Orthogonal dials; neutral fillers; fan-out wiring; def-use export |
| Def-use extractor for F-EXEC (new, part of G2) | Builds the dependency graph from the trace |
| Value-tracking analyser (new) | For each downstream node, classifies emitted = f(v′), = f(v), or other |
| Contamination analyser (new) | Error rates at non-dependent nodes in injected vs matched clean runs of the same item |
| G9 path patching | Consumer-head path effects to W vs S |

## 4. Controls and baselines

| Control | Alternative it addresses |
|---|---|
| Matched clean run of the same item (no injection) | Difficulty clustering (for H6c) |
| Neutral fillers to vary distance at fixed variable count | Distance confounded with load |
| Position-only control: inject into a node with no dependents at each position | Generic positional unreliability |
| Natural vs likelihood-matched arms | Injection artefacts (X3-2) |
| Independence-model baseline (predicted compounding from per-step error rate) | Tests whether observed propagation departs from independence |

## 5. Measurements

- **Reach:** number and share of downstream nodes equal to f(v′).
- **Value-tracking rate** per consumer, by distance and fan-out.
- **Contamination rate:** error rate at non-dependent nodes, injected minus clean.
- **Origin position distribution** (natural) vs **damage by injection position**.
- **Dormant shift:** consumer logit difference toward f(v′) when f(v) is emitted.

## 6. Analysis plan

- **Primary (H6a):** mixed-effects logistic of value-tracking on distance (pre-declared negative slope), with item random effects.
- **Primary (H6c):** contamination rate, injected vs clean, within item.
- **Secondary:**
  - fan-out (H6b);
  - origin vs damage curves (H6d);
  - dormant shift (H6e);
  - comparison with the independence-model baseline.
- **Mechanistic (Phase 2):** path-effect shares (W vs S) by distance.
- **Visualisation:** reach vs distance and fan-out surfaces; origin vs damage position plot.

## 7. Power and feasibility

- **Missing inputs:** per-cell variance; natural events per cell.
- **Compute [planning assumption]:** 3 to 8 A100-40GB hours behavioural; about +10 for the mechanistic phase.
- **Risk:** grid explosion. Use a pre-declared fractional design.

## 8. Falsification criteria and decision gates

**Pre-checks:**
- G12 gate for Phase 1;
- X3-0 for Phase 2;
- X3-2 decision on injection validity.

| Hypothesis | Supports | Contradicts | Inconclusive |
|---|---|---|---|
| H6a | Negative distance slope, CI < 0 | Slope ≈ 0 (TOST) | |
| H6c | Contamination > 0 within item | ≈ 0 (TOST): errors cluster by difficulty only | |
| H6d | Natural origins early while injected damage is highest late | Same position for both | |
| H6e | Dormant shift > random-site control | ≈ control | |

## 9. Reproducibility checklist

Record:
- grid design and fractional subset;
- generator seeds;
- def-use graphs;
- value-tracking labels;
- matched clean runs;
- path-patching sites.

## 10. Risks and open decisions

- **Grid size vs budget.**
- **Distance manipulation changes prompt length.** Control with fillers and length-matched padding.
- **Overlap with RQ1 E4** (dependency representation). Share the generator; X3-6 measures error spread, E4 measures representation.
- **Register conflict:** moderator inside PROG-E2 vs standalone.

## 11. PI approval checklist

- [ ] Grid factors and the fractional subset
- [ ] Behavioural phase standalone, mechanistic phase via the X3-1 panel
- [ ] H6e (dormant errors) included
- [ ] Contamination measure definition
- [ ] Scheduling relative to the register

## Key references
- Dziri et al. (NeurIPS 2023).
- Panda et al. 2605.00817.
- Bansal, Agarwal & Gangwani (ICML 2026).
- Lee et al., ReasoningFlow (EMNLP 2026).
- Zhu et al. 2604.14528.
- Jiang et al., FoE 2604.02967.
- Xiao et al. 2608.30198.
- Wang et al., PRO 2609.33297.
- RQ3 dossier §3.4, U6, U10.
