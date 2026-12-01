# Experimental Protocol X3-7: Self-Conditioning Dissected: Why Errors in Context Cause More Errors

- **Status:** design for PI review under RQ3-PI-01. Nothing frozen. Not scheduled.
- **Register position:** DR-15 deferred this ("cheap behavioural pilot later"). Kept by RQ3-PI-01 (open conflict).
- **Maps to:** RQ3 dossier R3-7 / U7.
- **Links:** RQ2 (how state is maintained across turns); RQ4 (context hygiene as an intervention).
- **Depends on:** behavioural phase needs only the G12 gate; optional mechanistic phase needs X3-0.

---

## 0. At a glance

| Item | Content |
|---|---|
| **Claim it would let us make** | "Errors already in model M1's context raise later error rates mainly through [corruption of related state / imitation of error frequency or format / commitment to earlier answers], as shown by a 2×2 manipulation of error format and relatedness, and thinking-mode immunity is [real / an artefact of dropping earlier thinking from context]." |
| **Question** | When earlier turns contain errors, why does the model make more errors later, including on steps that do not depend on the earlier ones? |
| **How it serves RQ3** | RQ3's "**propagate**" includes spread to *non-dependent* steps. Sinha et al. (ICLR 2026), Contextual Drag and FoE show the phenomenon but cannot say which mechanism drives it. This decides whether "error persistence" is about state or about style |
| **Benchmarks** | Re-implemented Sinha retrieve-then-compose task (derived); B-DGEN multi-turn variant |
| **Tools to build** | Error-history constructor (new); format-transfer module; multi-turn harness with explicit context logging |

---

## 1. Scientific objective

**Background.**
- **Sinha et al. (ICLR 2026):** injected error histories lower later accuracy, even in models above 200B. Qwen3 thinking models are stable, possibly because earlier thinking traces are dropped (F).
- **Contextual Drag:** wrong drafts in context lower accuracy by about 10 to 20%; telling the model they are wrong does not help (F, partial).
- **FoE:** later solutions inherit errors from the first (F).
- **Snowballing:** commitment to earlier wrong answers (Zhang et al., ICML 2024).
- **No study separates the candidate mechanisms.**

**Hypotheses (mutually distinguishable).**
- **H7-STATE (state corruption):** errors damage the model's state about *related* variables. Prediction: conditioning is stronger when earlier errors involve variables that later steps reuse.
- **H7-IMIT (imitation):** the model imitates the error frequency or style of its history. Prediction: conditioning is stronger when the history's errors are in the model's **own format** than in a foreign format, regardless of relatedness.
- **H7-COMMIT (commitment):** the model maintains consistency with what it has asserted. Prediction: conditioning is concentrated where later steps could contradict earlier answers.
- **H7-THINK:** thinking-mode immunity disappears when earlier thinking traces are kept in context.

**Intended inference:** which mechanism dominates in M1 on these tasks, and whether thinking-mode immunity is a context-hygiene artefact.

## 2. Design overview

- **Unit:** episode (multi-turn task instance), clustered within base items.
- **Factorial:**

| Factor | Levels |
|---|---|
| History error rate | 0%, low, high (Sinha-style) |
| Error format | Self-format (errors written in the model's own sampled style); foreign-format (same wrong values, in a different template or verbalisation) |
| Relatedness | Errors on variables that later turns reuse; errors on unrelated variables |
| Commitment opportunity | Later turns that can contradict earlier assertions; later turns that cannot |
| Thinking | Off; on with earlier thinking dropped (default chat template); on with earlier thinking retained |

- **Outcome:** accuracy at a fixed later turn on steps whose correct inputs are fully available (so any error is caused by conditioning, not by a dependency on earlier wrong values).

## 3. Data and sampling

- **Benchmarks:**
  - **Re-implemented Sinha retrieve-then-compose:** an in-context dictionary, running sums. Planning and knowledge are supplied; only execution is tested.
  - **B-DGEN multi-turn variant:** each turn computes a new chain; some variables recur across turns, for relatedness.
- **Self-format errors:**
  - take the model's own earlier correct turns;
  - replace values with likelihood-matched wrong values (X3-2 method), keeping the model's phrasing.
- **Foreign-format errors:** the same wrong values, re-rendered in a fixed alternative template.
- **Counts:** episodes per cell from pilot variance. Base items crossed with all cells where feasible (within-item).

**Tools and code to build**

| Tool | Work |
|---|---|
| Error-history constructor (new) | Builds multi-turn histories at set error rates, with relatedness control |
| Format-transfer module (new) | Re-renders the same content in self vs foreign format; checks values and length are preserved |
| Multi-turn harness (new) | Applies chat templates; logs exactly what is in context per turn (including whether earlier thinking is kept) |
| G3, G4, G6 | Ground truth and scoring |

## 4. Controls and baselines

| Control | Alternative it addresses |
|---|---|
| 0%-error history at matched length | Long-context degradation (Sinha's clean-history drop) |
| Values identical across format conditions | Format effect confounded with content |
| Length and token count matched across formats | Length effect |
| Later-turn inputs fully supplied | Errors that are really dependency propagation, not conditioning |
| Thinking-retained vs thinking-dropped | The context-hygiene artefact (H7-THINK) |
| Independent majority voting baseline | Whether fresh sampling avoids the effect (Contextual Drag) |

## 5. Measurements

- **Later-turn accuracy** per cell.
- **Conditioning effect:** accuracy(0% history) − accuracy(error history), within base item.
- **Error-copy rate:** share of later errors that reproduce an earlier wrong value (relevant to H7-STATE vs H7-IMIT).
- **Optional mechanistic phase:** attention mass from later steps to earlier wrong values; P-state similarity to earlier error turns.

## 6. Analysis plan

- **Primary:** mixed-effects logistic of later-turn accuracy on error rate × format × relatedness (and commitment), item random effects.
- **Pre-declared contrasts:**
  - format effect at high error rate (H7-IMIT);
  - relatedness effect at high error rate (H7-STATE);
  - commitment effect (H7-COMMIT).
- **Secondary:** H7-THINK (dropped vs retained thinking).
- **Visualisation:** interaction plots.

## 7. Power and feasibility

- **Missing inputs:** effect sizes. Sinha reports large effects at high error rates (figure values not extracted), so a pilot is needed.
- **Compute [planning assumption]:** 2 to 5 A100-40GB hours; long contexts dominate cost.
- **Feasibility:** high (behavioural).

## 8. Falsification criteria and decision gates

**Pre-check:** the 0%-error history replicates Sinha's clean-history baseline pattern (a sanity check of the task re-implementation).

| Pattern | Interpretation |
|---|---|
| Format effect large, relatedness ≈ 0 | Imitation dominates |
| Relatedness effect large, format ≈ 0 | State corruption dominates |
| Commitment effect large | Commitment dominates |
| All three present | Mixed mechanisms; report shares |
| Thinking stable only when earlier thinking is dropped | H7-THINK supported: immunity is context hygiene |
| No conditioning effect at all in M1 | Fails to replicate Sinha in this model; report it |

## 9. Reproducibility checklist

Record:
- history constructor seeds;
- format templates;
- the exact context per turn (logged);
- chat-template version;
- the thinking-retention setting;
- all outputs.

## 10. Risks and open decisions

- **Self-format errors are still edited text** (near-policy). Accepted; this is labelled.
- **Long contexts raise cost** and push replay limits. Cap the number of turns.
- **Overlap with RQ4:** if imitation dominates, context cleaning becomes a candidate intervention.
- **Register conflict:** DR-15 deferred this experiment.

## 11. PI approval checklist

- [ ] Four-way manipulation (error rate × format × relatedness × commitment) or a reduced 2×2
- [ ] Task re-implementations (Sinha task, D-GEN multi-turn)
- [ ] Thinking-retention arm
- [ ] Behavioural-only first; mechanistic phase optional
- [ ] Scheduling relative to DR-15

## Key references
- Sinha, Arun, Goel, Staab & Geiping (ICLR 2026).
- Cheng, Zhu, Zhao & Arora, *Contextual Drag*, 2602.04288.
- Jiang et al., FoE 2604.02967.
- Zhang et al., *Snowball* (ICML 2024).
- Laban et al. (ICLR 2026).
- RQ3 dossier §3.4 (P3), U7.
