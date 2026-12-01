# Experimental Protocol X3-2: Do Injected Errors Behave Like Natural Errors?

- **Status:** design for PI review under RQ3-PI-01. Nothing frozen. Not scheduled.
- **Maps to:** PROG-E4 (DR-09); RQ3 dossier R3-4.
- **Depends on:** X3-0 pass; the X3-1 harvest (events reused).
- **Feeds:** the validity of every injected-error arm in X3-4, X3-5, X3-6 and X3-7, and of most published recovery literature.

---

## 0. At a glance

| Item | Content |
|---|---|
| **Claim it would let us make** | "On the same items and nodes, errors inserted into model M1's trace [do / do not] produce the same mix of propagation, repair, bypass and recomputation as the model's own errors. The gap [shrinks / does not shrink] when the inserted value is drawn from the model's own likely wrong answers." |
| **Question** | Is error injection a valid stand-in for natural failure, and if not, how does it differ mechanistically? |
| **How it serves RQ3** | RQ3 asks how errors *arise* and are *recovered from*. Most of the recovery literature (Lanham, Yee, Kang, Phan, Jia & Mu, Goel, Bansal) uses inserted errors. If inserted errors behave differently, that literature measures the response to an anomaly, not to a natural failure. X3-2 decides which RQ3 evidence counts |
| **Benchmarks** | B-DGEN (core); B-FEXEC mechanistic subset |
| **Tools to build** | G8 likelihood-matched injector (main new work); otherwise reuses X3-1's harvest and panel |

---

## 1. Scientific objective

**Background.**
- **Thought Branches:** off-policy edits have small, unstable effects compared with on-policy resampling (F, partial).
- **Wu et al. 2512.02389:** synthetic injection fails to teach self-correction because of a synthetic-vs-on-policy shift, and models that catch an injected error often reproduce it (A, checked).
- **Yee et al.:** larger (more obvious) injected errors are recovered more (F).
- **Kang et al.:** edited tokens are noticed through attention routing (F).
- **Nobody** has compared response types on matched natural and injected errors.

**Hypotheses.**
- **H2a:** arbitrary injected errors produce more repair-like signatures (R2) and a lower propagation rate (R1) than natural errors at the same node.
- **H2b:** likelihood-matched injections (v′ drawn from the model's own top-k alternatives at that position) are closer to natural errors than arbitrary injections. The gap ordering is: arbitrary > likelihood-matched > natural (≈ 0).
- **H2c:** the difference is mediated by detection of the edit. Attention from consumers to the injected token drops, and forcing clean attention (Kang Exp. 4 style) reduces the gap.

**Competing explanations.**
- **CE1, no difference:** injection is a valid proxy. This is a useful result in itself.
- **CE2, size not policy:** the difference comes from error magnitude, not policy. Test: match |v′ − v| across arms.
- **CE3, context not policy:** the difference comes from the latent state at P. In a natural error, P is consistent with v′; in an injection, P carries v.
  - This is not a confound. It is the mechanism that would explain H2a.
  - The design measures it via a P transplant: inject v′ **and** transplant P from a natural v′ run ("matched-state injection").

**Intended inference:** a validity statement for injection in this model and task family, and the mechanism of any difference.

## 2. Design overview

- **Unit:** (item, node) pair with at least one natural error event from the X3-1 harvest.
- **Arms at the same node of the same item:**

| Arm | Construction | Policy status |
|---|---|---|
| N | Natural error v′ (from harvest) | On-policy |
| L | Likelihood-matched injection: correct run of the same item, W replaced by a value from the model's own top-k at that position (excluding v), teacher-forced | Near-policy text; P carries v |
| L+P | L plus P transplanted from a natural v′ run | Matched-state injection |
| A | Arbitrary injection: random v′ of matched magnitude band (Kang/Yee style) | Off-policy |
| A-large | Arbitrary, large magnitude (Yee's +101 analogue, scaled to D-GEN) | Off-policy, obvious |

- **Magnitude matching:** for each N event, L and A values are chosen with the same |v′ − v| where possible. A-large is the deliberate exception.
- **Measurements per arm:** behavioural outcome (G6); panel response type (G9); attention mass from C to W; resampling reproducibility (G10).

## 3. Data and sampling

- **Benchmarks:** B-DGEN, the same items as X3-1; B-FEXEC mechanistic subset.
- **Items:** those with at least one natural event **and** at least one correct run (needed for L and A).
- **Count:** set by power simulation for the N-vs-A contrast in the propagation rate, from pilot data. Not set here.
- **Splits:** reuse X3-1's discovery and confirmation split.

**Tools and code to build**

| Tool | X3-2-specific work |
|---|---|
| G8 injector | Top-k extraction at the W position in correct runs; sampling v′ from the model's own alternative distribution (excluding v); magnitude matching; logging of the injected token's log-probability under the model |
| G9 panel | Adds the "matched-state" arm (L+P); clean-attention forcing (Kang Exp. 4 analogue) as a mediation probe |
| Arm-pairing table (new) | Links N, L, L+P, A and A-large for each (item, node) |

## 4. Controls and baselines

| Control | Alternative it addresses |
|---|---|
| Same item, same node across arms | Item difficulty and node position |
| Magnitude matching | CE2 (size, not policy) |
| Injected-token log-probability as covariate | Surprise or detectability explains the gap |
| L+P arm | Separates "text policy" from "state consistency" (CE3) |
| A-large | Positive control: should reproduce Yee's magnitude effect (more recovery) |
| Correct-run, no-injection baseline | Normal behaviour at the node |
| X3-0 controls inside G9 | Instrument artefacts |

## 5. Measurements

- **Propagation rate (R1 share)** per arm.
- **Recovered share**, and **response-type distribution** among recovered events (R2, R3, R4, R5, P-latent).
- **Attention mass** from C to W, and the change under clean-attention forcing.
- **Gap metrics:**
  - total variation distance between response-type distributions, arm vs N;
  - difference in propagation rate, arm vs N.
- **Uncertainty:** item-clustered bootstrap.

## 6. Analysis plan

- **Primary:** propagation rate, arm A vs arm N, as a paired within-(item, node) contrast. Mixed-effects logistic with item random intercept.
- **Primary equivalence test:** L vs N. TOST with a PI-set margin. If equivalent, likelihood-matched injection is declared a valid proxy for this setting.
- **Secondary:**
  - ordering test A > L > N on the gap metric;
  - L vs L+P (does matching the latent state close the gap?);
  - mediation via attention mass;
  - A-large positive control.
- **Robustness:** magnitude bands; D-GEN vs F-EXEC; thinking mode.
- **Visualisation:** response-type stacked bars per arm; gap vs injected log-probability.

## 7. Power and feasibility

- **Missing inputs:** natural event count with matched correct runs (from X3-1); per-arm variance.
- **Compute [planning assumption]:** 3 to 6 A100-40GB hours, since it reuses the X3-1 harvest.
- **Feasibility:** high. Most of the cost is the panel per arm.

## 8. Falsification criteria and decision gates

**Pre-check:** X3-0 passed; A-large positive control shows higher recovery than A (otherwise the injection pipeline is suspect).

| Pattern | Interpretation |
|---|---|
| A ≠ N, and L ≈ N (equivalence) | Arbitrary injection is invalid; likelihood-matched injection is valid. **Downstream experiments use L for any injected arm** (proposed) |
| A ≠ N, L ≠ N, and L+P ≈ N | The gap comes from state inconsistency, not text. Matched-state injection is the valid proxy |
| A ≈ N (equivalence) | Injection is a valid proxy here. This weakens the off-policy critique for this task class |
| All arms differ from N, no ordering | Injection is not a valid proxy in any form; RQ3 claims rely on natural events only |
| Wide CIs | Inconclusive; more events needed |

## 9. Reproducibility checklist

Record:
- arm-pairing table;
- top-k lists and the sampled v′;
- injected-token log-probabilities;
- magnitude bands;
- P-transplant donor IDs;
- all panel outputs;
- seeds;
- exclusions.

## 10. Risks and open decisions

- **Few nodes have both natural and correct runs.** Mitigation: raise k samples per item.
- **The model's top-k alternative at W may often be v itself or trivial variants.** Mitigation: exclude v; use top-k by probability mass.
- **"Likelihood-matched" is still teacher-forced.** That is acceptable; this arm is defined that way and is labelled near-policy.
- **Proposed change (needs PI approval):** if L ≈ N, adopt L as the default injection method programme-wide.

## 11. PI approval checklist

- [ ] Five arms (N, L, L+P, A, A-large)
- [ ] Magnitude-matching rule
- [ ] Equivalence margin for L vs N
- [ ] Downstream policy if L ≈ N (adopt L programme-wide)
- [ ] Inclusion of the clean-attention mediation probe

## Key references
- Macar et al., *Thought Branches*, 2510.27484.
- Wu, Kapur, Sahai & Russell 2512.02389.
- Yee et al. 2405.15092.
- Kang et al. 2026.
- Lanham et al. 2307.13702.
- RQ3 dossier §8.1 and F2; 29 Nov register DR-09.
