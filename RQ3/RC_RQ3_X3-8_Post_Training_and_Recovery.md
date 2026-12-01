# Experimental Protocol X3-8: How Reasoning Post-Training Changes the Response to Errors

- **Status:** design for PI review under RQ3-PI-01. Nothing frozen. Not scheduled.
- **Register position:** "Paper C" (stage checkpoints), deferred by DR-15 and DR-20. Kept by RQ3-PI-01 (open conflict).
- **Maps to:** RQ3 dossier R3-8 / U8.
- **Links:**
  - RQ1 E6 (representation across training);
  - RQ4 (training regime as an intervention);
  - the 25 Nov "Direction K".
- **Depends on:** X3-0 and X3-1 succeeding on the primary model; the Olmo 3 tooling gate.

---

## 0. At a glance

| Item | Content |
|---|---|
| **Claim it would let us make** | "Reasoning RL (RLVR) shifts Olmo 3's responses to its own errors from [propagation] toward [recomputation / repair / latent carry], measured on identical teacher-forced prefixes, while error decodability stays [flat / changes]." |
| **Question** | When post-training improves reasoning, does it change *how* the model handles a wrong intermediate value, or only how often it makes one? |
| **How it serves RQ3** | RQ3 asks "under what **conditions**" errors are recovered. Training stage is one such condition, and the one most relevant to the programme goal of models that catch their own mistakes |
| **Benchmarks** | B-DGEN (same items as X3-1); B-FEXEC subset |
| **Tools to build** | Checkpoint loader; cross-checkpoint teacher-forced replay; per-checkpoint gate; reuse of the X3-1 panel |

---

## 1. Scientific objective

**Background.**
- **Dalton 2611.13552:** Olmo-3-7B SFT vs RLVR checkpoints on addition.
  - Carry decodability is similar across checkpoints.
  - Internal interventions are null.
  - Replay: the SFT receiver follows natural wrong traces 10/10; the RLVR receiver follows 7/10. n = 10, CI includes 0 (F).
- **Bangera & Gupta 2611.02574:** error-probe AUROC flat across 13 RLVR checkpoints of OLMo-2-1B (F).
- **Jia & Mu:** reasoning RL reduces propagation (behavioural, F partial).
- **Kang et al. ("First Try Matters"):** RL gains come mainly from first-answer accuracy, not reflection (F).
- **Not known:** whether the *response type* to an error changes across stages, measured causally on identical prefixes.

**Hypotheses.**
- **H8a:** RLVR checkpoints shift recoveries from R1 (propagation) toward R4 (recomputation) more than toward R2 (repair).
- **H8b:** error and correctness decodability stays flat across stages (replicating Bangera and Dalton at 7B) while the response distribution changes. The behaviour changes; the representation does not.
- **H8c:** a consistency-gating effect (X3-1 H1b) is stronger in RLVR than in SFT.

**Competing explanations.**
- **CE1, error mix not response:** checkpoints make different errors, so the "response" difference reflects a different error mix. Control: teacher-forced **shared prefixes**. The same wrong trace (from one source checkpoint) is replayed into each receiver.
- **CE2, trace style:** checkpoints differ in trace style and length. Control: shared prefixes; matched formats.
- **CE3, competence not response:** RLVR solves more items without CoT, so it bypasses more. Control: stratify by per-checkpoint no-CoT solvability; analyse items no checkpoint can solve without CoT.

**Intended inference:** a stage-specific change in response type on identical inputs, for the Olmo 3 7B family. **This is not a causal claim about the training objective:** post-hoc checkpoint comparisons cannot isolate it (Dalton's own limitation).

## 2. Design overview

- **Models:** Olmo 3 7B Think stage checkpoints. Minimum SFT and RLVR (final); DPO optional. The exact checkpoint list is to be verified in the release before approval (25 Nov model report flagged this as unverified).
- **Unit:** (wrong-trace prefix, receiver checkpoint) pair, clustered in items.
- **Design: cross-checkpoint replay with natural errors**
  1. Harvest natural wrong traces from each **source** checkpoint (SFT and RLVR).
  2. Replay each prefix (up to and including the wrong value) into each **receiver** checkpoint by teacher forcing.
  3. Let the receiver continue (free-running) and run the X3-1 panel.
  - This is a 2 × 2 source × receiver design. It extends Dalton's replay with mechanistic classification and a much larger n.
- **Measurements:**
  - behavioural fate;
  - panel response types;
  - error-probe AUROC per checkpoint;
  - consistency-gating slope per checkpoint.

## 3. Data and sampling

- **Benchmarks:** B-DGEN items from X3-1, with tokenization re-checked (Olmo groups digits in threes, so the value regime needs a stated per-tokenizer rule); B-FEXEC mechanistic subset.
- **Counts:** prefix events per source × receiver cell from power simulation. Planning must allow for Olmo's weaker reasoning (higher error yield, possibly lower trace quality).
- **Splits:** reuse the X3-1 discovery and confirmation split; panel layer bands re-selected per checkpoint on discovery (report both relative-depth and re-localised results).

**Tools and code to build**

| Tool | Work |
|---|---|
| Checkpoint loader (new) | Loads stage checkpoints with identical tokenizer and template handling; records hashes |
| Per-checkpoint gate (G12) | Parity, identity patch, replay fidelity per checkpoint (Olmo's post-norm and QK-norm affect hook placement) |
| Cross-checkpoint replay module (new) | Teacher-forces a prefix from source into receiver; verifies tokenization identity |
| G9 panel, G10 resampler, G11 probes | As in X3-1, run per receiver |

## 4. Controls and baselines

| Control | Alternative it addresses |
|---|---|
| Shared teacher-forced prefixes | CE1 (different errors), CE2 (style) |
| Per-checkpoint no-CoT solvability; stratification | CE3 (competence) |
| Same-checkpoint replay (source = receiver) | Baseline for cross-checkpoint differences |
| Clean-prefix replay | Break rate and normal continuation per receiver |
| Per-checkpoint X3-0 mini-gate | Instruments may behave differently across checkpoints |
| Probe control tasks | Flat decodability caused by probe capacity limits |

## 5. Measurements

- **Follow rate** (R1) and recovery rate per receiver × source.
- **Response-type distribution** per receiver.
- **Error-probe AUROC** per checkpoint (step-local, at W).
- **Consistency-gating slope** per receiver (using X3-1's redundancy manipulation on a subset).

## 6. Analysis plan

- **Primary (H8a):** response-type distribution by receiver (SFT vs RLVR) on shared prefixes. Multinomial mixed model with item random effects; pre-declared contrast on the R4 share.
- **Secondary (H8b):** probe AUROC by checkpoint (equivalence test for "flat"), next to the behavioural change.
- **Secondary (H8c):** receiver × redundancy interaction.
- **Robustness:** source-matched analysis; items unsolvable without CoT by both checkpoints.

## 7. Power and feasibility

- **Missing inputs:** Olmo natural yield; checkpoint availability; per-checkpoint gate results.
- **Compute [planning assumption]:** 15 to 30 A100-40GB hours for two checkpoints (it repeats the X3-1 panel per receiver).
- **The most expensive extension.** Cut to SFT vs RLVR only.

## 8. Falsification criteria and decision gates

**Pre-checks:**
- X3-1 produced a valid response classification on the primary model;
- the per-checkpoint gate passed;
- tokenization identity across checkpoints confirmed.

| Hypothesis | Supports | Contradicts | Inconclusive |
|---|---|---|---|
| H8a | RLVR R4 share > SFT R4 share (CI) on shared prefixes | Equivalent within margin | Few events |
| H8b | Probe AUROC equivalent across checkpoints while response distribution differs | Probe AUROC changes with stage | |
| H8c | Larger gating slope in RLVR | No difference | |

## 9. Reproducibility checklist

Record:
- checkpoint hashes and stage labels;
- tokenizer and template versions;
- source → receiver pairing table;
- prefixes;
- per-checkpoint layer bands;
- all outputs.

## 10. Risks and open decisions

- **Olmo 3 stage checkpoints' exact availability is unverified** (25 Nov report).
- **Weaker reasoning** may make traces less meaningful.
- **Dalton is close** and names related future work. Pre-emption risk.
- **Scale:** 7B only. Generality limited.
- **Register conflict:** Paper C deferred until Paper A succeeds.

## 11. PI approval checklist

- [ ] Checkpoints (SFT, RLVR; DPO optional) after release verification
- [ ] Source × receiver replay design
- [ ] Per-tokenizer value rule for Olmo
- [ ] Gating on X3-1 success
- [ ] Scheduling relative to DR-15 / DR-20

## Key references
- Dalton 2611.13552.
- Bangera & Gupta 2611.02574.
- Jia & Mu 2609.25366.
- Kang et al., *First Try Matters*, 2510.08308.
- Olmo 3 tech report 2512.13961.
- Prakash et al. 2024.
- Ward et al. 2025.
- RQ3 dossier U8; 25 Nov Direction K.
