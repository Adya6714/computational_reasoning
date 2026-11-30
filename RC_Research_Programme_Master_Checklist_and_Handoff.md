# Reasoning Computation (RC) Research Programme

## Master Decision Checklist and Research Handoff Document

**Document version:** 1.0
**Prepared:** 25 November 2026
**Status:** Working control document — not a declaration that the research design has been approved
**Purpose:** To make every decision needed to move from the current research programme to an executable, reproducible experimental programme explicit, trackable, and transferable between ChatGPT conversations or collaborators.

---

# PART I — HOW TO USE THIS DOCUMENT

## 1. The purpose

This document is the single working checklist for finalising the Reasoning Computation (RC) research programme.

The goal is to reach a point where:

1. The scientific objective and scope are stable.
2. The research questions and their relationships are explicit.
3. The terminology is precise and used consistently.
4. The relevant literature has been reviewed and competing explanations are understood.
5. The research priorities are justified by evidence, not convenience.
6. The models, tasks, instruments, interventions, measurements, controls, and analysis decisions are specified.
7. The implementation and compute plan is feasible.
8. Every experiment has decision rules, stopping rules, and an interpretation plan.
9. A new conversation or collaborator can continue without reconstructing the entire history.
10. Once the checklist is complete, the next substantive step is execution—not reopening foundational questions because they were never written down.

**The programme is the organising unit.** Do not organise the work around a sequence of papers or assume that a candidate experiment defines the entire programme. Papers, reports, software, and experiments are outputs of the research programme.

## 2. What counts as complete?

A checklist item is complete only when the decision has been written down in the decision register and its evidence or rationale is recorded.

A discussion is not an approval. A recommendation in an external review is not an approval. A technically plausible idea is not a validated method.

Use these statuses:

- [ ] **Not started** — no substantive work has been done.
- [~] **In progress** — being investigated or drafted.
- [?] **Needs a decision** — evidence is available, but the PI has not chosen.
- [!] **Blocked** — cannot proceed until a named dependency is resolved.
- [x] **Approved** — the decision is explicit and recorded.
- [c] **Conditional** — approved only if a stated condition or gate is met.
- [d] **Deferred** — intentionally postponed; record why and when it should be revisited.
- [r] **Rejected** — considered and rejected; record the reason so it is not repeatedly reopened.

Do not mark an item approved merely because it sounds reasonable.

## 3. Decision record format

For every meaningful decision, record:

| Field              | What to write                                              |
| ------------------ | ---------------------------------------------------------- |
| Decision ID        | Stable identifier, e.g. `SCOPE-03`, `TERM-07`, `MODEL-02`  |
| Decision           | The exact question being decided                           |
| Options considered | All plausible alternatives, not just the preferred one     |
| Selected option    | The actual choice, or “unresolved”                         |
| Rationale          | Why this option is preferred                               |
| Evidence           | Papers, code, measurements, reports, or explicit reasoning |
| Confidence         | High / medium / low, with explanation                      |
| Status             | Proposed / approved / conditional / deferred / rejected    |
| Consequence        | What this decision changes downstream                      |
| Revisit trigger    | What new evidence would justify reopening it               |
| Date and owner     | Who approved it and when                                   |

## 4. Rules for working through the checklist

1. Work through the sections in order. Later decisions often depend on earlier ones.
2. Do not make a decision silently. Write it in the register.
3. Do not confuse a scientific question with a measurement choice or an implementation choice.
4. Do not use a term before defining what it means in this programme.
5. Separate what a paper demonstrates from what its authors speculate and what we infer.
6. Distinguish descriptive, predictive, and causal claims.
7. Distinguish natural model behaviour from behaviour under artificial intervention.
8. Preserve rejected alternatives and the reasons for rejecting them.
9. If evidence is insufficient, record the uncertainty rather than forcing a decision.
10. When a decision is reopened, record what new evidence triggered the reopening.
11. Do not broaden the scope just because a new interesting paper appears.
12. Do not narrow the scientific programme merely because one experiment is currently easiest to run.
13. A successful pilot is not, by itself, evidence for the research hypothesis.
14. A null result is interpretable only if the measurement and intervention were validated and the study had adequate sensitivity.
15. Every experiment must state what it can establish and what it cannot establish.

---

# PART II — RESEARCH PROGRAMME HANDOFF

## 5. Programme identity

**Working name:** Reasoning Computation (RC) Research Programme.

**Central scientific interest:** How language models internally represent, perform, update, and maintain computational state during multi-step reasoning; how computations succeed or fail; how errors persist, are corrected, or are bypassed; and whether mechanistic understanding can improve reliability.

**Programme-level objective (working formulation):**

> Understand the internal computational processes by which language models represent and transform information across multi-step reasoning, how those processes maintain or lose computational state, why errors propagate or recover, and whether causal understanding of these mechanisms can improve reasoning reliability.

This is a working formulation, not a claim that all terms have already been operationally defined.

### 5.1 What the programme is—and is not

- It is a programme of scientific investigation into internal computation in language models.
- It is not merely a study of chain-of-thought faithfulness.
- It is not merely a study of arithmetic accuracy or error rates.
- It is not merely a neuron-community discovery project.
- It is not a project whose identity is defined by one benchmark, one model, one intervention, or one paper.
- It should not assume in advance that neurons, features, heads, circuits, communities, or residual-stream directions are the uniquely correct explanatory unit.
- It should not assume that a decoded representation is necessarily used by the model.
- It should not assume that a plausible verbal rationale is a faithful transcript of internal computation.
- It should not equate recovery with bypassing a corrupted value.
- It should not claim that a component “stores” or “maintains” a value unless the evidence supports that functional claim.

### 5.2 Existing four-question framing

The current programme has been framed using four overarching research questions. These are a useful starting structure and still require explicit approval and refinement.

- **RQ1 — Representation:** What computational information or state is internally represented?
- **RQ2 — Computation:** How is that information transformed, updated, and used during multi-step reasoning?
- **RQ3 — Error persistence and recovery:** Why are errors corrected in some cases but propagated in others?
- **RQ4 — Causal improvement:** Can targeted interventions improve the underlying computation and generalise?

The original research territory also included the following directions. Treat these as a research landscape to organise and evaluate—not as a list that must all become immediate experiments:

- A. Representation of computational state and intermediate variables.
- B. State updating, temporal binding, and memory.
- C. Algorithm selection and implementation.
- D. Intermediate computation and latent reasoning.
- E. Computational routing, circuits, and causal organisation.
- F. Error genesis and computational failure.
- G. Error persistence, recovery, and backtracking.
- H. Constraint and invariant maintenance.
- I. Goal, subgoal, and control flow.
- J. Invariance, compositional generalisation, and transfer.
- K. Training dynamics and emergence.
- L. Metacognitive monitoring and computational competence.
- M. Architectural implications and computational substrate.

The programme must decide whether this is the final taxonomy, whether some directions should be merged, whether important dimensions are missing, and how each direction relates to RQ1–RQ4.

## 6. Current research status at handoff

### 6.1 What has been done

- A broad RC research framing has been developed.
- A research landscape with multiple candidate directions has been assembled.
- External research reviews have been obtained, including a Grok intelligence report and a Claude consolidation/review.
- A novelty and methods audit has corrected or qualified several claims.
- Candidate models, task families, interventions, and experimental stages have been discussed.
- A detailed candidate design exists around how a model uses an intermediate value after it has generated an incorrect value.
- A provisional compute plan and compatibility gate have been sketched.

### 6.2 What has not been done

As of the reports dated 25 November 2026:

- No experiment has been run.
- No GPU compute has been spent on the proposed RC experiments.
- No repository has been edited as part of the reviewed design.
- Model compatibility claims are largely based on documentation and code inspection, not a completed local compatibility test.
- No final programme-wide taxonomy has been approved.
- No final model choice has been approved.
- No final benchmark portfolio has been approved.
- No final operational definitions or analysis plan have been signed off.
- No candidate experiment has been authorised as the definitive first execution plan.

### 6.3 Evidence discipline from the external review

The Claude consolidation used the following evidence labels:

- **[V]** Verified from a primary source fetched during the review; usually abstract or summary level unless stated otherwise.
- **[V-code]** Verified by reading repository code.
- **[S]** Secondary source or carried over from existing project documents without re-fetching.
- **[J]** Judgement or interpretation by a reviewer/agent.
- **[U]** Unverified.

Retain these distinctions in future literature records. Do not upgrade an abstract-level claim to full-paper verification.

### 6.4 Important findings and cautions from the review

1. Recent neuron-community work provides evidence for sparse, causally relevant groups on some tasks, but the reviewed Goodfire method was target-token-position focused. It does not establish that communities maintain state across multiple reasoning positions.
2. Neuron-basis/J-lens work challenges simple assumptions about polysemanticity, but it does not by itself demonstrate multi-step reasoning mechanisms.
3. Sparse arithmetic mechanisms, including a reported 28-neuron base-10 Fourier addition mechanism, show that some computational operations can have compact mechanistic structure. They do not imply all reasoning is similarly sparse.
4. The general copy-versus-recompute question has substantial prior work. A narrower unresolved question concerns how a model uses its own incorrect intermediate values, and how written values, source information, and latent state contribute at a later dependent step.
5. Probes can decode information that the model does not actually use. Representation and causal use must be separated.
6. Patching, ablation, and steering can create off-manifold states. Interventions require manipulation checks and positive controls.
7. Apparent redundancy can be correlated activation or generic self-repair. Independent backup computation requires stronger causal tests.
8. Injected errors are not automatically equivalent to natural errors. Keep natural and injected error conditions separate.
9. The report identified **Nguyen, Pham & Nguyen, “Tracing Error Propagation in Reasoning LMs” (EMNLP 2026)** as a major unresolved literature-overlap risk because the review located the title and authors but did not obtain the full content.
10. The report also identifies Dalton (arXiv 2611.13552) as a close competitor involving Olmo-3-7B checkpoints, multi-digit addition, intermediate carries, and cross-checkpoint replay. Full reading and comparison are still required.

### 6.5 Key external review sources to keep attached to the project

- Claude consolidation and decision report, 25 November 2026.
- Grok research intelligence report, 25 November 2026.
- Primary open-weight model selection report, 25 November 2026.
- The original RC programme brief and earlier research-direction documentation.
- Agent reports referenced by the Claude consolidation, if recovered and added to the project.

These reports are inputs to the decision process, not authorities that automatically settle decisions.

---

# PART V — HANDOFF FOR A NEW CHAT OR COLLABORATOR

Copy the following section into a new conversation when continuing the programme. Update the bracketed fields first.

## 7. Handoff brief

**Project:** Reasoning Computation (RC) Research Programme
**Current date:** [update]
**Current document version:** [update]
**Current programme status:** Foundations / literature audit / research design / implementation / experimentation
**Canonical repository:** [insert URL]
**Canonical programme document:** [insert path or link]
**Decision register:** [insert path or link]

### 7.1 What we are trying to understand

We are investigating how language models internally represent, perform, update, and maintain computational state during multi-step reasoning; how computations succeed or fail; how errors persist, are corrected, or are bypassed; and whether mechanistic understanding can improve reliability.

This is a research programme, not a paper sequence. Do not organise the discussion around “Paper 1” or “Paper 2.” Individual experiments and publications are outputs, not the programme's identity.

### 7.2 Current overarching questions

- RQ1 — Representation: What computational information or state is internally represented?
- RQ2 — Computation: How is that information transformed, updated, and used during multi-step reasoning?
- RQ3 — Error persistence and recovery: Why are errors corrected in some cases but propagated in others?
- RQ4 — Causal improvement: Can targeted interventions improve the underlying computation and generalise?

These are proposed programme questions pending explicit sign-off.

### 7.3 Current research landscape

The earlier landscape includes:
A. Representation of computational state and intermediate variables
B. State updating, temporal binding, and memory
C. Algorithm selection and implementation
D. Intermediate computation and latent reasoning
E. Computational routing, circuits, and causal organisation
F. Error genesis and computational failure
G. Error persistence, recovery, and backtracking
H. Constraint and invariant maintenance
I. Goal, subgoal, and control flow
J. Invariance, compositional generalisation, and transfer
K. Training dynamics and emergence
L. Metacognitive monitoring and computational competence
M. Architectural implications and computational substrate

The next task is to decide the final taxonomy, not to assume that all directions are equally mature or need immediate experiments.

### 7.4 What has been reviewed

External reports dated 25 November 2026 include:

- Grok research intelligence report.
- Claude external research and design consolidation.
- Separate primary open-weight model-selection report.

Important cautions:

- Neuron communities do not automatically establish multi-step state maintenance.
- Probe decodability does not establish causal use.
- The general copy/recompute question has prior work; a narrower gap concerns the use of a model's own wrong intermediate values.
- Natural errors and injected errors must be analysed separately.
- Redundancy requires stronger evidence than co-activation or single ablation.
- Intervention validity and off-manifold effects are major risks.
- Nguyen et al., “Tracing Error Propagation in Reasoning LMs” (EMNLP 2026), is a major unresolved overlap risk.
- Dalton (arXiv 2611.13552), CRV, Sathyanarayanan et al., and Sun et al. require full reading and comparison.

### 7.5 Candidate design material—not approved

A candidate investigation uses:

- W: written intermediate value.
- S: source information.
- P: latent state before the value is written.
- A dependency edge between a producer value and a later consumer step.
- Programmatic task generation and ground truth.
- Positive controls that distinguish copy, recomputation, and mixed cases.
- Natural-error analysis, with injected-error analysis kept separate.
- Behavioural and linear-probe baselines for prediction.

These are candidate operationalisations for one investigation. They are not universal definitions of the whole RC programme.

### 7.6 Model-selection issue

There is a real conflict between two reports:

- Claude consolidation favours Qwen3-8B for mature dense-transformer tooling and causal identifiability.
- The separate model-selection report favours Qwen3.5-9B for contemporaneity and a hybrid architecture, with Qwen3-8B as fallback.

Do not silently resolve this conflict. Compare the scientific requirements, tooling risks, and user preference, then record the PI's decision. Olmo 3 7B Think/checkpoints are a possible secondary family. Smaller Qwen models may be used for debugging only unless explicitly approved for evidence.

### 7.7 What has not happened

No RC experiment has been run, no compute has been spent, and no repository has been edited as part of the reviewed design. Compatibility statements are not equivalent to local validation. The budget estimate is not approved and must be recalculated using live prices and fees.

### 7.8 How the assistant should work

1. Treat this handoff and the master checklist as the working control documents.
2. Continue from the first incomplete checklist item; do not restart the entire discussion.
3. Work through one decision cluster at a time.
4. Ask at most one essential clarification at a time.
5. For every decision, show the exact question, options, evidence, trade-offs, recommendation, and downstream consequences.
6. Do not present recommendations as approved decisions.
7. Update the decision register after each explicit approval.
8. Preserve unresolved questions and disagreements.
9. Do not invent literature findings or model compatibility.
10. When the answer depends on an uploaded report, inspect the relevant source rather than relying on a summary.
11. Do not modify a repository or run compute unless explicitly authorised.
12. Do not frame the programme as a paper sequence.
13. Do not keep reopening settled decisions without new evidence.
14. The goal is to complete the foundations and design so the next step is an authorised experiment.

### 7.9 Current next action

**Start with Section A and proceed sequentially.** First establish the source of truth and document-control rules, then finalise the scientific objective and scope, then the research-question taxonomy, terminology, literature audit, hypotheses, and experimental design.

Do not jump directly to model selection or coding while the programme-level foundations remain unresolved. Conversely, do not require every future research direction to have a complete experimental protocol before beginning the first properly designed investigation.

---

# PART VI — REUSABLE DECISION AND EXPERIMENT TEMPLATES

## 8. Decision template

### Decision ID: [ID]

**Decision question:**
[Write one exact question.]

**Why this decision matters:**
[Explain what downstream choices depend on it.]

**Options considered:**

1. [Option A]
2. [Option B]
3. [Option C]

**Evidence reviewed:**

- [Source and exact claim]
- [Source and exact claim]

**Trade-offs:**

- [Option A]
- [Option B]
- [Option C]

**Recommendation:**
[Recommendation, clearly labelled as a recommendation.]

**PI decision:**
[Approved / rejected / conditional / deferred / unresolved]

**Rationale for final decision:**
[Write after approval.]

**Downstream consequences:**
[What becomes fixed or changes.]

**Revisit trigger:**
[What new evidence would justify reopening.]

**Date / version:**
[Date]

## 9. Research-question template

### RQ [number/name]

**Question:**
[One precise question.]

**Phenomenon:**
[What is being observed or explained?]

**Why it matters:**
[Scientific importance.]

**Current state of knowledge:**
[Established / partial / contested / open / unknown.]

**Closest prior work:**
[Full references.]

**Gap:**
[What remains unresolved.]

**Hypotheses:**

- H1:
- H2:
- H3:

**Competing explanations:**
[List.]

**Unit of analysis:**
[Define.]

**Candidate methods:**
[List.]

**Causal evidence required:**
[Specify.]

**Generalisation target:**
[Tasks/models/formats/training stages.]

**Risks and limitations:**
[List.]

**Priority and status:**
[Active / exploratory / deferred / rejected.]

## 10. Experiment template

### Experiment ID: [ID]

**Research question:**
[Exact question.]

**Purpose:**
[Why this experiment is needed.]

**Hypothesis:**
[Precise prediction.]

**Competing hypotheses:**
[List.]

**Model and exact checkpoint:**
[Identifier, revision, tokenizer.]

**Task family and generator:**
[Specification and version.]

**Unit of analysis:**
[Task / trace / event / dependency edge / position / component.]

**Conditions:**
[List.]

**Interventions:**
[Exact target, position, layer, manipulation.]

**Controls:**
[Positive, negative, baseline, sham, unrelated-item.]

**Primary outcome:**
[One primary measure.]

**Secondary outcomes:**
[List.]

**Sample size:**
[Justification.]

**Statistical analysis:**
[Model, contrasts, uncertainty, correction.]

**Inclusion/exclusion rules:**
[Exact rules.]

**Manipulation checks:**
[How intervention success is verified.]

**Off-manifold checks:**
[How intervention validity is assessed.]

**Expected outcomes:**
[For each hypothesis.]

**Null interpretation:**
[What a well-powered null means.]

**Failure criteria:**
[What invalidates the run.]

**Stopping rule:**
[When to stop.]

**Compute and budget:**
[Estimate and cap.]

**Claim boundary:**
[What this can and cannot establish.]

**Approval:**
[Pending / approved.]

## 11. Literature record template

### Paper: [Full citation]

**Link:**
**Version / venue:**
**Evidence level:** abstract / full text / code / replication

**Research question:**
**Model:**
**Task:**
**Method:**
**Interventions:**
**Controls:**
**Main findings:**
**Exact quantitative claims and locations:**
**Authors' limitations:**
**Our critique:**
**Competing explanations:**
**What it establishes:**
**What it does not establish:**
**RC directions affected:**
**Novelty overlap:**
**Code/data availability:**
**Follow-up reads:**
**Confidence in our interpretation:**

## 12. Experiment-run log template

| Field                     | Value |
| ------------------------- | ----- |
| Run ID                    |       |
| Experiment ID             |       |
| Date/time                 |       |
| Model revision            |       |
| Code commit               |       |
| Dataset/generator version |       |
| Seed                      |       |
| Hardware                  |       |
| Software environment      |       |
| Configuration             |       |
| Samples attempted         |       |
| Samples retained          |       |
| Runtime                   |       |
| Cost                      |       |
| Errors/warnings           |       |
| Output location           |       |
| Backup verified           |       |
| Deviations                |       |
| Run status                |       |

## 13. Change log

| Version | Date        | Change                               | Reason                                                                              | Approved by       |
| ------- | ----------- | ------------------------------------ | ----------------------------------------------------------------------------------- | ----------------- |
| 1.0     | 25 Nov 2026 | Initial master checklist and handoff | Consolidate programme foundations, decisions, external reviews, and execution gates | Pending PI review |

---

# FINAL OPERATING PRINCIPLE

The purpose of this document is not to force premature certainty or to make every future scientific question fully designed today. It is to prevent avoidable ambiguity.

At the end of the process:

- The programme's identity and scientific scope should be stable.
- The research questions should be explicit and non-contradictory.
- The terminology should be consistent.
- The literature gap should be defensible.
- The first investigation should have a complete, falsifiable, reproducible design.
- The model and instrumentation should be validated.
- The analysis and stopping rules should be written before the results are seen.
- Every remaining uncertainty should be visible and consciously accepted.

**The handoff is successful when a new conversation can continue from the next unchecked item without asking the user to reconstruct what has already been decided.**
