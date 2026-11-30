REASONING COMPUTATION — MASTER RESEARCH DECISION CHECKLIST Status key:

- Decided — an answer or decision has been recorded.

- [~] In progress — partly settled, but a decision or validation remains.
- [?] Unresolved — no decision has been made yet.
- [d] Deferred — intentionally postponed or marked irrelevant for the current stage. Only decisions supported by the supplied project notes and previously finalized RC answers are filled in. Unanswered items remain explicitly marked; candidates are not treated as approved decisions. SECTION A — PROJECT CONTROL AND SOURCE OF TRUTH A1. Project identity and document control

- A1.1 Confirm the official name of the research programme: Reasoning Computation (RC).
- A1.2 Decide whether “Reasoning Computation” is the permanent name or a working name: Permanent name.
- A1.3 Write a one-sentence description for repository, papers, applications, and collaborators: The programme repository is the source of truth for the programme description and current research decisions. A separate one-sentence description has not yet been finalized.
- A1.4 Write a longer 100–150 word programme description:

  Reasoning Computation (RC) is a research programme studying how language models represent, update, and use internal computational state during multi-step reasoning. The goal is to map representation, computation, error persistence and recovery, and to test causal interventions that can improve reliability. RC treats reasoning not just as text output, but as an internal process that can fail, recover, or drift, and aims to make that process more reliable.

- A1.5 Decide the canonical repository for the programme: [https://github.com/Adya6714/computational_reasoning](https://github.com/Adya6714/computational_reasoning)
- A1.6 Confirm the canonical repository URL: [https://github.com/Adya6714/computational_reasoning](https://github.com/Adya6714/computational_reasoning)

- [d] A1.7 Decide the canonical folder for programme documentation: Deferred until repository work is underway.

- A1.8 Decide where literature records live: In the repository.
- A1.9 Decide where experiment designs live: In the repository.
- A1.10 Decide where raw outputs, processed data, and analysis notebooks live: In the repository.
- A1.11 Decide where decision logs live: In the repository.

- [d] A1.12 Decide the naming convention for documents: Deferred until repository work.
- [d] A1.13 Decide the naming convention for experiment IDs: Deferred until repository work; not important at this stage.
- [d] A1.14 Decide versioning rules for approved documents: Deferred until repository work.
- [d] A1.15 Decide whether superseded decisions remain visible in the log: Deferred until repository work.

- A1.16 Decide who can approve changes to the programme charter: The user is the sole researcher and decision-maker; a separate approval structure is not relevant.

- [d] A1.17 Decide what constitutes a major change requiring a new version: Deferred.
- [d] A1.18 Create a README that explains the repository structure: Deferred.
- [d] A1.19 Create a [DECISIONS.md](http://DECISIONS.md) or equivalent decision register: Deferred.
- [d] A1.20 Create a [HANDOFF.md](http://HANDOFF.md) containing current state, open decisions, and next action: Deferred. A2. Source hierarchy
- [d] A2.1–A2.12 Source hierarchy and evidence-recording governance: Marked irrelevant for the current stage. A3. Research governance
- [d] A3.1–A3.10 Research governance and approval-process questions: Marked irrelevant for the current stage. The user is the sole researcher and final decision-maker. SECTION B — SCIENTIFIC IDENTITY, OBJECTIVE, AND SCOPE B1. Central problem statement

- B1.1 Write the central scientific problem in one sentence:

  We do not yet understand how language models internally represent and transform computational state during multi-step reasoning, or why that computation sometimes preserves information, loses it, propagates errors, or recovers from them.

- B1.2 Write the central problem in one paragraph:

  Language models can solve increasingly complex multi-step problems, yet the internal computational processes that enable them to do so remain poorly understood. We do not know precisely how these models represent intermediate information, maintain and update computational state across dependent steps, or select and execute the procedures that transform information into a solution. We also lack a mechanistic understanding of why computational errors sometimes persist and propagate, while in other cases they are corrected, bypassed, or recovered from. Behavioural accuracy and generated reasoning traces alone cannot reveal which internal processes are responsible for these outcomes. The central problem of the Reasoning Computation research programme is therefore to understand how internal representations and computational mechanisms support multi-step reasoning, how these mechanisms behave under correct and erroneous conditions, and how their causal organisation relates to reasoning reliability. Ultimately, this understanding may establish scientific foundations for developing language models whose reasoning processes are more reliable, interpretable, and amenable to intervention.

- B1.3 Identify the phenomenon being explained:

  The programme investigates four interconnected phenomena in language models:
  1. Representation and computational state: how computational information, intermediate variables, and task-relevant state are internally represented.
  2. Computation, updating and control: how information is transformed, updated, maintained, and used across multi-step reasoning.
  3. Computational failure and recovery: how and why computations fail, how errors arise and propagate, and under what conditions models correct or recover from them.
  4. Generalization and improvement: whether these internal computational mechanisms persist across tasks, settings, and models, and whether understanding them can enable more reliable models.

     Together, these phenomena define the scientific territory of the Reasoning Computation research programme.

- B1.4 State why the phenomenon is scientifically important:

  Understanding these phenomena is scientifically important because it addresses a fundamental gap in our understanding of how language models perform computation and multi-step reasoning. Behavioral evaluations can establish whether a model succeeds or fails, but they cannot, on their own, explain the internal representations and computational mechanisms responsible for those outcomes. Without this understanding, we cannot reliably distinguish between different computational strategies, explain why errors arise and propagate or why models sometimes recover, or determine which internal processes are necessary for successful reasoning.

  Investigating these phenomena can establish a mechanistic science of language-model reasoning: explaining how computational representations and processes emerge, interact, fail, and generalize. Beyond advancing our understanding of neural computation, this knowledge could provide the scientific foundations for developing language models whose reasoning is more reliable, interpretable, and amenable to causal intervention and improvement.

- B1.5 State what is currently unknown:
  1. Representation: What forms do internal computational representations take? How are intermediate values, variables, relationships, constraints, and task-relevant information encoded, and where are they maintained?
  2. Computation and updating: How do models transform and update these representations across dependent reasoning steps? Which algorithms or computational procedures do they implement, and how are these processes coordinated and controlled?
  3. Failure and recovery: What causes computational errors to arise? Why do some errors persist and propagate while others are detected, corrected, bypassed, or recovered from? What determines whether the model uses an incorrect intermediate result or recomputes from available information?
  4. Generalization and improvement: How stable are these computational mechanisms across tasks, formats, model architectures, and levels of difficulty? How do they emerge or change during training, and can targeted interventions improve the underlying computation rather than merely the observed outputs?

     More broadly, we lack a unified causal understanding connecting internal representations, computational operations, state maintenance, and reasoning outcomes. In particular, we do not yet know which internal mechanisms are necessary for successful multi-step computation, how they interact, or how their causal organization determines reasoning reliability.

- B1.6 State what a successful research programme would teach us:

  A successful Reasoning Computation research programme would establish a mechanistic understanding of how language models perform multi-step computation. Specifically, it would teach us:
  1. Representation and computational state: what information models internally represent, how it is encoded, and how intermediate variables, relationships, and computational states are maintained.
  2. Computation, updating and control: how models transform information, implement computational procedures, update intermediate states, and coordinate dependent operations during reasoning.
  3. Computational failure and recovery: how and why computational processes break down, what determines whether errors persist or propagate, and how models detect, correct, bypass, or recover from incorrect intermediate information.
  4. Generalization and improvement: which computational mechanisms remain consistent across tasks, settings, and models; how these mechanisms emerge or change through training; and whether causal interventions can improve them.

     Ultimately, the programme should provide an explanatory account connecting internal representations, computational operations, state transitions, and observable reasoning outcomes. It should help us move beyond describing model behavior toward understanding the mechanisms that produce it, the conditions under which those mechanisms succeed or fail, and the extent to which they can be causally understood and improved.

- B1.7 State what practical capability may eventually improve:

  The practical capability that may eventually improve is the ability to develop language models that perform reliable and generalizable multi-step computation. In particular, this could enable models to:
  1. Maintain and update intermediate computational information accurately across dependent steps.
  2. Detect, correct, and recover from errors rather than allowing them to propagate.
  3. Generalize reliable computational strategies across unfamiliar tasks and problem settings.

     Ultimately, this could make AI systems more dependable in complex reasoning, mathematical, scientific, and planning tasks. SECTION 1 — SCIENTIFIC OBJECTIVE AND SCOPE

- What exact phenomenon is the RC programme trying to explain?

  Answer: How language models internally represent and transform computational information across multi-step reasoning; how computational state is maintained or lost; why errors propagate, are corrected, or are bypassed; and whether mechanistic understanding can improve reasoning reliability.

- What is the central scientific objective in one precise paragraph?

  Answer: Use the finalized central problem statement in B1.2 above.

- [?] What do we mean by reasoning: visible chain-of-thought, latent computation, or both?
- [?] What qualifies as multi-step computation: textual steps, computational dependencies, internal state transitions, or a combination?
- [~] Are we studying language models only, or a broader class of neural sequence models? Current framing: The programme is presently defined around language models. Whether the scope should extend to a broader class of neural sequence models remains open.
- [?] Is the initial focus inference-time computation, or are training dynamics also in scope?
- [?] What is explicitly out of scope for the initial phase?

- What level of explanation are we seeking: behavioural, representational, mechanistic, causal, or a combination?

  Answer: The target is a mechanistic understanding of internal representations and computational processes, including their causal relationship to reasoning outcomes. Behavioural performance and reasoning traces alone are insufficient; causal interventions are part of the programme's intended explanatory ambition.

- [?] What evidence would justify calling an observed structure a mechanism rather than a correlate?

- What would count as a meaningful programme-level scientific contribution?

  Answer: An explanatory account connecting internal representations, computational operations, state transitions, and observable reasoning outcomes; explaining the mechanisms that produce reasoning behaviour, the conditions under which they succeed or fail, and the extent to which they can be causally understood and improved. Working objective Understand how language models internally represent and transform computational information across multi-step reasoning; how computational state is maintained or lost; why errors propagate, are corrected, or are bypassed; and whether mechanistic understanding can improve reasoning reliability.

SECTION 2 — RESEARCH-QUESTION ARCHITECTURE Current overarching questions

-> RQ1 — Representation: What computational information or state is internally represented?

-> RQ2 — Computation: How is that information transformed, updated, and used during multi-step reasoning?

-> RQ3 — Error persistence and recovery: Why are errors corrected in some cases but propagated in others?

-> RQ4 — Causal improvement: Can targeted interventions improve the underlying computation and generalize?

## **1. Final research architecture**

### **RQ1 — Representation**

**What computational information and state do language models internally represent, and how are these representations organized?**

This question encompasses:

- Computational state and intermediate variables.
- Representation of numbers, entities, relationships, and bindings.
- Internal representations of goals, constraints, and task-relevant information.
- Explicit and latent representations of intermediate reasoning.
- How representations emerge during training and differ across architectures.

The central scientific concern: **What information exists internally, and in what form?**

### **RQ2 — Computation**

**How do language models transform, update, maintain, and use computational information during multi-step reasoning?**

This question encompasses:

- State updating, memory, and maintenance.
- Algorithm selection and implementation.
- Intermediate and latent computation.
- Computational circuits, routing, and coordination.
- Constraint and invariant maintenance.
- Goal setting, subgoals, and control flow.

The central scientific concern: **How does the model actually perform computation using its internal representations?**

### **RQ3 — Computational failure and recovery**

**How do computational errors arise, persist, and propagate, and under what conditions are they detected, corrected, bypassed, or recovered from?**

This question encompasses:

- Origins and mechanisms of computational errors.
- Incorrect intermediate states and their downstream effects.
- Error detection and internal monitoring.
- Error propagation, persistence, and recovery.
- Recalculation, backtracking, and alternative computational pathways.
- Why some errors are recoverable while others are not.

The central scientific concern: **What happens when the computational process goes wrong, and what determines its ability to recover?**

### **RQ4 — Causal improvement**

**Can interventions on the underlying computational mechanisms improve reasoning reliability, and do these improvements generalize?**

This question encompasses:

- Causal interventions on representations and computational mechanisms.
- Improving state tracking, computation, and error recovery.
- Generalization across tasks, models, architectures, and settings.
- How training changes computational mechanisms.
- Architectural implications of mechanistic findings.
- Whether improvements affect the underlying computation rather than merely changing outputs.

The central scientific concern: **Can understanding the mechanisms enable us to change and improve them?**\

- Which directions are central now, exploratory, or deferred? - Research priorities and scope

  CENTRAL:

  The core programme investigates internal computational

  representations, their transformation and use, computational

  failure and recovery, and the causal mechanisms underlying

  reasoning reliability.

  The immediate research priority is understanding how models

  use intermediate computational information across dependent

  steps, particularly when that information is incorrect.

  EXPLORATORY:

  Algorithm selection, latent reasoning, computational routing,

  circuits, constraints, control flow, verification, monitoring,

  and generalization are investigated where they help explain

  the four central research questions.

  DEFERRED:

  Broad training-dynamics studies, extensive architectural

  comparisons, new architecture development, large-scale

  neuron-community discovery, and comprehensive reverse-

  engineering are outside the immediate research phase.

  RQ4 remains a central scientific objective, but broad

  reliability-improvement studies follow validated causal

  understanding of the relevant mechanisms.

- Which questions can be answered independently, and which depend on earlier findings?

  RQ1 can independently investigate internal representations, although explaining their functional role requires studying how they are used.

  RQ2 can independently investigate computational operations and state transitions, although a complete mechanistic account may require identifying the representations on which those operations act.

  RQ3 can independently characterize computational failures and recovery, while explaining their internal causes will often depend on findings from RQ1 and RQ2.

  RQ4 can be investigated alongside the other questions, but credible causal improvement requires identifying and validating the mechanisms being intervened upon.

  The four questions are therefore partly independently investigable but scientifically interconnected. Their relationships do not impose a rigid experimental sequence.

- Programme-wide primary research priority:

  Develop a mechanistic understanding of how language models represent, maintain, transform, and use computational information during multi-step reasoning; how these processes are organized and coordinated; why they succeed or fail; how recovery occurs; and whether understanding their causal organization can support more reliable and generalizable computation.

  This is a programme-level priority. Specific investigations may focus on narrower phenomena, including intermediate-state use or error propagation, but no such investigation should be treated as the definition of the whole programme.

  SECTION 3 — LITERATURE GAP AND NOVELTY

The following novelty assessment concerns the specific candidate investigation into the causal use of intermediate information during naturally occurring errors. It is not a complete statement of the research programme's overall novelty or scientific scope.

- [~] Existing research has established that language models can represent intermediate values and error-related information, track or update state under some conditions, and sometimes detect or correct errors; however, representation does not establish causal use, and behavioural error propagation does not explain the internal computation responsible for it. The genuinely unresolved question identified by the audit is how a model uses its own naturally generated incorrect intermediate values during subsequent computation: whether it reads the written value (W), carries information through its pre-write internal state (P), or retrieves/recomputes from source information (S), and whether these dependencies predict free-running error propagation or recovery. The closest precedents identified include Kudo, Zhu et al., Dalton, Sathyanarayanan et al., Sun et al., Jia & Mu, and CRV, alongside work on error detection, correction, computational graphs, and backup mechanisms. The smallest defensible novelty claim is therefore not that we discovered error propagation, state maintenance, or copying versus recomputation, but that we investigate the causal dependence of subsequent computation on these three information channels for model-generated errors, with positive controls, and test whether that dependence predicts later propagation or recovery beyond behavioural and probe baselines. The claim would be invalidated if an existing study already demonstrated substantially the same combination of natural on-policy errors, all three causal intervention channels, and predictive validation against free-running behaviour. Existing work has tested parts of the competing explanations, including copying, reconstruction, error representation, correctness probing, and intervention-based correction, but does not yet establish the complete proposed account according to the audit. Importantly, the novelty remains **provisional**, not fully cleared: Nguyen et al. and CRV still require full-text comparison, Dalton presents a direct timing/scoop risk, and the remaining named papers and methods need targeted verification. The audit distinguishes demonstrated findings from interpretation and speculation, but quantitative claims and methodological details must still be checked against primary sources before they are used in our final research claims.
  SECTION 4 — HYPOTHESES AND COMPETING EXPLANATIONS

This section distinguishes the overarching hypothesis of the Reasoning Computation programme from hypotheses for individual investigations. The programme is broader than any one experiment or failure mode. Each active investigation must have its own precise question, hypotheses, predictions, alternatives, and falsification criteria.

### 4.1 Programme-level hypothesis

- [~] What is the primary hypothesis of the Reasoning Computation programme?

  **Proposed overarching hypothesis:**

  Multi-step reasoning in language models is supported by internal computational representations and mechanisms that maintain, transform, and update task-relevant information across dependent operations. The reliability and generalization of reasoning depend in part on how these representations and computational processes are organized, maintained, coordinated, and controlled. Their operation, failure modes, and recovery mechanisms can be investigated mechanistically, and understanding their causal organization may reveal ways to improve the reliability of the underlying computation.

  This hypothesis spans all four research questions:
  - RQ1 — Representation: the information and computational state represented internally, and how those representations are organized.
  - RQ2 — Computation: the operations and mechanisms that transform, update, maintain, and use those representations.
  - RQ3 — Computational failure and recovery: how these processes break down, how errors affect subsequent computation, and how models detect, correct, bypass, or recover from failures.
  - RQ4 — Causal improvement: whether interventions on identified mechanisms can improve underlying computation and whether improvements generalize.

  This is a programme-level proposition to investigate, not an established finding. It does not assert that one particular representation, computational architecture, or failure mechanism explains all reasoning.

- [?] What distinct, testable sub-hypotheses should be developed under RQ1?
- [?] What distinct, testable sub-hypotheses should be developed under RQ2?
- [?] What distinct, testable sub-hypotheses should be developed under RQ3?
- [?] What distinct, testable sub-hypotheses should be developed under RQ4?
- [?] Which hypotheses connect multiple research questions, and what evidence would be needed to test those connections?

### 4.2 Investigation-specific hypotheses

The following questions concern the candidate investigation into the causal use of intermediate information when a model makes an error. This is one possible investigation within the wider programme, not the programme's sole hypothesis or defining objective.

- [~] What precise question is this investigation testing?

  When a language model generates an incorrect intermediate value during multi-step reasoning, how does that value causally influence subsequent dependent computation, and what determines whether the error is propagated, corrected, bypassed, or independently recomputed?

  More specifically, the candidate investigation examines the relative causal influence of three possible information channels:
  - W — Written value: the intermediate value explicitly generated in the reasoning sequence.
  - P — Pre-write internal state: information retained in the model's internal state before the intermediate value is written.
  - S — Source information: information from which the intermediate value could independently be retrieved or recomputed.

  It asks whether dependence on these channels helps explain or predict subsequent error persistence and recovery. W/P/S is a candidate decomposition for this investigation only; it is not a programme-wide account of computational state.

- [~] What is the primary hypothesis for this specific investigation?

  **Proposed investigation-specific hypothesis:**

  Subsequent computation after an incorrect intermediate value is generated is causally influenced by one or more identifiable information channels carrying that intermediate computational information. The relative dependence on the written value (W), pre-write internal state (P), and source information (S) may help determine whether the error is reused, independently reconstructed or recomputed, bypassed, or corrected. The measured dependence profile may therefore help explain or predict whether the error persists or is recovered during subsequent reasoning.

  This hypothesis does not assume in advance that W, P, or S dominates, that the three channels are exhaustive, or that their influence is the only determinant of recovery. Those are empirical questions.

- [?] What competing hypotheses and explanations could account for the same behavior?
- [?] What distinct predictions follow from each hypothesis?
- [?] What observable result would support or weaken each hypothesis?
- [?] What result would count against or falsify the primary hypothesis?
- [?] What result would be inconclusive?
- [?] What alternative explanations or confounders must be ruled out?
- [?] Are the claims descriptive, predictive, or causal—and does the method support that level of claim?
- [?] What is the strongest conclusion the evidence could support?
- [?] What conclusions must remain out of reach?

Competing explanations to consider where relevant: copying, recomputation, retrieval from source information, reconstruction, routing, verification, generic self-repair, correlated activation, alternative pathways, task shortcuts, difficulty effects, tokenisation effects, rationale unfaithfulness, memorisation, and off-manifold intervention effects.

SECTION 5 — MODEL AND ARCHITECTURE CHOICE

- [?] What model properties are scientifically necessary for the question?
- [?] Which matters most: mechanistic instrumentability, reasoning capability, contemporary relevance, open weights, or architectural diversity?
- [?] Is a dense transformer necessary, or is a hybrid/recurrent architecture part of the scientific target?
- [?] Which exact model and checkpoint will be primary?
- [?] Why is it the right scientific instrument—not merely the easiest model to run?
- [?] Is a second model needed to test whether the finding generalises?
- [?] Is a same-weights reasoning-mode comparison important?
- [?] Are exact weights, tokenizer, chat template, revision, and generation settings fixed?
- [?] Can the required internal states and intervention points actually be accessed?
- [?] Has local instrumentation been validated against an unmodified forward pass?
- [?] Have identity-patching, hook-position, cache, replay, and positive-control tests passed?
- [?] What technical failure would make us switch models or narrow the claim? Candidates discussed, not approved
- [d] Qwen3-8B: dense transformer; comparatively mature tooling; recommended by the Claude consolidation. Candidate only; not approved.
- [d] Qwen3.5-9B: newer hybrid architecture; potentially more contemporary, but recurrent-component instrumentation is less mature. Candidate only; not approved.
- [d] Olmo 3 7B Think/checkpoints: possible secondary family or training-stage comparison. Candidate only; not approved.
- [d] Llama-3.1-8B-Instruct: possible fallback/comparison. Candidate only; not approved.
- [d] Smaller Qwen checkpoints: development/debugging unless explicitly approved for scientific evidence. Development possibility only; not approved as scientific evidence. Note: Model-selection reports disagree. Neither recommendation is an approved choice. SECTION 6 — TASK AND BENCHMARK DESIGN
- [?] Which task family most directly exposes the target computational phenomenon?
- [?] Is arithmetic a controlled testbed, a central target, or only one example domain?
- [?] Are variable assignment/reassignment and dependency-DAG tasks needed?
- [?] Are entity or box-state tracking tasks needed as a distinct test of state maintenance?
- [?] Is one task family sufficient for the initial causal claim?
- [?] What second task family would provide the most informative generalisation test?
- [?] What exact operations, dependencies, and state transitions does each task require?
- [?] Is every task generated from a formal specification with programmatic ground truth?
- [?] Can every intermediate value and dependency be verified automatically?
- [?] Are wrong values guaranteed to produce distinguishable downstream consequences?
- [?] How are ambiguous, malformed, truncated, or unparseable traces handled?
- [?] How are task difficulty and natural intermediate-error rates calibrated?
- [?] Are conditions matched for difficulty, length, tokenisation, and model mode?
- [?] How are contamination, duplicates, and template memorisation assessed?
- [?] Are natural model errors and deliberately injected errors kept separate? SECTION 7 — UNIT OF ANALYSIS AND OPERATIONAL DEFINITIONS
- [?] What is the primary unit: task, trace, step, intermediate value, dependency edge, token position, activation, feature, or component?
- [?] Why is that unit appropriate for the research question?
- [?] If using a producer–consumer dependency, what exactly counts as producer and consumer?
- [?] How is a true computational dependency established rather than inferred from textual proximity?
- [?] How are repeated consumers, repeated samples, and multiple errors within one trace handled?
- [?] What operationally counts as propagation, recovery, bypass, recomputation, copying, and verification?
- [?] How will we distinguish correcting an incorrect value from simply avoiding its use?
- [?] How will we distinguish a decoded representation from information the model causally uses?
- [?] What evidence is required before saying a component stores, maintains, routes, verifies, or recomputes information? Candidate W/S/P decomposition for one investigation—not a programme-wide definition
- [d] W: explicitly written intermediate value. Candidate operational channel; not approved.
- [d] S: source facts available in the prompt or their restatements. Candidate operational channel; not approved.
- [d] P: latent model state at a precisely specified position/layer before the written value appears. Candidate operational channel; not approved.
- [d] Other: effects not captured by these operationalised channels. Acknowledged as a possible residual category; exact treatment not decided.
- [?] Is W/S/P the right decomposition for this specific investigation?
- [?] Are token spans, positions, layers, and state-alignment rules precisely defined?
- [?] Is the decomposition exhaustive or intentionally partial?
- [?] Can source-based recomputation be distinguished from faulty-procedure recomputation? SECTION 8 — INTERVENTION AND CONTROL DESIGN For every proposed intervention
- [?] What exact variable, token span, activation, feature, component, or state is manipulated?
- [?] At what layer and token position is the intervention applied?
- [?] What change is made, and what is held fixed?
- [?] What manipulation check shows that the intended variable was changed?
- [?] What positive control demonstrates that the method can detect the expected effect?
- [?] What negative, sham, random, or unrelated-item control rules out generic disruption?
- [?] What test assesses off-manifold effects or implausible activation states?
- [?] What alternative explanation could still account for the intervention effect?
- [?] What failure condition invalidates the intervention or experiment? Candidate methods, only if they answer an active question — none approved yet
- [d] Written-value replacement.
- [d] Source-information replacement.
- [d] Latent-state patching or transplant.
- [d] Joint interventions on written and latent channels.
- [d] Ablation, pathway blocking, or conditional co-ablation.
- [d] Feature/neuron/community interventions.
- [d] Steering or activation resampling.
- [d] Recurrent-state intervention for hybrid architectures.
- [d] Likelihood-matched or dose-controlled error injection. Essential controls
- [?] Are pure-copy, pure-recompute, and mixed positive-control cases available where relevant?
- [?] Do controls produce the predicted intervention-effect pattern?
- [?] Are natural-error and injected-error findings analysed separately?
- [?] Is generic self-repair distinguishable from genuinely independent backup computation?
- [?] Are probe results treated as correlational unless causal use is independently demonstrated? SECTION 9 — MEASUREMENTS AND STATISTICAL ANALYSIS
- [?] What is the single primary outcome for each confirmatory experiment?
- [?] Why does that outcome measure the construct in the research question?
- [?] What secondary and exploratory outcomes are necessary?
- [?] How are multi-token values and alternative answers scored?
- [?] What is the statistical unit, and what observations are nested or repeated?
- [?] What sample size is required, and what evidence supports that estimate?
- [?] What effect size or minimum detectable effect matters scientifically?
- [?] How will uncertainty and confidence intervals be reported?
- [?] How will multiple comparisons be controlled?
- [?] What exclusions and missing-data rules are set before examining outcomes?
- [?] Which baselines are necessary to show incremental explanatory value?
- [?] How will item difficulty, producer uncertainty, and trace characteristics be controlled?
- [?] What result counts as positive, negative, null, underpowered, or inconclusive?
- [?] What evidence is needed to interpret a null result as evidence of no meaningful effect?
- [?] How will heterogeneous or conflicting results be reported? SECTION 10 — GENERALISATION AND CLAIM BOUNDARIES
- [?] What is the intended generalisation target: new items, task structures, task families, model modes, model families, or architectures?
- [?] Which generalisation test is essential for the first claim, and which can be deferred?
- [?] Does a predictive result add value beyond behavioural and simple probe baselines?
- [?] Is prediction kept distinct from causal explanation?
- [?] What evidence is required before claiming a mechanism generalises?
- [?] What evidence is required before claiming a method improves reasoning reliability?
- [?] Could the result be task-specific, model-specific, or intervention-specific?
- [?] What is the strongest claim the data could support, and what wording would overstate it? SECTION 11 — FEASIBILITY AND EXPERIMENT-READINESS GATE
- [?] Can the chosen model be instrumented at the required positions and layers?
- [?] Can the task generator, parser, and ground-truth executor be validated before model runs?
- [?] Can planned interventions and metrics pass small positive-control tests?
- [?] Is the expected natural-error yield sufficient for the planned analysis?
- [?] Is the sample size achievable within available compute?
- [?] Has cost been recalculated using current GPU pricing, storage, and applicable taxes?
- [?] Is there a clear go/no-go rule after the pilot?
- [?] Are analysis, exclusion, and interpretation rules fixed before the confirmatory run?
- [?] What exact result or technical failure would cause the investigation to stop, be redesigned, or be narrowed? CURRENT COMPLETION SUMMARY Decided
- Programme name: Reasoning Computation (RC); permanent name.
- Canonical repository: [https://github.com/Adya6714/computational_reasoning](https://github.com/Adya6714/computational_reasoning)
- Repository is the source of truth; literature, experiment designs, data/outputs, notebooks, and decision logs are to live there.
- User is the sole researcher and scientific decision-maker.
- Central scientific problem, paragraph, four connected phenomena, scientific importance, unknowns, intended programme-level contribution, and practical capability are recorded.
- Four overarching research questions are established: Representation; Computation; Computational Failure and Recovery; Causal Improvement.
- The programme-level scientific objective and priority cover all four questions; no single experiment or error-propagation mechanism defines the programme.
- A proposed programme-level hypothesis has been added, clearly distinguished from hypotheses for individual investigations.
- A–M is a research-direction landscape to be organized under the four pillars, not a separate set of pillars. Deferred or marked irrelevant
- Repository implementation details (folder layout, naming, versioning, README, decision register, handoff file) are deferred until repository work.
- Section A2 source-hierarchy governance and A3 research-governance procedures are marked irrelevant for the current stage.
- Model names and methods listed as candidates are not approved; they remain options only.
- W/S/P is a candidate decomposition for one intermediate-information/error investigation, not a programme-wide definition or approved design.
- The intermediate-information/error investigation is one candidate direction within RC; its hypothesis must not be generalized to the whole programme. Still unresolved
- Scope boundaries and operational definition of reasoning/multi-step computation.
- Exact mapping and prioritisation of A–M under RQ1–RQ4.
- Literature gap, closest precedents, novelty boundaries, and priority paper reads.
- Programme-level hypothesis approval; investigation-specific hypotheses and competing explanations for active investigations.
- Model/checkpoint selection and instrumentation validation.
- Task families, benchmark construction, and ground truth.
- Unit of analysis and operational definitions.
- Intervention and control design.
- Primary outcomes, sample size, statistical analysis, and baselines.
- Generalisation targets and claim boundaries.
- Compute feasibility, pilot criteria, and experiment-readiness gate. Exit condition: The programme should move to detailed experimental execution only after the relevant scientific scope, active research question, hypotheses, model/task choices, operational definitions, intervention controls, measurements, generalisation claims, and feasibility criteria have been resolved for the investigation being run.
