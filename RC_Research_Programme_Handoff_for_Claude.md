# RC Research Programme --- Handoff for Claude

**Prepared:** 19 November 2026\
**Purpose:** Establish a reliable shared context for research-gap
analysis and programme development.\
**Status:** Working handoff. It records the current direction and
constraints; it does not claim that the first research question,
experiment, or novelty claim has been approved.

------------------------------------------------------------------------

## 1. Instructions for Claude

Use this document as the programme-level source of truth for the current
discussion, alongside the two existing repositories linked below.

1.  Read this handoff before proposing experiments or changing the
    research direction.
2.  The repositories are independent projects. Do not merge them, rename
    them, delete them, or assume one is the implementation home for
    another.
3.  Do not reproduce repository contents in this document. The
    repository links are provided because their contents are already
    available in Claude's context.
4.  Treat repository facts and prior experimental results as claims to
    verify against the live repository, raw logs, and source files. A
    designed protocol, script, offline test, or README statement is not
    automatically a completed model experiment.
5.  Do not select the first RC problem because it is convenient or
    because code already exists. Novelty and scientific importance come
    first.
6.  Do not turn the candidate questions below into approved experiments.
    The first problem remains open pending a comparative literature-gap
    and feasibility review.
7.  Do not edit repositories, create branches, launch paid compute, run
    model experiments, freeze a benchmark, preregister, or make
    irreversible research decisions without explicit approval.
8.  Be a critical research collaborator. Identify weak premises, crowded
    areas, confounds, alternative explanations, and reasons not to
    pursue a direction. Preserve disagreement and uncertainty.

## 2. The three research directions --- keep them distinct

### RvC --- Retrieval versus Computation

Repository: https://github.com/Adya6714/retrieval-vs-computation

RvC is an existing, independent behavioural research project. Its
central concern is how LLM performance and robustness change under
controlled transformations, and what behavioural evidence can
distinguish pattern familiarity from execution of a computational
procedure.

Its existing value is its measurement instrument and empirical history:
task banks, W1--W6 transformations, programmatic verification,
model-running/logging and analysis infrastructure, plus CCI and TEP
components. Some mechanistic work is pilot-level; not every designed
extension has been run.

**Current disposition:** Preserve RvC as its own research project and
repository. Do not absorb it into RC or RR. Do not make the corrected
v1.1 rerun an immediate prerequisite for RC. Consider that rerun
separately, if its value for the RvC paper/possible CAISc erratum
justifies the effort.

**Potential relationship to RC:** Reuse specific task-generation,
transformation, verification, or analysis components only after an
asset-level audit establishes that they answer the selected RC question.
Reuse does not imply repository merger or wholesale porting.

### RR --- Reasoning Reliability

Repository: https://github.com/Adya6714/reasoning-reliability

RR is an independent research direction/framework for diagnosing and
improving reasoning failures. Its methodological ideas include measuring
a failure, localising its source, intervening, verifying the effect, and
testing generalisation. It contains proposed taxonomies and experimental
designs, including the UpdateLedger state-tracking proposal.

RR is not to be described as a completed experimental programme merely
because detailed protocols exist. Its implementation and empirical
status must be checked directly.

**Current disposition:** Preserve RR as a separate repository and
research direction. Do not delete it, rename it RC, or automatically
make it RC's codebase. Do not assume the existing UpdateLedger proposal
is the right first RC experiment.

**Potential relationship to RC:** Its diagnose → localise → intervene →
verify → generalise logic may inform RC's methodology. Any specific
protocol or code should be reused only after checking scientific fit and
implementation status.

### RC --- Reasoning Computation (new, independent programme)

RC is a genuinely independent third research programme with its own
scientific question, eventual experiments, and a new repository when the
research question and first protocol have been selected.

**Working scientific direction:** Mechanisms of computation and
reliability in large language models.

**Long-term ambition:** Understand how neural networks internally
represent and execute computational procedures, why those procedures
fail, and how mechanistic understanding can guide improvements to model
representations, computation, training, and eventually architectures.

**Provisional central question:**

> How do language models internally represent, update, and use
> computational state during multi-step reasoning, and what determines
> whether errors in these processes are corrected or propagated?

This is a programme-level framing, not a demonstrated novelty claim and
not a commitment to a particular first task.

**The key distinction to investigate:**\
- **Representation:** Is the relevant computational variable or state
encoded internally, and in what form? - **Computation:** How is that
state transformed or updated across the model's computation? -
**Utilisation:** Does the information that is represented actually
influence the answer or subsequent computation?

The programme should connect internal representations to computation and
causal use. A probe that decodes a variable is not, by itself, evidence
that the model uses that variable causally.

## 3. Scientific principles and decision rules

These principles govern RC:

1.  **Better models are the objective.** Papers, benchmarks,
    interpretability analyses, and tools are means, not ends. The
    long-term aim is to learn something that can improve LLMs and
    potentially inform better architectures.
2.  **Novelty before convenience.** Do not choose a problem merely
    because RvC or RR already contains a benchmark, code, or protocol.
3.  **One problem end to end.** Do not attempt to study all 17 proposed
    RR failure types. Select one scientifically important and tractable
    failure, build a complete experimental pipeline around it, establish
    whether the method works, and only then consider generalisation.
4.  **Causal claims require causal evidence.** Decodability,
    correlation, prediction, and behavioural improvement are different
    kinds of evidence. Use interventions with appropriate
    random/unrelated controls before claiming causal use.
5.  **No inflated generalisation.** A successful intervention on one
    task does not establish general reasoning reliability. A correlation
    between two failure types does not establish a shared mechanism.
6.  **Prior art must be checked deeply.** Read full papers where
    possible. Record exact pages, sections, figures, tables, methods,
    model families, data, baselines, and limitations.
7.  **Preserve uncertainty.** Mark each statement as a published result,
    author interpretation, our interpretation, hypothesis, proposed
    experiment, implemented infrastructure, completed experiment,
    observed result, or unknown/not checked.
8.  **No silent decisions.** Claude may research, compare, critique, and
    propose. The PI approves the thesis, first problem, protocol,
    benchmark freeze, spending, compute runs, and repository changes.

## 4. Provisional research questions

These are connected agenda-level questions, not four simultaneous
experiments or four promised papers.

-   **RQ1 --- Representation:** What is the internal representation of a
    computational state or intermediate variable, and how does it differ
    between successful and failed executions?
-   **RQ2 --- Computation and failure:** How does a model transform
    internal state during multi-step reasoning, and where does a
    computational error first arise?
-   **RQ3 --- Error persistence and recovery:** Under what conditions is
    an incorrect intermediate computation corrected, ignored, or
    propagated?
-   **RQ4 --- Causal improvement:** Can a targeted change to the
    relevant internal computation improve reliability while preserving
    other capabilities and generalising beyond the original task?

The first study should answer one sharply bounded question end to end.
The broader questions should not force the first experiment to answer
everything.

## 5. Candidate first problems for comparative assessment

Do not choose yet. Compare these candidates, and add alternatives if the
literature suggests a more important unanswered problem.

  -----------------------------------------------------------------------
  Candidate               Scientific question     Possible theoretical
                                                  connection
  ----------------------- ----------------------- -----------------------
  A. State updating       How does a model        Learning Mechanics Q4
                          maintain and update     
                          computational state?    

  B. Error correction     What computational      Q4, possibly Q12
                          mechanism enables or    
                          prevents recovery from  
                          an incorrect            
                          intermediate result?    

  C. Goal completion      What internal mechanism Q4
                          determines when a       
                          multi-step computation  
                          is complete?            

  D. Constraint           How are rules           Q4, Q10
  maintenance             represented,            
                          maintained, and applied 
                          across extended         
                          computation?            

  E. Computation under    What mechanisms allow a Q4, Q11
  transformation          learned procedure to    
                          remain invariant across 
                          different               
                          representations?        
  -----------------------------------------------------------------------

For each candidate, establish:

1.  What exactly has already been established?
2.  Which papers identify the relevant internal mechanisms?
3.  Which papers provide causal interventions, and what do those
    interventions actually establish?
4.  What remains unexplained rather than merely untested on another
    benchmark?
5.  What competing explanations exist?
6.  What is the smallest decisive experiment that separates those
    explanations?
7.  What result would change how we design, train, or architect better
    LLMs?
8.  Can the study be completed with accessible open-weight models and
    realistic compute?
9.  What are the main confounds, measurement limitations, and kill
    criteria?

Score each candidate separately on: - scientific importance; - novelty /
size of the actual gap; - mechanistic tractability; - experimental
feasibility; - potential architectural or training implications.

Do not collapse these into one opaque score. Explain trade-offs.

## 6. Prior-art starting points already identified

These are important starting points, not an exhaustive literature
review. Claude must read the papers and independently search for further
work before making a novelty assessment.

### 6.1 Entity tracking across state changes

**Tang et al. (ICML 2026), "Do Language Models Track Entities Across
State Changes?"**\
https://proceedings.mlr.press/v306/tang26ah.html

The paper studies multiple state-changing operations in natural-language
entity-tracking tasks. Its abstract reports that models aggregate
relevant information at the final query position rather than
incrementally tracking world state, identifies a fragile global
suppression-tag mechanism for REMOVE, and demonstrates a mechanistic
intervention that partially addresses the issue.

**Implication for RC:** A generic claim that LLMs fail to update state,
do not update incrementally, or use a fragile state-tracking mechanism
is not a defensible novelty claim by itself. Any state-updating proposal
must explain what is genuinely beyond this work: different computational
structure, task regime, mechanism, causal test, or architectural
insight.

Code associated with the paper:
https://github.com/PootieT/entity-tracking-mi/

### 6.2 Stale binding and context updates

**Guo et al. (2026), "When Context Changes: Understanding Update
Failures in LLMs."**\
https://arxiv.org/abs/2609.38866

The paper introduces Controlled In-Context Memory (CICM) for updated
facts in conversations and agent logs. Its abstract reports that updated
values can remain decodable even when the model answers with an old
value; component tests identify attention drift favouring old values;
and an attention intervention can correct many stale-value errors in the
tested settings.

**Implication for RC:** "The correct value is still represented but the
model selects an old value" and "attention drift causes stale answers"
are already investigated claims. A new state-tracking benchmark or
another stale-value condition is insufficient novelty without a sharper
unresolved mechanism or a materially stronger causal/architectural
contribution.

### 6.3 Error propagation in reasoning traces

**Nguyen, Pham, and Nguyen (EMNLP 2026), "Tracing Error Propagation in
Reasoning Language Models."**\
https://aclanthology.org/2026.emnlp-main.1559/

The ACL Anthology record reports local predictability of step-level
errors, a distinction between recoverable and unrecoverable traces using
counterfactual resampling, and retrospective decoding of persistent
errors from final-step representations.

**Implication for RC:** Merely predicting errors, distinguishing
recoverable from unrecoverable traces, or showing that error signals
persist through a trace is not enough. A stronger question would need to
explain or causally alter the computation responsible for recovery or
propagation, and establish incremental value over this prior work.

### 6.4 Learning Mechanics connections

**Learning Mechanics --- Open Questions:**\
https://learningmechanics.pub/openquestions

The most relevant starting points are:

-   **Q4 --- Formal definition of features:** Can features, circuits,
    and mechanisms be given precise mathematical definitions grounded in
    first principles? This is the strongest initial theoretical
    connection for defining what it means for a model to represent a
    computational variable or state.
-   **Q11 --- Quanta of learning:** Does learning in realistic large
    models decompose into fundamental units? This is a possible later
    developmental question; do not assume behavioural transitions imply
    discrete mechanism formation.
-   **Q10 --- Representational similarity:** In what sense do models
    trained differently learn similar representations? This is a later
    cross-model question after a mechanism is understood in one model.
-   **Q12 --- Low-rank training steps:** Potentially relevant if a later
    intervention or training study makes it necessary; exploratory, not
    a foundation for the first study.

Do not attach RC to all open questions. Use them only where they sharpen
a testable scientific question.

## 7. What is explicitly not approved

-   The existing RR UpdateLedger experiment is **not approved as RC's
    first experiment**. Its novelty must be reassessed in light of Tang
    et al. and Guo et al.
-   "State tracking" is not automatically the first problem simply
    because UpdateLedger is already specified.
-   "Error correction" is not automatically novel because the literature
    already studies recoverability and error propagation.
-   The competence-signal / difficulty-probe /
    inference-compute-allocation programme in the separate 19 November
    working brief is **not the agreed RC thesis**. Treat it as a
    separate historical/proposed direction. Do not merge it into RC
    unless the PI explicitly reopens that decision.
-   Do not port the RvC runner into RR or make RR the merged programme
    home.
-   Do not start by running experiments. First determine what is known,
    what has actually been implemented, what is novel, and what the
    smallest decisive experiment would be.
-   Do not design a new architecture before establishing the
    computational limitation it is meant to solve.

## 8. Repository and asset handling

The existing repositories are context and possible sources of reusable
assets, not destinations for RC.

-   Keep RvC and RR intact and independent.
-   RC will receive a new repository only after the first question and
    approved protocol are sufficiently defined.
-   Before reuse, make an asset inventory that distinguishes:
    implemented code; offline-tested code; completed model runs; raw
    logs; analysed results; pilot results; written designs; and
    unverified claims.
-   For every proposed reused component, explain why it fits the
    selected scientific question and what validation or adaptation is
    needed.
-   Do not modify either existing repository without explicit
    authorization.

## 9. Research workflow and deliverables

### Phase 0 --- Research-gap selection (current phase)

1.  Audit the live RvC and RR repositories and identify reusable assets
    without merging projects.
2.  Build a literature matrix for candidates A--E and any additional
    candidates discovered.
3.  Read the closest prior work in full and document exact overlap and
    differences.
4.  Map Learning Mechanics Q4, Q10, Q11, and Q12 only where relevant.
5.  Develop competing hypotheses for the strongest candidates.
6.  Design the smallest decisive experiment for each serious candidate.
7.  Compare scientific importance, novelty, mechanistic tractability,
    feasibility, and architectural implications.
8.  Return a decision brief with a recommendation, counterarguments,
    unresolved uncertainties, and explicit PI decisions.

### Phase 1 --- Select one problem

Only after Phase 0: - select one failure/problem; - define the target
phenomenon operationally; - define competing explanations; - establish
behavioural evidence and task validity; - specify internal measurements
and their limits; - identify a causal intervention only if the evidence
supports a specific target; - define controls, held-out generalisation
tests, statistical analysis, and kill criteria.

### Phase 2 --- Approve and implement

Only after PI approval: - write a complete experiment protocol; - create
the new RC repository; - implement only what the approved experiment
requires; - validate task generation and gold answers independently; -
run a small pilot before any scale-up; - seek approval before paid
compute or larger runs.

### Required format for every research finding

-   Claim and exact supporting source location.
-   Full citation and stable URL.
-   Method, experimental setup, model families, data, and baselines.
-   Result, units, and uncertainty where available.
-   Limitations and alternative explanations.
-   What the paper establishes versus what its authors infer.
-   Relevance to each RC candidate.
-   Novelty implications and direct overlap.
-   Confidence level and unchecked points.
-   Questions requiring PI decision.

### Required final Phase 0 deliverable

A concise but evidence-rich **Research Gap and First-Experiment Decision
Brief** containing: 1. ranked candidates with separate criterion scores;
2. closest prior art and exact overlap; 3. strongest remaining gaps; 4.
competing hypotheses; 5. smallest decisive experiment for each finalist;
6. model/data/compute feasibility; 7. kill criteria and risks; 8.
recommendation and strongest argument against it; 9. decisions requiring
PI approval.

## 10. Roles and approval boundaries

Claude may act as: - literature reader; - novelty auditor; -
experiment-intelligence analyst; - research scout; - critical scientific
reviewer; - research advocate (steelman a candidate, without inventing
evidence); - experiment designer; - implementation planner.

Claude must pause before: - changing the research thesis or scope; -
selecting or dropping the first research problem; - freezing tasks,
benchmarks, or preregistration; - launching model or compute runs; -
spending money; - editing, merging, or deleting repositories; -
presenting an interpretation as an established result.

The PI remains the decision-maker. The purpose of Claude's work is to
improve the quality of the decision, not to make the decision silently.

------------------------------------------------------------------------

## 11. Source and status note

This handoff synthesises the current RC discussion and the
repository/programme materials supplied in this conversation. It
deliberately distinguishes the agreed RC direction from the separate
competence-signal programme brief.

The three literature entries above were checked against
publisher/official records available on 19 November 2026: - Tang et al.,
PMLR / ICML 2026. - Guo et al., arXiv:2609.38866. - Nguyen et al., ACL
Anthology / EMNLP 2026. - Learning Mechanics, Open Questions page.

The literature list is a starting set, not a claim of exhaustive
coverage or proof of novelty. All candidate-specific novelty claims
remain open until the full comparative review is complete.
