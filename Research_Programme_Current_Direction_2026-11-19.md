# Research Programme: Current Direction and Working Plan

**Version:** 1.0\
**Date:** 19 November 2026\
**Status:** Working research brief. Proposed work is not presented as
completed work.

## 1. Research goal

Understand what a model's internal state knows about its own competence,
when that knowledge forms during training, and whether it can be used to
allocate inference compute more effectively.

The central distinction is whether an internal signal reflects **actual
model competence** or merely **the apparent difficulty or surface form
of a question**. The programme then asks whether this signal remains
useful during extended reasoning and when it emerges during training. A
compute-allocation router is a downstream application; the scientific
questions come first.

## 2. Research questions

### Q1 --- Competence versus perceived difficulty

**Question:** When a model signals that it may fail, does that signal
track its actual competence, or mostly the apparent difficulty or
surface form of the question?

**E1 design:** Generate approximately 300 base problems per family with
matched canonical and transformed variants. Run each form five times;
cache residual-stream activations at final prompt positions; train
success and difficulty probes on canonical forms only; evaluate on
variants. Compare probe-score changes with accuracy changes. Include
shuffled-label, text-only/TF-IDF and length baselines.

**Falsification condition:** Probe-score changes from canonical to
variant forms are unrelated to actual accuracy changes.

### Q2 --- Competence signals during reasoning

**Question:** Why does the competence signal weaken as reasoning becomes
longer, and can useful information be recovered by probing during
generation?

**E2 design:** Evaluate at low, medium and high thinking effort. Cache
activations at 0%, 10%, 25% and 50% of reasoning traces. Evaluate probes
by position and effort. Compare a mid-reasoning router (continue, stop
or escalate) against a pre-generation router on cost and accuracy.

**Falsification condition:** Mid-reasoning probes add no useful
information over the pre-generation probe at any reasoning effort.

### Q3 --- When competence signals form during training

**Question:** At what point during training does the competence signal
emerge, and does it emerge alongside surface-invariant computation?

**E3 design:** Evaluate approximately 20 OLMo 3 7B pretraining
checkpoints, stage boundaries and available SFT, DPO and RL checkpoints.
Measure canonical accuracy, variant accuracy and competence-probe
quality. Estimate per-family onset times and test order, sharpness and
the stage at which the variant gap closes.

**Falsification condition:** Competence-signal onset and
surface-invariance onset are unrelated across task families and training
stages.

## 3. Shared experimental design

**Task families** - Arithmetic word problems. - Algorithmic tasks: coin
change, weighted interval scheduling and shortest path. - Planning:
Blocksworld and Mystery Blocksworld. - State tracking: read versus
computed values, using the UpdateLedger design.

**Matched variants** - Canonical form. - W3a: nonce/entity renaming. -
W3b: new cover story. - W6: changed numbers.

The purpose is to vary surface form while preserving the underlying
problem and controlling human difficulty.

**Evaluation principles** - Five samples per item and condition for
success-rate estimates. - Gold answers generated or checked
programmatically, not authored or judged by an LLM. - Keep behavioural,
mechanistic, training and held-out data distinct. - Include noise-floor
and statistical-power checks. - A probe showing information is decodable
does not by itself establish that the model uses that information
causally.

## 4. Models and roles

  -----------------------------------------------------------------------
  Model                               Role
  ----------------------------------- -----------------------------------
  Qwen3.5-9B                          Lower-cost pilot and debugging
                                      model before scaling

  Qwen3.5-27B                         Main white-box model for Q1 and Q2

  Gemma 3 27B                         Replication model

  OLMo 3 7B checkpoints               Training-development study for Q3

  Astra and Fable                     Frontier behavioural references and
                                      potential router targets
  -----------------------------------------------------------------------

The programme assigns internal inspection to open, inspectable models.
Frontier models are behavioural references; do not assume their
internals are available.

## 5. Programme structure and repositories

The earlier Retrieval vs Computation (RvC) and Reasoning Reliability
(RR) work now support one research programme.

-   **RvC is measurement infrastructure and an archive/library.** Its
    generators, transformations, verification and probes support
    controlled measurement of competence and surface invariance.
-   **Reasoning Reliability is the working home for the merged programme
    and new code.** The programme recommends porting the RvC v1.1 runner
    and related components into `reasoning-reliability/src/rr/`.
-   The 17 reasoning-failure types and 8 proposed abilities are a
    pool/taxonomy for possible later task families, not a mandate to
    study all failures now.
-   State tracking / read-versus-computed values is a fourth task family
    feeding Q1 and Q2, not a separate competing programme.

**Repositories** - RvC:
https://github.com/Adya6714/retrieval-vs-computation --- branch recorded
in programme materials: `v11-rerun`. - Reasoning Reliability:
https://github.com/Adya6714/reasoning-reliability --- branch recorded in
programme materials: `programme-architecture`.

Do not modify either repository without explicit authorization.

## 6. Existing assets: status, not results

  -----------------------------------------------------------------------
  Asset                               Status recorded in programme
                                      materials
  ----------------------------------- -----------------------------------
  RvC v1.1 runner, clients,           Tested offline; model IDs still
  verifiers, bank hashing, QA gates   need replacement/verification
  and analysis                        before real runs

  Legacy RvC bank                     1,379 usable items across 219 base
                                      problems; 200 rewrites unverified;
                                      W3 is a cover-story isomorph

  RvC v2 design (generators,          Designed, not built
  transforms, eight probes and code   
  layout)                             

  Mechanistic extraction/probing code Older implementation exists; tested
                                      on Qwen2.5 0.5B/7B

  Qwen2.5-7B mechanistic results      398 rows exist;
                                      base-versus-instruct comparison has
                                      not been analysed

  UpdateLedger state-tracking         Specified; no code; sign-off
  protocol                            pending

  Confidence-signal plan              Designed; includes written
                                      confidence, sample agreement, gold
                                      log-probability, JEV and rule-based
                                      baselines

  RR `src/rr` runner                  Placeholder; intended to receive
                                      the ported RvC runner

  Literature notes                    Notes exist, but some reported
                                      numbers remain unchecked
  -----------------------------------------------------------------------

A design, script or offline test must not be described as a completed
model experiment.

## 7. Work sequence and gates

### Phase A --- Set up

-   Add a programme-level `PROGRAMME.md` to Reasoning Reliability and
    link it from the RvC README.
-   Port the tested RvC runner, clients, verifiers, bank loader, QA
    gates and analysis into RR.
-   Update and verify model configurations.
-   Confirm GPU availability for the Qwen pilot.

### Phase B --- E1 pilot on existing items

-   Sanity-check the anchor competence-probing result on GSM8K and MATH
    with a small model.
-   Port activation capture to the selected Hugging Face model
    implementation.
-   Select approximately 50 verified base problems from the existing
    bank.
-   Run Qwen3.5-9B first, then Qwen3.5-27B, with five samples per
    condition and thinking both off and on.
-   Train success and difficulty probes on canonical items and evaluate
    on variants.

**Gate A:** Canonical probe AUROC at least 0.70, and at least 30 pairs
with an accuracy change of 0.4 or more. If the gate fails, revisit item
difficulty or model choice before scaling.

### Phase C --- Build item generators

-   Build arithmetic, algorithmic and planning generators and
    transformations (W3a, W3b, W6 and rename ladder), with two solvers
    and QA gates.
-   Build the UpdateLedger state-tracking generator.
-   Add a retrieval-only control family.
-   Use pilot variance for power simulation, then freeze counts and
    preregister.

### Phase D --- Main E1 and E2 runs

-   Run E1 on generated items with Qwen3.5-27B and replicate on Gemma 3
    27B.
-   Include the controlled-exposure validation arm: seen versus unseen
    items after LoRA, plus a model source report.
-   Run E2 probes at 0%, 10%, 25% and 50% of reasoning traces at three
    effort levels.
-   Compare mid-reasoning routing with pre-generation routing and
    always-think.

**Gate B:** The first paper is supported if Q1 gives a clean answer
about whether the signal tracks competence or is fooled by rewording,
and E2 establishes where the signal goes during reasoning.

### Phase E --- E3 checkpoint sweep

-   Pilot on three OLMo 3 7B checkpoints (early, middle and final) and
    check for floor effects.
-   If viable, run the broader checkpoint and training-stage sweep.
-   Preregister the study.

### Phase F --- Frontier and downstream application

After Gate B: - Evaluate Astra and Fable behaviour on the same items. -
Compare router cost and accuracy against always-think. - Treat
continual-learning/update interventions (SFT, RL, targeted LoRA) as a
later stage.

## 8. Paper sequence

**First paper:** E1 + E2 --- *Does the competence signal read the model
or the question, and does it survive thinking?*

**Second paper:** E3 --- when the signal forms during training.

The corrected RvC v1.1 rerun is optional and later, primarily for a
possible CAISc erratum. It is not the first required step of the current
programme.

## 9. Scientific-integrity rules

1.  Check prior-art claims against full papers where possible, not
    abstracts alone.
2.  Every quantitative claim from a paper needs a page, table, figure or
    section reference.
3.  Label statements as published result, author interpretation, our
    interpretation, hypothesis, proposed experiment, implemented
    infrastructure, completed experiment, observed result, or
    unknown/not checked.
4.  Decodability is not causal use.
5.  Use causal interventions (patching, ablation or steering) only after
    behavioural/probe evidence identifies a sufficiently specific
    target; include random and unrelated controls.
6.  Do not claim novelty until an independent novelty audit checks
    adjacent and competing work.
7.  Preserve disagreement and uncertainty; do not force consensus.
8.  No agent synthesis becomes a research decision without PI approval.

## 10. Research-agent responsibilities

Agents help investigate this programme; they do not silently rewrite it.

-   **Literature reader:** reads papers deeply; records methods,
    assumptions, datasets, models, baselines, results, limitations and
    exact evidence locations.
-   **Experiment-intelligence agent:** reconstructs how experiments were
    actually run and what their results establish.
-   **Novelty auditor:** independently searches for prior work that
    overlaps with or invalidates each proposed contribution.
-   **Research scout:** monitors new papers, preprints, repositories and
    public researcher discussions; records source, date and link.
-   **Scientific reviewer:** attacks assumptions, confounds, measurement
    validity, statistics and alternative explanations.
-   **Research advocate:** makes the strongest evidence-based case for a
    promising hypothesis without inventing support.
-   **Experiment designer:** proposes protocols only after literature
    and novelty review; states controls, sample sizes, analysis and kill
    criteria.
-   **Implementation planner:** converts an approved protocol into a
    Cursor-ready specification; does not edit or run code.
-   **Results analyst:** evaluates returned results against
    preregistered criteria and distinguishes positive, negative, mixed
    and inconclusive outcomes.
-   **Supervisor:** coordinates agents and returns evidence-backed
    decision briefs.

**Required format for each finding** - Claim and exact supporting source
location. - Method, experimental setup, models, data and baselines. -
Result, units and uncertainty where available. - Limitations and
alternative explanations. - Relevance to Q1, Q2 or Q3. - Novelty
implications. - Confidence and unchecked points. - Questions requiring
PI decision.

**Approval gates:** Agents may search, read, compare, critique and
prepare proposals. They must pause before changing the thesis,
selecting/dropping a direction, freezing a benchmark or preregistration,
spending money, launching model/compute runs, editing repositories,
merging branches or treating an interpretation as established.

## 11. Immediate next actions

1.  Confirm that the programme and repository branch references remain
    current.
2.  Audit Q1 literature and the anchor competence-probing work.
3.  Independently audit novelty for Q1, especially competence versus
    difficulty under matched surface transformations.
4.  Reconstruct E1 pilot dependencies and identify what is ready versus
    missing.
5.  Present evidence, disagreements and a short list of decisions for PI
    approval.

**Do not begin by running experiments. First establish what is already
known, what has actually been implemented, what remains proposed, and
whether the intended contribution survives a serious prior-art audit.**

------------------------------------------------------------------------

## Source and version note

This brief is based primarily on **Research Programme: Goal, Design and
Implementation Plan** dated 19 November 2026, including its research
questions, shared design, asset inventory, programme decisions and
implementation phases. The older **Reasoning Reliability Pipeline,
Version 7 (10 November 2026)** is treated as historical supporting
material only where the November 19 programme incorporates or
repositions its ideas.

Open decisions and unverified claims are preserved as open. This is a
working research handoff, not a claim that proposed experiments have
been completed.
