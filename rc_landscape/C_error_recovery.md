# RC Landscape C: RQ3, How Errors Arise, Persist and Get Recovered in Multi-Step LLM Reasoning

Prepared 2026-11-19 for the RC programme (PI: Adya). Research only: no experiments, no compute, no repository edits.
Skills used: literature-scout, whose evidence standards this report follows. Paper-investigator-style close reading was done directly, using WebFetch of arXiv HTML full texts, for the core papers.

**Coverage caveat (read first).**
- This pass used up its shared web-search budget. Some leads could not be searched and are listed as "unverified / not fetched" in Section 9.
- Every paper below was checked against its arXiv abstract page or a full-text HTML/PDF fetch, except where marked [from prior knowledge, verify].
- Numbers come from the fetched text. Where a fetch summarised a figure rather than a table, the report says so.

**Labels.** Each paper card uses these labels, from left to right along the evidence ladder:
- **DEC** = decodability
- **LOC** = localization
- **CAU** = causal involvement
- **ROLE** = computational role
- **GEN** = generalization

**Evidence tags.** [R] = reported finding. [A] = author interpretation. [I] = my interpretation. [H] = hypothesis.

---

## 0. Executive summary

1. **Decodability is well established.** Correctness and error information can be decoded from hidden states across many models and tasks:
   - Final-trace probe AUROC up to 0.95–0.98 on MATH-500 (Yuan et al. 2026).
   - Intermediate-answer probes above 0.7 AUROC in R1 distills, with good calibration (Zhang et al. 2025).
   - 3-digit addition error detectors above 90% (Sun et al., EMNLP 2025).
   - Detection of injected errors at AUROC ≈ 1.0 (Phan et al. 2026).
2. **Generalization of these probes is weak and contested:**
   - Cross-dataset transfer fails (Orgad et al.).
   - MATH→ARC transfer gives AUROC 0.54–0.55 (Yuan).
   - Cross-domain transfer is near chance and specificity fails (Ikramullah & Hwang, NeurIPS 2026 workshop).
   - Probes do not localize the failing step better than a trace-length rule (Subhnil et al., NeurIPS 2026 workshop).
   - Simple surprisal baselines rival the probes (Ikramullah & Hwang).
3. **The "inert vs causal" contradiction is mostly a difference of object, operation, timing and outcome, not a clean empirical conflict.** Papers reporting inertness intervene on one of two things:
   - (a) outcome-trained correctness readouts, by projecting them out, blending or patching (Yuan; Jia & Mu; Nwadike et al.); or
   - (b) the verbal backtracking event itself (Varma & Singh).
   They measure final accuracy on the model's own natural errors.

   Papers reporting effects add other kinds of direction:
   - behaviour-contrast directions: "critique" (Phan), "belief" (Yang & Jia), "self-reflection" (Zhu), "backtracking" (Venhoff);
   - content-correction directions taken from gold trajectories (LPSR, Gupta & Kumar);
   - a specific computation feature (CRV, Zhao et al.).
   They mostly measure behaviour frequency, verifier/judge accuracy, recovery from *injected* errors, or retraction.

   Where both camps measure accuracy on natural errors, both see small effects: Yuan reports +2–4 pts from steering; Phan reports +1–3 pts on standard benchmarks.
4. **Error propagation is established behaviourally:**
   - snowballing (Zhang et al. 2023);
   - self-conditioning (Sinha et al. 2025);
   - error propagation rising 16× from GSM8K to BBH multistep arithmetic (Jia & Mu 2026).
   It is poorly understood mechanistically. No paper shows *how* a wrong intermediate value is carried forward and re-used at the circuit level in a natural reasoning trace.
5. **Recovery is common for injected errors and rare for natural ones.** Phan et al.:
   - Injected arithmetic errors are silently "recovered" in 41–78% of R1-distill runs.
   - Recovery in natural (uninjected) CoTs is 0–1.9%.
   Recovery depends on error salience and the evidence available in context (Yee et al. 2024).

   This asymmetry is the most important design constraint for RQ3 [I]. Error-injection results may not describe how models handle their *own* errors.
6. **Verbal self-correction is often decorative for the answer.** Evidence:
   - Varma & Singh: removing or inserting corrections leaves accuracy unchanged in R1-Distill-Llama-8B.
   - NoWait: suppressing "wait" shortens CoT 27–51% with no utility loss.
   - Rezazadeh & Davoodi: late backtracking bursts mark incorrect traces.
   - Chen et al.: format repair masquerades as self-correction.

   Counter-evidence that verbal correction can matter:
   - budget forcing with "Wait" raises AIME24 accuracy 50→57% (s1);
   - appending "Wait" cuts the self-correction blind spot 89.3% (Tsui).
   **Status: contested.**

---

## 1. Evidence cards: internal error and correctness signals

### 1.1 Hidden Error Awareness in Chain-of-Thought Reasoning: The Signal Is Diagnostic, Not Causal
- **Source:** Aojie Yuan, Zhiyuan Julian Su, Haiyue Zhang, Yi Nian, Yue Zhao. arXiv:2605.09502v1, 10 May 2026. https://arxiv.org/abs/2605.09502
  - Venue: arXiv. A third-party notes site files it under "ICML 2026", but I could not confirm this on an official page (unverified).
- **RQ:** Do hidden states encode trace correctness, beyond what the text shows? Can that signal be used to fix errors?
- **Models and data:**
  - Models: Qwen2.5-1.5B/3B/7B/14B/32B/72B, Llama-3.1-8B, Phi-3.5-mini, DeepSeek-R1-Distill-Qwen-7B.
  - Data: MATH-500 (100 problems to train the probe, 200 held out); ARC-Challenge as a cross-domain check.
- **Method:**
  - Probe: L2 logistic regression on the hidden state at the *last token of the complete CoT*, with the best layer chosen by CV AUROC. The label is final-answer correctness.
  - Interventions:
    1. Projection-removal "steering": h′ = h − α(h·ŵ)ŵ, for α ∈ {0.5, …, 8}.
    2. Probe-guided best-of-N.
    3. Probe-triggered self-correction prompt.
    4. Blend patching of whole hidden states from correct traces.
- **Results [R]:**
  - Probe AUROC: .953/.956 CV/eval for 3B; .977 CV for 72B; .852 eval for DS-R1-7B.
  - Baselines on 3B: self-consistency (N=5) .823, P(True) .721, verbalized confidence .674.
  - From the first step only: AUROC 0.787 for 3B, against 0.590 for a TF-IDF text classifier.
  - Verbalized confidence is 4.55/5 for wrong traces vs 4.87/5 for correct ones.
  - Steering: 3B goes .53→.55–.56 at α ≤ 5 and drops to .47 at α = 8. 7B goes .60→.60–.64.
  - Best-of-N with the probe is about random and below majority vote. For 3B at N = 12: probe .62, majority vote .75, oracle .88.
  - Self-correction: about ±1–3 pts.
  - Blend patching at α = 0.5 sends 3B accuracy to 0.00.
- **Ladder:** DEC strong. LOC by layer only. CAU tested, but only through removal/blend operations on an outcome-trained readout. ROLE not addressed. GEN weak (ARC transfer 0.54–0.55).
- **Limitations and alternatives:**
  - Steering layer and position are unreported, as is the self-correction threshold τ.
  - Mixed-outcome subsets are small (n = 13–24; n = 14 for DS-R1).
  - Interventions were run on only 2–3 models.
  - [I] The probe is read *after* the whole trace, so it may encode consequences of the error (e.g. answer-format cues, downstream inconsistency) rather than a signal the model could use upstream.
  - [I] Projecting out a readout direction is not expected to fix a computation even if the model uses that readout. A detector being removed does not create a corrector.
  - [I] The small steering gains (+2–4 pts) carry no CI and come from n ≈ 100–200, so "no effect" is not strongly established either.
- **Unanswered:**
  - Does *additive*, *conditional*, *early* intervention at the error site do better?
  - What does the probe read?
- **Verification:** partially verified (full HTML read; some parameters absent from the paper).

### 1.2 Decorative Backtracking: Verbalized Self-Correction Is Neither Necessary Nor Sufficient in a Reasoning Distill
- **Source:** Shrey Varma, Saihej Singh. NeurIPS 2026 workshop "Interpretability as a Science" (poster). https://neurips.cc/virtual/2026/166055 ; OpenReview https://openreview.net/forum?id=9L8OAvBCzO
  - The OpenReview page was blocked by a browser check, so only the abstract was read.
- **Model and task:** DeepSeek-R1-Distill-Llama-8B on MATH-500.
- **Method:**
  - A "force-answer probe" reads the model's intended answer at mid-chain positions, using within-chain, same-truncation contrasts.
  - Necessity test: SAE-feature knockout, text excision of the correction, and difference-in-means direction ablation at three layers.
  - Sufficiency test: insert synthetic corrections (three phrasings) at wrong-answer points, and clamp the internal carrier on.
- **Results [R, from the abstract]:**
  - Removing the correction leaves accuracy unchanged (equivalence within ±0.10; BF01 = 3.5–4.7 on the held-out split).
  - DiM ablation *raises* accuracy.
  - Inserting corrections: 9.5% rescued vs a 9.1% baseline.
  - The clamp arm failed its manipulation check.
  - The answer distribution (entropy, modal mass) is unchanged.
  - Correction markers coincide with a real residual shift (d_z ≈ 0.70–0.76), but the shift predicts answer change only at chance (AUROC 0.44–0.49).
- **Ladder:** DEC and LOC of the correction event: yes. CAU for the final answer: negative, for the operations tested. ROLE: [A] "decorative with respect to the answer". GEN: one model, one task.
- **Limitations:**
  - Single distill model; workshop paper.
  - The sufficiency claim rests on text insertion only.
  - [I] Necessity-null could also arise from redundancy: the answer may be fixed by several pathways.
- **Verification:** abstract-level only.

### 1.3 Reasoning Models Know When They're Right: Probing Hidden States for Self-Verification
- **Source:** Anqi Zhang, Yulin Chen, Jane Pan, Chen Zhao, Aurojit Panda, Jinyang Li, He He. arXiv:2504.05419 (Apr 2025). https://arxiv.org/abs/2504.05419
- **Models and data:**
  - R1-Distill-Llama-8B/70B, R1-Distill-Qwen-1.5B/7B/32B, QwQ-32B; Llama-3.1-8B-Instruct as control.
  - GSM8K, MATH, AIME, KnowLogic.
- **Method:**
  - Traces are chunked at "wait" / "double-check" keywords.
  - Gemini 2.0 Flash labels the correctness of each intermediate answer.
  - Probe: 2-layer MLP on the last-layer hidden state at the chunk's final token. Many probes collapse to linear.
- **Results [R]:**
  - ROC-AUC above 0.7 throughout; above 0.9 for Qwen-32B on AIME. ECE mostly below 0.1.
  - OOD: MATH→GSM8K AUC 0.83.
  - Correctness is decodable before the answer is fully generated: peak accuracy 79%, and 5–14 pts lower at earlier positions.
  - As an early-exit verifier: 24% fewer tokens at equal accuracy (88.2%, R1-Distill-Llama-8B, MATH).
  - The non-reasoning control probe is "much worse".
- **Interpretation:** [A] Models "encode a sense of correctness but do not use it". [I] This is exactly the diagnostic-not-causal pattern, documented a year before Yuan et al.
- **Ladder:** DEC strong; GEN moderate within math; CAU not tested.
- **Verification:** verified (HTML).

### 1.4 LLMs Know More Than They Show: On the Intrinsic Representation of LLM Hallucinations
- **Source:** Hadas Orgad, Michael Toker, Zorik Gekhman, Roi Reichart, Idan Szpektor, Hadas Kotek, Yonatan Belinkov. arXiv:2410.02707 (v4, May 2025). https://arxiv.org/abs/2410.02707
  - ICLR 2025 [from prior knowledge, verify].
- **Results [R]:**
  - Truthfulness information concentrates in the exact-answer tokens.
  - Error detectors do *not* generalize across datasets.
  - Internal states predict the *type* of error.
  - Models sometimes encode the correct answer while generating a wrong one.
- **Relevance:** The basis for "know more than show". The non-universality of the signal is a GEN warning for RQ3.
- **Verification:** abstract verified; specific models (Mistral-7B, Llama-3-8B variants) [from prior knowledge, verify].

### 1.5 Probing for Arithmetic Errors in Language Models
- **Source:** Yucheng Sun, Alessandro Stolfo, Mrinmaya Sachan. EMNLP 2025 main, pp. 8111–8128. https://aclanthology.org/2025.emnlp-main.411
- **Models:** Gemma-2-2B-IT; Phi-3-mini in the appendix.
- **Method and results [R]:**
  - Probes decode *both* the model's predicted digit and the correct digit from hidden states.
  - Error detectors reach 94.6–95.8% on 3-digit addition.
  - Detectors trained on pure arithmetic transfer to addition-only GSM8K CoT, reaching up to about 85%.
  - Free-form CoT: best detector 72.08%.
  - Probe-triggered re-prompting corrects 11.80% of flagged wrong steps (178 true positives, 22 false positives of 685 steps) and preserves about 100% of correct steps.
- **Ladder:** DEC of correct and predicted values; small practical CAU via the prompt (not activation); GEN within arithmetic formats.
- **Relevance:** [I] The cleanest setting where a "correct answer" representation coexists with a wrong output. This is a natural testbed for RQ3 "why the correct value doesn't win".
- **Verification:** verified (PDF).

### 1.6 Semantic Entropy Probes
- **Source:** Jannik Kossen, Jiatong Han, Muhammed Razzak, Lisa Schut, Shreshth Malik, Yarin Gal. arXiv:2406.15927 (2024). https://arxiv.org/abs/2406.15927
- **Results [R]:**
  - Linear probes approximate semantic entropy from a single generation, avoiding the 5–10× sampling cost.
  - They generalize OOD better than accuracy probes.
- **Relevance:** An uncertainty-target alternative to correctness labels. A possible control target for RQ3 probes.
- **Verification:** abstract.

### 1.7 Stress-Testing Hidden-State Error Probes in LLMs
- **Source:** Azka Ikramullah, Seong Oun Hwang. NeurIPS 2026 workshop (poster). https://neurips.cc/virtual/2026/166049 ; https://openreview.net/forum?id=FTU3dF10kR
- **Setup:** Qwen2.5-1.5B-Instruct and SmolLM2-1.7B-Instruct. Matched clean/error pairs: GSM8K (160) and ProofWriter (120). Probes only at block 0.
- **Results [R]:**
  - GSM8K AUROC goes from 0.500 at the input to about 0.69–0.70 after attention/MLP.
  - ProofWriter is near chance, and cross-domain transfer is near chance.
  - A step-surprisal baseline reaches 0.948/0.910.
  - Matched clean patches shift probe scores about as much as *mismatched* patches.
- **Proposed falsification criteria [A]:**
  1. Cross-domain generality.
  2. Beating simpler predictors.
  3. Intervention specificity.
- **Limitations:** Tiny models; only the first block; small n.
- **Relevance:** A methodological template for RQ3 controls.
- **Verification:** abstract.

### 1.8 Effectiveness of Hidden-State Probes for Localizing Reasoning Failures
- **Source:** Shubham Subhnil, Yannis Belkhiter, Erik Miehling, Adam Dahlgren Lindström, Elizabeth Daly. NeurIPS 2026 workshop; arXiv:2610.22046. https://neurips.cc/virtual/2026/166022
- **Results [R]:** On incorrect traces from an 8B reasoning model, a calibrated correctness probe:
  - misses 82% of single-step-unrecoverable cases;
  - misses 52% of retry-would-succeed cases.
  - A different probe training design reverses this ordering.
  - No probe locates the failing step better than a trace-length rule. At 4B, the best probe never beats the rule in 10 paired runs.
- **Relevance:** A direct negative result on LOC of the error step.
- **Verification:** abstract.

### 1.9 On Reasoning Correctness Directions
- **Source:** Munachiso Samuel Nwadike et al. (Kentaro Inui senior). arXiv:2610.25464 (Oct 2026). https://arxiv.org/abs/2610.25464 (code released)
- **Setup:** A 3M-parameter model trained from scratch on ChainSearch (Countdown plus explicit search/backtracking). Directions found by probes, mean differences and direct optimisation.
- **Results [R]:**
  - Significant correctness directions exist.
  - "none of the resulting directions consistently improves reasoning under causal intervention."
- **Relevance:** A controlled replication of the inertness result in a fully observable model. Even *directly optimised* directions fail, which argues against "wrong probe" as the only explanation [I].
- **Verification:** abstract.

### 1.10 When Do LLMs Admit Their Mistakes? Understanding the Role of Model Belief in Retraction
- **Source:** Yuqing Yang, Robin Jia. arXiv:2505.16170 (v4, Aug 2026). https://arxiv.org/abs/2505.16170
- **Models and data:**
  - Llama3.1-8B-Instruct, Qwen2.5-7B-Instruct, Olmo2-7B-Instruct; Llama3.1-70B for probing.
  - Model-specific WIKIDATA and CELEBRITY continuation sets; a GSM8K pilot.
- **Method:**
  - Belief probe and difference-in-means vector trained on *external* UTQA truthfulness data.
  - Steering is added only at the last answer token, at early-to-middle layers (e.g. Llama layers 6–14, α = 1.2).
- **Results [R]:**
  - Baseline retraction recall is ≤ 0.26 (precision about 0.77–0.99).
  - Belief− steering raises recall to 0.70–0.93 (Llama WIKIDATA 0.2579→0.9268). Belief+ drives it to about 0.
  - Patching attention *value* vectors reproduces most of the effect (0.9784 vs full-steer 0.9717 on WIKIDATA).
  - GSM8K (188 initially wrong): Belief− gives 37.77% accuracy vs 17.55% for Belief+. Steering covers layers 0–18 at the first incorrect token plus the 9 before it.
  - SFT improves retraction mainly by improving belief accuracy.
- **Ladder:** DEC; LOC (layers, attention-value pathway); CAU strong for *retraction behaviour*; partial ROLE (belief → attention to answer → verification); GEN limited (directions from WIKIDATA do not transfer).
- **Limitations:**
  - Factoid QA; the GSM8K result is preliminary.
  - [I] No unsteered resampling control is reported in the extracted text. Even Belief+ yields 17.55% on initially-wrong items, so part of the gain may be generic perturbation or resampling.
- **Relevance:** The strongest evidence that an *internal belief-of-wrongness* direction (distinct from an outcome-trained readout) causally drives a correction behaviour. It sits on the "causal" side.
- **Verification:** verified (HTML).

### 1.11 The Hidden Signal of Verifier Strictness (VerifySteer)
- **Source:** Yefan Zhou, Yilun Zhou, Austin Xu, Soroush Vosoughi, Shafiq Joty, Jiang Gui. arXiv:2605.20745 (May 2026). Code: https://github.com/YefanZhou/VerifySteer
- **Results [R]:**
  - Accept/reject tendency is encoded near the verification-paragraph boundary.
  - Uniform steering trades error catching against certifying correct steps. *Selective* (routed) steering beats prompt and steering baselines on ProcessBench and Hard2Verify, using 4–7× less compute than self-consistency.
- **Relevance:** Shows conditionality matters, which is consistent with LPSR's static-steering null.
- **Verification:** abstract.

### 1.12 Pretty Linear Liars: Unregularized Probes Favor Causally Unfaithful Features
- **Source:** Karl Emneby, Julian Yocum, Cameron Allen. NeurIPS 2026 workshop. https://neurips.cc/virtual/2026/166037
- **Results [R]:**
  - OLS probes amplify low-variance, spuriously correlated directions.
  - Causal faithfulness first rises and then falls with ridge strength. At the optimum, probe directions resemble intervention-optimised ones (toy model and Llama-2-7B).
- **Relevance:** [I] Directly relevant to whether "inert" results stem from probe directions that are decodable but not used. Yuan used C = 0.1 L2 with standardisation; its effect on causal faithfulness is untested.
- **Verification:** abstract.

---

## 2. Evidence cards: error injection and corrupted reasoning

### 2.1 Decoding the Critique Mechanism in Large Reasoning Models
- **Source:** Hoang Phan, Quang H. Nguyen, Hung T. Q. Le, Xiusi Chen, Heng Ji, Khoa D. Doan. arXiv:2603.16331 (v2, 22 May 2026). https://arxiv.org/abs/2603.16331 ; code https://github.com/mail-research/lrm-critique-vectors
- **Models and data:**
  - Qwen3-4B, R1-Distill-Llama-8B, R1-Distill-Qwen-14B, R1-Distill-Qwen-32B.
  - Authors' GSM8K-Error and MATH500-Error sets: one GPT-5-generated arithmetic error at the earliest plausible step, inserted after `<think>`, with the trace truncated after the error.
  - ProcessBench, BIG-Bench Mistake; AIME24/25, GSM8K, MATH500.
- **Method:**
  - Critique vector = difference in means of *final-answer-token* activations between "wrong-thinking / right-answer" runs and clean correct runs (1,000 GSM8K train items).
  - Steering adds α·v at one layer, post-MLP, at *every* generation step (unconditional), with α ∈ [−1, 1].
- **Results [R]:**
  - Hidden recovery (correct answer, uncorrected thinking): 55–78% on GSM8K-Error for R1 models; 41–59% on MATH500-Error. Explicit corrections are below 6%.
  - Qwen3-4B mostly backtracks explicitly (42.7% / 81.9%).
  - **Natural CoTs: recovery 0–1.9%.**
  - Probe AUROC for the critique state: ≈ 0.996–1.000.
  - Logit lens on the vector surfaces tokens such as "wrongly", "Nope", "Wait".
  - ProcessBench accuracy change at α = +1: +1.75 to +2.53 pts. At α = −1: −1.48 to −4.19.
    - The text claims "5% on all models"; Table 12 does not support that.
  - BIG-Bench Mistake: up to +7.32 (R1-8B).
  - Budget forcing on GSM8K-Error, Qwen3-4B: 77% → "nearly 90%" at α = +1, and about 50% at α = −1 (from a figure).
  - Standard benchmarks: mixed, small changes. AIME has n = 30, so 3.3 pts = one problem.
  - OOD MATH-derived vector at α = −1 on R1-32B: −20.15 on ProcessBench.
  - A token-embedding "wrong" control gives small, inconsistent effects.
- **Ladder:**
  - DEC: yes.
  - CAU: yes, for detection behaviour and recovery from injected errors, in both directions. *Negative* steering hurts more than positive helps.
  - ROLE: [A] "hidden critique"; mechanism not shown.
  - GEN: weak to AIME. [A] AIME errors reflect missing knowledge.
- **Alternatives:**
  - [I] The vector is a *behaviour/state* contrast (models that ended up right despite a bad trace), not an outcome readout.
  - [I] Negative-α damage may be generic off-manifold disruption.
  - [I] Injected GPT-5 errors are off-policy and salient (cf. Yee et al.), which inflates recovery.
- **Verification:** verified (HTML, about 90% of the text read).

### 2.2 From Decorative to Load-Bearing: Task Difficulty Shapes the Causal Role of Chain-of-Thought
- **Source:** Renee Jia, Di Mu. arXiv:2609.25366v1 (Sep 2026). https://arxiv.org/abs/2609.25366
- **Models and data:** Gemma-2-9B-IT, Llama-3.1-8B-Instruct, DeepSeek-R1-Distill-Qwen-7B. GSM8K, MMLU, BBH. 28,584 continuations.
- **Method:**
  - Perturb one step at 25/50/75% depth with 7 perturbation types, truncate, and force continuation.
  - Classify the outcome as A = silent bypass, B = self-correction, C = error propagation.
  - Probes, then additive steering at layer 21 along the C-vs-non-C probe direction, α ∈ [−10, 10]. Multi-direction variants with k ∈ {2, 4, 8}.
- **Results [R]:**
  - Error propagation rises 16× from GSM8K to BBH multistep arithmetic.
  - Difficulty explains 98.8% of explained deviance; perturbation type explains 0.8%.
  - Gemma: C = 3.9% on GSM8K vs 40.9% on BBH. Llama: C = 62.8% on MMLU. R1-distill C is low (2.7–16.8%).
  - Probes: bypass AUROC 0.85 (layer 10); C-vs-non-C 86.2% (MLP, layer 28).
  - Single-direction steering: **0 flips in 11,556 generations**, with random directions equally null.
  - k = 8 multi-direction steering flips 24.6% of C cases (14/57; CI 15.1–37.1).
- **Ladder:** DEC good; CAU weak (additive only); GEN across 3 models.
- **Limitations:**
  - 7–9B only.
  - The A/B boundary is judge-sensitive, while C labels are robust.
  - Difficulty is defined by base accuracy, which confounds it with competence.
- **Relevance:** [I] The strongest large-n "readable but not controllable" result, using *additive* steering, which addresses one weakness of Yuan.
- **Verification:** verified (HTML).

### 2.3 Dissociation of Faithful and Unfaithful Reasoning in LLMs
- **Source:** Evelyn Yee, Alice Li, Chenyu Tang, Yeon Ho Jung, Ramamohan Paturi, Leon Bergen. arXiv:2405.15092 (v2, Sep 2024). https://arxiv.org/abs/2405.15092
- **Models and data:** GPT-4-0314, Claude-3 Opus, Llama-3-70B-Chat. MultiArith, ASDiv, SVAMP, GSM8K, with 300 correct CoTs per model × dataset.
- **Results [R]:**
  - Large errors (+101) are recovered more than small ones (+1). GPT-4: 77%→100%.
  - Claude-3 Opus recovers mostly *unfaithfully* (faithful only about 3–5%).
  - Recovery by error type (GPT-4): copying errors 95–99%; calculation errors 74–79%; *propagated* calculation errors 26–54%.
  - Faithful and unfaithful recovery respond oppositely to manipulations.
- **Interpretation:** [A] Distinct mechanisms. [I] Recovery is a function of contextual evidence for the correct value. This predicts that single-error injections into otherwise correct traces will overstate recovery relative to natural errors, which are internally consistent.
- **Verification:** verified (HTML).

### 2.4 Measuring Faithfulness in Chain-of-Thought Reasoning
- **Source:** Tamera Lanham et al. (Anthropic). arXiv:2307.13702 (2023). https://arxiv.org/abs/2307.13702
- **Results [R]:**
  - Adding mistakes, truncating and paraphrasing the CoT show that reliance on the CoT varies widely across tasks.
  - Larger models are less faithful on most tasks.
- **Relevance:** The origin of the "adding mistakes" paradigm.
- **Verification:** abstract.

### 2.5 Can Large Reasoning Models Improve Accuracy on Mathematical Tasks Using Flawed Thinking?
- **Source:** Amjith, Dusad, Muramalla, Shah. arXiv:2512.17079 (Dec 2025).
- **Setup:** Qwen3-4B GRPO-trained on prefixes with a single injected error (MATH-lighteval).
- **Results [R]:**
  - Accuracy on flawed prefills: 24% (mixed training) vs 19% (standard RL).
  - Clean-only RL is *worse* than base (19% vs 20%).
  - Clean accuracy is unchanged at 41%.
- **Verification:** abstract.

### 2.6 Training Reasoning Models on Saturated Problems via Failure-Prefix Conditioning
- **Source:** Minwu Kim, Safal Shrestha, Anubhav Shrestha, Keith Ross. arXiv:2601.20829 (v2 May 2026).
- **Results [R]:**
  - RLVR on prefixes of rare failed trajectories reduces degradation under misleading prefixes.
  - There is a mild cost to adherence to correct early reasoning.
- **Verification:** abstract.

### 2.7 Rethinking Reflection in Pre-Training
- **Source:** Essential AI (Darsh J Shah, Peter Rushton, Somanshu Singla et al.). arXiv:2504.04022 (Apr 2025).
- **Results [R]:**
  - Deliberately corrupted CoTs are used across pre-training checkpoints.
  - Self-correction appears early and improves.
  - OLMo2-7B at 4T tokens shows it on all 6 tasks.
- **Relevance:** Training-dynamics angle for RQ3 (when recovery emerges). Links to RC's checkpoint interests.
- **Verification:** abstract.

### 2.8 Self-Correction Bench: The Self-Correction Blind Spot
- **Source:** Ken Tsui. arXiv:2507.02778 (v3, Aug 2026).
- **Setup:** 14 open non-reasoning models.
- **Results [R]:**
  - 64.5% blind spot: identical errors are fixed when user-attributed but not when model-attributed.
  - SFT on 5,306 correction traces gives −76.0%.
  - Appending "Wait" gives −89.3%.
  - A conversational-role direction causally gates correction.
- **Relevance:** Capability vs activation. Origin attribution (self vs other) is an RQ3 variable.
- **Verification:** abstract.

### 2.9 Spectral Origins of the Self-Correction Blind Spot (SPARC)
- **Source:** Ingrid Petrova, Luan Vejsiu. arXiv:2607.09803 (Jul 2026).
- **Claims [R]:**
  - Theory: the blind spot occurs iff the spectral radius of an error-propagation operator (a product of attention Jacobians) is ≥ 1.
  - Reports 3.2% RMSE prediction.
- **Caveat [I]:** The 89.3% figure is identical to Tsui's, so there is possible reuse. The strong iff claims need scrutiny. Unvetted.
- **Verification:** abstract.

### 2.10 Reasoning Models Confabulate to Defend Injected Beliefs About Their Own Requests
- **Source:** Yang Ou. arXiv:2611.17958 (13 Nov 2026).
- **Results [R]:**
  - Activation-injected concepts take over the model's account of its request in 47/48 cells.
  - True-topic answers stay below 5% even after a warning.
  - Attention to the true request rises, but is causally inert.
- **Relevance:** Internal corruption propagates *and* is rationalized. Also warns that attention maps look on-task.
- **Verification:** abstract.

---

## 3. Evidence cards: self-correction, backtracking and reflection

### 3.1 Large Language Models Cannot Self-Correct Reasoning Yet
- **Source:** Jie Huang, Xinyun Chen, Swaroop Mishra, Huaixiu Steven Zheng, Adams Wei Yu, Xinying Song, Denny Zhou. ICLR 2024. arXiv:2310.01798
- **Results [R]:** Intrinsic self-correction without external feedback does not improve reasoning and sometimes degrades it.
  - Prior gains came from oracle stopping [from prior knowledge, verify].
- **Verification:** abstract.

### 3.2 When Can LLMs Actually Correct Their Own Mistakes? A Critical Survey
- **Source:** Ryo Kamoi, Yusen Zhang, Nan Zhang, Jiawei Han, Rui Zhang. TACL 2024 (DOI 10.1162/tacl_a_00713). arXiv:2406.01297
- **Conclusions [R]:**
  - Prompted self-correction with the model's own feedback is unproven, except on well-suited tasks.
  - It works with reliable external feedback or large-scale fine-tuning.
  - The paper provides an experimental checklist.

### 3.3 LLMs Cannot Find Reasoning Errors, but Can Correct Them Given the Error Location
- **Source:** Gladys Tyen, Hassan Mansoor, Victor Cărbune, Peter Chen, Tony Mak. arXiv:2311.08516 (2023/24); BIG-Bench Mistake dataset.
- **Results [R]:** Localization is the bottleneck. Given the location, correction improves on 5 tasks.
- **Relevance:** [I] This suggests decomposing recovery into detection → localization → recomputation. Subhnil (1.8) shows probes also fail at localization.

### 3.4 Understanding Reasoning in Thinking Language Models via Steering Vectors
- **Source:** Constantin Venhoff, Iván Arcuschin, Philip Torr, Arthur Conmy, Neel Nanda. arXiv:2506.18167 (v4 Oct 2025).
- **Models:** R1-Distill Qwen-1.5B, Qwen-14B, Llama-8B.
- **Method:**
  - Difference-of-means vectors for annotated behaviours: backtracking, uncertainty, example testing, and others.
  - Backtracking layers: L12 (Llama-8B), L17 (Qwen-1.5B), L29 (Qwen-14B).
- **Results [R]:**
  - Positive steering increases a behaviour's frequency; negative steering decreases it.
  - **Accuracy is not measured** (confirmed in the full text).
- **Relevance:** [I] Not in contradiction with inertness. The paper establishes CAU for *verbal behaviour*, not for correctness.
- **Verification:** verified (HTML).

### 3.5 Base Models Know How to Reason, Thinking Models Learn When
- **Source:** Venhoff, Arcuschin, Torr, Conmy, Nanda. arXiv:2510.07364 (v4 Jul 2026).
- **Results [R]:**
  - Across 9 base/thinking pairs, hybrid models (base + steering vectors + a learned "when" classifier) recover about 76% of the gap for RL-trained models and about 11% for SFT-trained ones.
  - [A] RL teaches *when* to deploy existing mechanisms.
- **Relevance:** Timing/conditionality as the key variable. This is consistent with LPSR and VerifySteer.

### 3.6 Reasoning-Finetuning Repurposes Latent Representations in Base Models
- **Source:** Jake Ward, Chuqiao Lin, Constantin Venhoff, Neel Nanda. arXiv:2507.12638 (Jul 2025).
- **Results [R]:**
  - A base-model (Llama-3.1-8B) direction induces backtracking in R1-Distill-Llama-8B but not in the base model.
  - The effect is not explained by token-level features.

### 3.7 Internal States Before Wait Modulate Reasoning Patterns
- **Source:** Dmitrii Troitskii, Koyena Pal, Chris Wendler, Callum McDougall. Findings of EMNLP 2025, pp. 18640–18649.
- **Method and results [R]:**
  - Crosscoders on R1-Distill-Llama-8B and its base model.
  - Latent attribution finds features that promote or suppress "wait".
  - Interventions link these features to restarting, recalling, uncertainty and double-checking.
  - The abstract gives no numbers.

### 3.8 The Geometry of Self-Verification in a Task-Specific Reasoning Model
- **Source:** Andrew Lee, Lihao Sun, Chris Wendler, Fernanda Viégas, Martin Wattenberg. arXiv:2504.14379 (2025).
- **Results [R]:**
  - In an R1-recipe CountDown model, GLU weights encode "success"/"incorrect".
  - Previous-token heads drive verification.
  - Disabling as few as 3 heads disables self-verification.
  - Related components exist in the base model and in R1.
- **Ladder:** LOC and CAU for *verification behaviour* in a toy-ish setting. The best existing circuit-level verification result.

### 3.9 Thought Anchors: Which LLM Reasoning Steps Matter?
- **Source:** Paul C. Bogdan, Uzay Macar, Neel Nanda, Arthur Conmy. arXiv:2506.19143 (v4; listed as under review at ICLR 2026). Tool: thought-anchors.com
- **Setup:** R1-Distill-Qwen-14B (and Llama-8B); 20 MATH problems; 100 resamples per sentence.
- **Results [R]:**
  - Planning and uncertainty-management (backtracking) sentences have the highest counterfactual importance.
  - Active computation is lower under resampling but highest under forced-answer importance.
  - Receiver heads attend to anchors; ablating them hurts accuracy more than ablating random heads.
- **Relevance:** [I] Partly in tension with Varma & Singh, who find backtracking decorative.
  - Possible reconciliation: Thought Anchors measures the effect of *resampling a different sentence* (changing the plan), while Varma & Singh *excise/insert the correction marker* while preserving content.
  - Uncertainty sentences may matter because of the plan change they introduce, not the verbal marker itself [H].

### 3.10 Thought Branches: Interpreting LLM Reasoning Requires Resampling
- **Source:** Uzay Macar, Paul C. Bogdan, Senthooran Rajamanoharan, Neel Nanda. arXiv:2510.27484 (v2 Apr 2026).
- **Results [R]:**
  - Off-policy CoT edits give small, unstable effects compared with on-policy resampling.
- **Relevance:** [I] Critical methodological point. Error *injection* is off-policy and may systematically misestimate how models handle their own errors. This supports the injected-vs-natural asymmetry seen in Phan.

### 3.11 s1: Simple Test-Time Scaling
- **Source:** Muennighoff et al. arXiv:2501.19393 (2025).
- **Results [R]:** Budget forcing (appending "Wait") raises AIME24 accuracy 50→57% for s1-32B.

### 3.12 Wait, We Don't Need to "Wait"! (NoWait)
- **Source:** Chenlong Wang et al. arXiv:2506.08343 (2025).
- **Results [R]:** Suppressing reflection tokens cuts CoT 27–51% with no utility loss across 5 R1-style series and 10 benchmarks.
- **Relevance:** Behavioural corroboration of "decorative" reflection, at least on average.

### 3.13 From Emergence to Control: Probing and Modulating Self-Reflection in Language Models
- **Source:** Xudong Zhu, Jiachen Jiang, Mohammad Mahdi Khalili, Zhihui Zhu. arXiv:2506.12217 (2025).
- **Results [R]:**
  - Reflection-inducing probing raises Qwen2.5's self-reflection rate 0.6%→18.6%.
  - A self-reflection vector gives up to +12% accuracy when strengthened and lower cost when weakened.
- **Caveat [I]:** "Up to" figure; check per-benchmark variance and controls. One of the few reports of *accuracy* gains from a reflection direction.

### 3.14 The Shape of Overthinking: Backtracking Bursts in Long Reasoning Traces
- **Source:** Navid Rezazadeh, Arash Gholami Davoodi. arXiv:2605.27965 (May 2026).
- **Results [R]:**
  - Annotated 6,000 Qwen3-8B AIME traces.
  - Early isolated repairs mark correct traces; late, clustered, severe backtracks mark incorrect ones.
  - Burst-aware early exit beats length cutoffs at shallow depths.

### 3.15 The Calibration Floor: Format Repair Can Masquerade as Self-Correction
- **Source:** Mingguang Chen, Bo Qu, Licheng Wang. arXiv:2608.04355 (Aug 2026).
- **Results [R]:**
  - Format effects exceed content effects (p = 1.7e-3, 12 cells).
  - Constrained decoding closes a median 71% of the gap.
  - In frontier models the content margin is 0 in all 5 cells.
- **Relevance:** Any RQ3 recovery metric must separate content from parseability.

### 3.16 Structure Enables Effective Self-Localization of Errors in LLMs (Thought-ICS)
- **Source:** Samanta et al. arXiv:2602.02416 (v2 May 2026).
- **Results [R]:** Structured thought steps improve self-localization, giving a 20–40% correction lift given oracle-verified incorrectness.

### 3.17 Inject a Turn, Not a Token (UPTURN)
- **Source:** Jiwon Jeon, Myungsik Cho, Jeonghye Kim, Youngchul Sung. arXiv:2610.13672 (Oct 2026).
- **Results [R]:**
  - A learned 130K-parameter selector chooses where to inject a correction *user turn*.
  - Inline token injections did not reliably redirect.
  - Beats self-correction and reflection-token baselines.
- **Relevance:** [I] Consistent with Tsui's role-gating. *Who* raises the flag matters.

### 3.18 Endogenous Resistance to Activation Steering in Language Models (ESR)
- **Source:** Alex McKenzie et al. (Graziano senior). arXiv:2602.06941 (v3 Jul 2026).
- **Models:** Llama-3.3-70B; Llama-3.1-8B; Gemma-2-2B/9B/27B. Goodfire / GemmaScope SAEs.
- **Results [R]:**
  - Under off-topic SAE-latent steering, Llama-3.3-70B explicitly recovers 3.8% of the time (multi-attempt 7.4%). Other models are below 1%.
  - Zero-ablating 26 contrastively-found latents: ESR 3.8%→2.8%, multi-attempt 7.4%→5.5%. Random-latent ablation gives 4.2% (within CI).
  - Meta-prompting raises ESR to 14.8%.
- **Ladder:** CAU (partial, about 25%) for *internal* off-track-detection latents driving recovery behaviour. Scale-dependent.
- **Relevance:** Recovery from *internally injected* perturbations, a third error-origin type besides text injection and natural errors.

### 3.19 Latent Phase-Shift Rollback (LPSR)
- **Source:** Manan Gupta, Dhruv Kumar. arXiv:2604.18567 (Apr 2026).
  - Note: the co-author name matches the PI's former supervisor. Memory says RC's advisor is not him; flagged only as context.
- **Setup:** Llama-3-8B-Instruct on MATH-500; Llama-3-70B-Instruct via OpenRouter as a reference.
- **Method:**
  - Monitor the layer-16 residual stream. A cosine gate (τ = 0.6) plus an entropy gate (τ = 2.5) detects a "phase shift".
  - Roll the KV cache back one token and add α·δ*, with α = 0.1.
  - δ* is chosen from 142 orthogonalised k-means centroids of *(gold teacher-forced state − wrong-trajectory state)* at the first phase shift.
- **Results [R]:**
  - 44.0% vs 28.8% for standard AR (McNemar p < 1e-15).
  - Prompted self-correction: 19.8%. Best-of-16: 36.2%.
  - **Static steering without detection or rollback: 29.0%**, i.e. no effect.
  - Detection AUC peaks at layer 14 (0.718); accuracy peaks at layer 16. [A] A "detection–correction dissociation".
  - Detector precision .784, recall .267.
  - AIME: no gain (8.3% for both).
- **Alternatives [I]:**
  - The steering basis is derived from *gold solutions* on the training split, so this is closer to injecting correct-content directions than to using the model's own error signal.
  - The 28.8% baseline and the 70B API figure (35.2% vs 40–42% published) suggest a weak baseline setup.
  - A single model; ablations of rollback-only and random vectors were not found in the fetched text.
- **Relevance:** The clearest evidence that *conditional, timed* intervention can work where static steering fails. Independent replication is needed.
- **Verification:** partially verified (first third of the HTML).

### 3.20 Provable Benefits of RLVR over SFT for Reasoning Models: Learning to Backtrack Efficiently
- **Source:** Stanley Wei, Juno Kim. arXiv:2606.22938 (Jun 2026). Theory only.
- **Claims [R]:** Exponential separation in inference compute; SFT on golden paths fails to learn efficient backtracking.

### 3.21 Thinking Sparks!: Emergent Attention Heads in Reasoning Models During Post Training
- **Source:** Yein Park, Minbyul Jeong, Jaewoo Kang. arXiv:2509.25758 (v2 Apr 2026).
- **Results [R]:**
  - Post-training creates specialized heads. GRPO activates and prunes them in a way that tracks reward.
  - Stronger heads are linked to both hard-problem success and overthinking errors on easy tasks.

### 3.22 Evidence for Feature-Specific Error Correction in LLMs
- **Source:** Francisco Ferreira da Silva, Stefan Heimersheim. arXiv:2606.24964 (Jun 2026); NeurIPS 2026 workshop.
- **Results [R]:**
  - Residual activations resist small perturbations, and resist them less along feature directions.
  - An L^p model with p > 2 for feature directions (p ≈ 2 for random/PCA controls) holds across 6 models (Gemma-2-9B, Qwen3-1.7B, Llama-3.1-8B, Mistral-7B, Aya-8B, Yi-9B).
- **Relevance:** [I] "Error correction" here means low-level noise suppression in superposition, not reasoning recovery. It is a mechanism that could *absorb* small steering interventions. This is one candidate explanation for why weak additive steering often does nothing [H].

---

## 4. Evidence cards: error propagation and compounding

### 4.1 How Language Model Hallucinations Can Snowball
- **Source:** Muru Zhang, Ofir Press, William Merrill, Alisa Liu, Noah A. Smith. arXiv:2305.13534 (2023); ICML 2024 [from prior knowledge, verify].
- **Results [R]:** ChatGPT and GPT-4 commit to early wrong answers and justify them, yet recognise 67% / 87% of those false claims when asked separately.

### 4.2 The Illusion of Diminishing Returns: Measuring Long Horizon Execution in LLMs
- **Source:** Akshit Sinha, Arvindh Arun, Shashwat Goel, Steffen Staab, Jonas Geiping. arXiv:2509.09677 (v3 Mar 2026).
- **Task:** Retrieve-then-compose running sum over a key→integer dictionary, with plan and knowledge given.
- **Results [R]:**
  - Qwen3-32B falls below 50% within 15 turns.
  - Single-turn horizon at ≥ 80% accuracy: GPT-5 2176 steps, Claude-4 Sonnet 432, Grok 4 384, Gemini 2.5 Pro 120.
  - **Self-conditioning:** injecting prior *erroneous* turns at controlled rates lowers turn-100 accuracy. This persists for large models (Kimi-K2, DeepSeek-V3, Qwen3-235B) but not for Qwen3 *thinking* models.
  - Horizon ≈ ln(s)/ln(p).
- **Relevance:** A clean synthetic paradigm for RQ3 persistence, with controllable error-rate history. Its mechanism is unexplored, which is an opening.

### 4.3 Faith and Fate: Limits of Transformers on Compositionality
- **Source:** Nouha Dziri et al. arXiv:2305.18654 (2023); NeurIPS 2023 [from prior knowledge, verify].
- **Results [R]:**
  - Linearized subgraph matching.
  - Theoretical argument that performance decays rapidly with compositional depth.

### 4.4 Limited Reasoning Space: The Cage of Long-Horizon Reasoning in LLMs
- **Source:** Zhenyu Li, Guanlin Wu, Cheems Wang, Yongqiang Zhao. arXiv:2602.19281 (v2 Mar 2026).
- **Claims [R]:** Theoretical (a stochastic dynamical system) argument that an optimal compute range exists and over-planning harms. Proposes the Halo MPC planner.
- **Caveat:** No numbers in the abstract; models unnamed.

### 4.5 Inverse Scaling in Test-Time Compute
- **Source:** Gema et al. (Anthropic Fellows). arXiv:2507.14417 (v2 Dec 2025).
- **Results [R]:** Longer reasoning lowers accuracy on constructed tasks, through distraction, overfitting to framing, spurious correlations and loss of constraint tracking.

### 4.6 Do NOT Think That Much for 2+3=? (overthinking) and Thoughts Are All Over the Place (underthinking)
- **Sources:** Chen et al. arXiv:2412.21187; Wang et al. arXiv:2501.18585 (Tencent, 2025).
- **Results [R]:**
  - Overthinking: redundant verification on easy problems.
  - Underthinking: frequent thought switching correlates with wrong answers; a TIP penalty improves accuracy.

### 4.7 Chain-of-Thought Reasoning In The Wild Is Not Always Faithful
- **Source:** Iván Arcuschin, Jett Janiak, Robert Krzyzanowski, Senthooran Rajamanoharan, Neel Nanda, Arthur Conmy. arXiv:2503.08679 (v6 Jun 2026).
- **Results [R]:**
  - Implicit post-hoc rationalization reaches up to 13% for production models (R1 0.37%, Sonnet 3.7-thinking 0.04%).
  - Unfaithful illogical shortcuts in hard math.
- **Relevance:** Silent recovery and silent error are both faithfulness failures.

### 4.8 Measuring and Curing Reasoning Rigidity
- **Source:** Abhinaba Basu, Pavan Chakraborty. arXiv:2603.22816 (v3 Apr 2026).
- **Results [R]:**
  - Step necessity is 74–88% for o4-mini.
  - Grok-4 reasoning mode: 1.4% vs 7.2% for non-reasoning mode.
  - The integrity score predicts error detection (ρ = 0.66, p = 0.026, small n).
- **Caveat:** Bold theoretical claims; unvetted.

---

## 5. Evidence cards: circuit-level verification

### 5.1 Verifying Chain-of-Thought Reasoning via Its Computational Graph (CRV)
- **Source:** Zheng Zhao, Yeskendir Koishekenov, Xianjun Yang, Naila Murray, Nicola Cancedda (FAIR / Edinburgh). arXiv:2510.09312 (v2 Feb 2026). Venue not stated.
- **Setup:**
  - Llama-3.1-8B-Instruct with per-layer TopK transcoders (131k features, k = 128); attribution graphs via circuit-tracer.
  - Synthetic Boolean (126k steps, 0.2% incorrect), Arithmetic (155k steps, 1.2% incorrect), GSM8K (8.7k steps, 6.6% incorrect).
- **Results [R]:**
  - AUROC with structural graph features + gradient boosting: 75.87 / 92.47 / 70.17 vs best baselines 58.81 / 76.45 / 62.55.
  - Cross-domain transfer is poor: some cells fall below chance (44.37, 45.77).
  - Causal claim = **one example**: clamping last-layer transcoder feature 91814 (multiplication) to 0 fixes 7×14=98 → correct 147. A second case appears in the appendix.
  - Labels: human–LLM κ = 0.26.
- **Ladder:** DEC (structure); LOC (features); CAU anecdotal (n = 1–2); GEN poor.
- **Relevance:** [I] Its intervention targets the *faulty computation feature*, not an error-awareness readout. It is therefore not evidence against Yuan, but evidence that local recomputation is possible when the faulty component is identified.
- **Verification:** verified (HTML).

### 5.2 Mechanistic Interpretability of Chain-of-Thought Reasoning via Sequential Activation Patching
- **Source:** Murat Dura, Serkan Öztürk, Selma Tekir. arXiv:2608.22332 (Aug 2026).
- **Results [R]:** Distributed head sets maintain the trajectory and anchor answers. A method for multi-token CoT effects; no numbers in the abstract.

### 5.3 No Sign of Backtracking in Latent Reasoning (LessWrong post)
- **Source:** star2vec, 12 Sep 2026. https://www.lesswrong.com/posts/QxvwPhnvJ5evGT8Hw/
- **Results [R]:**
  - Top-answer flips in Huginn and Coconut-style models do not exceed noise controls.
  - In R1 transcripts only 198/193,767 (0.1%) show real final-answer changes; most "wait" moments fix intermediate steps.
- **Status:** Informal; small compute.

---

## 6. The core contradiction: "causally inert" vs "interventions work"

### 6.1 Side-by-side comparison

| Paper | Model type | What direction/object | Operation | Where / when | Outcome measured | Result |
|---|---|---|---|---|---|---|
| Yuan 2026 | Instruct (Qwen2.5 3B/7B); R1-distill probe only | Outcome-trained correctness probe (last token of full trace) | Projection removal; blend patching; probe-selection; prompt | Layer/position unreported; during generation | Final accuracy on own natural errors, MATH-500 | +0–4 pts steering (no CI); patching destroys; BoN ≈ random |
| Varma & Singh 2026 | R1-Distill-Llama-8B | Verbal correction event: SAE features, text, DiM direction | Knockout / excision / ablation; text insertion; clamp (failed check) | At correction markers mid-chain | Final answer, answer distribution | Null (equivalence); DiM ablation *helps* |
| Jia & Mu 2026 | Gemma-9B, Llama-8B, R1-Qwen-7B | Error-propagation probe direction (C vs non-C) | Additive ±α, single or k-direction | Layer 21, throughout continuation from perturbed prefix | Behaviour type of the continuation | 0/11,556 flips single-direction; ≤ 24.6% with k = 8 |
| Nwadike 2026 | 3M from scratch | Probe, mean-diff and optimised correctness directions | Steering | — | Reasoning success | No consistent improvement |
| Ikramullah 2026 | 1.5–1.7B instruct | Block-0 error probe | Clean vs mismatched patch | Block 0 | Probe score shift | Non-specific |
| **Phan 2026** | R1 distills + Qwen3-4B | **Behaviour contrast:** recovered-despite-error vs clean, at answer tokens | **Additive**, unconditional, every token | One layer (13–44) | ProcessBench/BBM judge accuracy; recovery from *injected* errors; standard benchmarks | +1.75–2.53 PB; up to +7.3 BBM; 77→~90% on GSM8K-Error with Wait; standard benchmarks ≈ flat |
| **Yang & Jia** | Instruct 7–8B | **Belief** direction from external truthfulness data | Additive, at last answer token only | Early-to-middle layers | Retraction rate; small GSM8K pilot | Recall 0.1–0.26 → 0.70–0.93 |
| **LPSR** | Llama-3-8B-Instruct | **Gold-minus-wrong content deltas** | Additive + KV rollback, **conditional** on detected shift | L16, at the detected step | MATH-500 accuracy | 28.8 → 44.0%; static version 29.0% |
| **CRV** | Llama-3.1-8B | **Specific computation feature** (transcoder) | Clamp to 0 | At the erroneous step | Single example | Fixed (n = 1–2) |
| **Venhoff** | R1 distills | Behaviour DiM (backtracking etc.) | Additive | L12–29 | Behaviour frequency | Changes frequency; accuracy not measured |
| **ESR** | Llama/Gemma | Off-track detection SAE latents | Zero-ablation | Mid layers | Recovery-from-steering rate | −25% |
| **Zhu** | Qwen2.5 etc. | Self-reflection vector | Additive | — | Accuracy | Up to +12% |

### 6.2 Dimensions that explain the divergence

Each item is [I] unless tagged, with confidence noted.

1. **What is intervened on (most important; high confidence).**
   - Inert results target *correctness readouts* trained on outcome labels, or the *verbal marker* of backtracking.
   - Positive results target one of:
     - *policy/behaviour* directions: critique, belief, reflection, backtracking;
     - *content* directions: gold deltas;
     - the *faulty computation component*: the CRV feature.

   A readout that tracks "this trace is going wrong" can be decodable yet sit off the causal path. Removing it should not fix anything, and adding it need not supply the missing correct computation.

   Even Nwadike's directly optimised directions failed. So "the model has no lever that error-awareness can pull" is not ruled out, at least in that tiny model. The behaviour-contrast directions work by engaging a *verification/retraction policy* (Yang & Jia show the attention-value pathway).
2. **Operation (high).**
   - Projection removal or blending (Yuan) is a different hypothesis test from additive amplification (Phan, Yang & Jia, Zhu).
   - Jia & Mu tested additive steering along an outcome-type probe direction and still found nulls. So additivity alone is not sufficient; the direction's origin matters.
3. **Conditionality and timing (medium-high).**
   - LPSR's static steering does nothing (29.0 vs 28.8), while gated, rollback-timed steering helps.
   - VerifySteer: selective beats uniform.
   - Venhoff 2510.07364: "when" heuristics explain most of RL's gain.
   - Yang & Jia steer at the error token.
   - Yuan's steering is untimed (position unreported). Its probe is read at the trace's last token, i.e. after the error has propagated.
   - Prediction [H]: correctness readouts at the error site, used to *trigger* (not to *be*) an intervention, will outperform direct steering on the readout.
4. **Outcome definition (high).**
   - Positive results mostly measure behaviour (backtrack frequency, retraction, restarts), verifier/judge accuracy on *others'* traces (ProcessBench), or recovery from *injected* errors.
   - Inert results measure accuracy on the model's *own natural* errors.
   - Phan's natural-recovery baseline is 0–1.9%, and its standard-benchmark effects are about ±0–3 pts. That is *quantitatively compatible* with Yuan's +0–4 pts. The two papers barely disagree on the shared outcome.
5. **Error origin (high).**
   - Injected, off-policy, salient, single arithmetic errors leave strong in-context evidence for the right value. Yee et al. show recovery scales with that evidence (copying ≫ calculation ≫ propagated).
   - Natural errors are internally consistent and frequently knowledge or plan errors. Phan: the vector does not transfer to AIME; LPSR: no AIME gain.
   - Macar et al.: off-policy edits behave differently from resampling.
6. **Models (medium).**
   - Reasoning distills recover more and propagate less (Jia & Mu; Phan; Sinha thinking models; Zhang: probes stronger in reasoning models).
   - But Varma & Singh's inert result is *in* R1-Distill-Llama-8B, which is the same model as Phan's R1-8B (+2.5 PB) and Venhoff/Ward/Troitskii/Zhang. This makes R1-Distill-Llama-8B the natural reconciliation testbed.
7. **Measurement and statistics (medium).**
   - Several "positive" claims are small and lack CIs (Phan's AIME n = 30; its text-vs-table discrepancy).
   - Several "inert" claims are equivalence-style but small-n (Yuan mixed subsets n = 13–24).
   - CRV's causal claim is n = 1–2.
   - LPSR is a single model with a weak baseline.
8. **Possible absorption mechanism [H; low-medium].** Ferreira da Silva & Heimersheim's feature-specific error correction and McKenzie's ESR suggest models actively resist off-manifold perturbations. This could explain why weak single-direction steering is null while k = 8 or larger interventions move behaviour.

**Bottom line [I, medium confidence].** The literature supports a three-part decomposition, offered as a hypothesis and not established:
- (a) **Detection signals** exist and are decodable, but are largely readouts.
- (b) **Policy directions** (verify / retract / backtrack) are causally upstream of *verbal* correction behaviour.
- (c) **Recomputation competence** determines whether triggered correction changes the answer.

The "inert" papers mostly test (a) or the verbal output of (b). The "causal" papers test (b) on outcomes other than natural accuracy, or (c) via gold/feature-level content.

No paper tests all three in one model with natural errors and a pre-registered accuracy outcome.

---

## 7. Status classification of central questions

| Question | Status | Evidence | Confidence |
|---|---|---|---|
| Are correctness/error signals linearly decodable from hidden states during reasoning? | **Well established** | Yuan; Zhang; Sun; Orgad; Phan; Jia & Mu; CRV | High |
| Is the signal present early (before the error is verbalised or the answer formed)? | **Partially understood** | Zhang (before answer); Yuan first-step 0.787. No step-level onset studies on natural errors | Medium |
| Does the signal generalize across tasks/domains? | **Contested, leaning negative** | Orgad; Yuan ARC; Ikramullah; CRV transfer; Zhang moderate within math | Medium |
| Do probes localize the failing step? | **Poorly understood, leaning negative** | Subhnil (no better than length); Tyen (models can't localize); Ikramullah | Medium |
| Is the outcome-trained error readout causally used by the model to correct itself? | **Contested, leaning "no" for direct steering** | Yuan; Jia & Mu; Nwadike vs indirect positives | Medium |
| Do behaviour-policy directions (critique/belief/reflection/backtrack) causally control correction behaviour? | **Well supported** | Venhoff; Yang & Jia; Phan; Zhu; Lee (3 heads) | Medium-high |
| Does verbal backtracking causally change final answers? | **Contested** | Varma & Singh, NoWait vs s1, Tsui "Wait", Thought Anchors | Medium |
| Can mechanistic interventions raise accuracy on natural errors? | **Actively investigated, weak evidence** | LPSR +15 pts (single model, weak baseline); Zhu up to +12%; Phan/Yuan ≈ +0–4 | Low-medium |
| How are errors propagated mechanistically (carried and re-used downstream)? | **Not adequately addressed** | Behavioural only: snowballing, self-conditioning, Jia & Mu | High (that it's a gap) |
| Why do models recover from injected but not natural errors? | **Poorly understood** | Phan Table 1; Yee evidence effect; Macar off-policy | Medium |
| Does self-attribution gate correction? | **Partially understood** | Tsui role direction; UPTURN; Huang | Medium |
| When does recovery emerge in training? | **Partially understood** | Essential AI (pretraining); Ward/Venhoff (RL repurposes); Zhu; Park heads | Medium |
| Does RL reduce error propagation/self-conditioning? | **Partially understood** | Jia & Mu; Sinha thinking; Amjith (clean RL hurts flawed-prefix robustness) | Medium |
| Are self-correction gains real content changes? | **Contested** | Chen et al. format masquerade; Kamoi | Medium |

---

## 8. Open problems

### P1. Is the error signal used for detection only, or read by a downstream controller?
- **Why it matters:** This is the crux of RQ3 vs RQ4. If the error signal is a pure readout, reliability gains must come from external triggering.
- **Evidence needed, all in one model:**
  - a step-level natural-error dataset;
  - a probe trained at the error site, not the trace end;
  - path patching from the probe-direction subspace to verification/backtrack heads (cf. Lee's previous-token heads; Yang & Jia's attention-value pathway);
  - necessity and sufficiency tests on *both* behaviour and accuracy.
- **Meaningful contribution:** A clean dissociation or link between detector features and policy features.
- **Alternatives to rule out:**
  - difficulty confounds (Yuan's within-problem d is small for 14B);
  - surprisal confounds (Ikramullah);
  - probe regularisation artefacts (Emneby).
- **Gap status:** Genuine gap. Pieces exist in different models.

### P2. Natural vs injected error recovery asymmetry
- **Why it matters:** Most of the error-injection literature may not transfer to the model's own errors.
- **Evidence needed:**
  - Compare (i) off-policy injected errors, (ii) on-policy errors found by resampling (Thought-Anchors style), and (iii) natural errors in the same problems.
  - Control the in-context evidence for the correct value (Yee's copying / calculation / propagated taxonomy).
- **Gap status:** Genuine gap (Phan reports the asymmetry, but does not analyse it).

### P3. Mechanism of error propagation and self-conditioning
- **Why it matters:** RQ3 "persistence". No circuit account exists.
- **Evidence needed:**
  - Sinha's running-sum task (controllable error history) on open models.
  - Track the representation of the wrong value vs the correct value across steps (Sun et al. show both are decodable).
  - Test whether attention to the model's own prior outputs (role-tagged) carries the error (Tsui role direction).
- **Gap status:** Genuine gap. Only behavioural papers so far.

### P4. Timing and conditionality of intervention
- **Why it matters:** This may fully reconcile the inert and active camps.
- **Evidence needed:** A factorial over {readout-direction, behaviour-direction, content-direction} × {static, gated} × {trace-end, error-site} × {remove, add}, with pre-registered natural-error accuracy as the outcome.
- **Gap status:** Genuine gap. LPSR and VerifySteer are suggestive single points.

### P5. Detection–localization–recomputation decomposition
- **Why it matters:** Tyen shows localization is the bottleneck; CRV shows feature-level recomputation fixes are possible; Subhnil shows probes do not localize.
- **Evidence needed:** Per-stage success rates and interventions that supply each stage via an oracle.
- **Gap status:** Partially addressed behaviourally; not mechanistically.

### P6. Are "wait"/backtracking tokens computational or decorative, as a function of difficulty?
- **Why it matters:** Jia & Mu show the CoT becomes load-bearing with difficulty. Varma & Singh tested only MATH-500 on one distill.
- **Evidence needed:** Necessity and sufficiency of corrections stratified by per-model difficulty, plus on-policy resampling.
- **Gap status:** Few publications.

### P7. Probe validity standards for error signals
- **Why it matters:** High AUROC can come from surprisal, length or difficulty.
- **Evidence needed:**
  - Ikramullah's three criteria: cross-domain generality, beating simpler predictors, intervention specificity.
  - Within-problem controls (Yuan Table 3).
  - Regularisation sweeps (Emneby).
- **Gap status:** An emerging methodology; not yet standard.

### P8. Training origin of recovery
- **Evidence needed:** Checkpoint sweeps (OLMo-2 checkpoints are open) for the emergence of (a) decodability, (b) policy directions, (c) causal coupling.
- **Gap status:** Essential AI covers behaviour only. A mechanistic version is a gap.

---

## 9. Benchmarks, open models and tools in use

**Benchmarks**
- MATH-500
- GSM8K and its error variants: GSM8K-Error, MATH500-Error (Phan)
- ProcessBench, BIG-Bench Mistake, Hard2Verify
- AIME24/25
- ARC-Challenge, BBH, MMLU
- ProofWriter, KnowLogic
- Self-Correction Bench
- Sinha's retrieve-then-compose task
- CountDown / ChainSearch
- CRV synthetic Boolean/Arithmetic
- WIKIDATA/CELEBRITY retraction sets

**Open models with internals access** (most reused first)
- **R1-Distill-Llama-8B**: Phan, Varma & Singh, Venhoff, Ward, Troitskii, Zhang
- R1-Distill-Qwen-1.5B/7B/14B/32B
- Qwen3-4B/8B
- Qwen2.5 1.5–72B
- Llama-3.1-8B-Instruct: CRV, Yang & Jia, Jia & Mu
- Llama-3.3-70B: ESR
- Gemma-2 2B/9B/27B
- OLMo2-7B (open checkpoints)
- QwQ-32B

**Tools**
- Llama-3.1-8B transcoders and circuit-tracer (CRV)
- Goodfire SAEs for Llama-3.1-8B and Llama-3.3-70B
- GemmaScope
- thought-anchors.com
- Code repositories:
  - Phan: https://github.com/mail-research/lrm-critique-vectors
  - VerifySteer: https://github.com/YefanZhou/VerifySteer
  - Nwadike: code released (link not captured)

**Not verified in this pass (search budget exhausted).** These are leads only, to check next:
- "First Try Matters" (reflection in reasoning models mostly confirmatory) [title from memory; unverified]
- Chen et al. 2025 "Reasoning Models Don't Always Say What They Think" (arXiv:2505.05410) [prior knowledge]
- SCoRe (Kumar et al., arXiv:2409.12917; seen in search results only)
- ProcessBench paper (arXiv:2412.06559) [prior knowledge]
- Chain-of-Embedding (CoE) baseline
- "Intrinsic self-correction as latent concept activation" (Liu et al. 2024) [prior knowledge]
- SEAL steerable reasoning calibration [prior knowledge]
- The search for a paper literally titled "Can LLMs correct themselves when given a wrong step" returned no exact match. The closest are Jia & Mu, Phan, Amjith et al., and Yee et al.
- Survey "A Survey on the Mechanisms of Multi-Step Reasoning" (arXiv:2601.14270; seen, not read)

---

## 10. Candidate experiment designs (ideas only; none approved, none run)

**E1. Reconciliation factorial in R1-Distill-Llama-8B.**
- Collect step-level natural errors on MATH-500 / GSM8K by resampling, as in Thought Anchors.
- Derive four directions:
  1. Yuan-style outcome readout (trace-end);
  2. step-site readout;
  3. Phan-style behaviour contrast;
  4. Yang & Jia-style belief direction from external data.
- Cross each with {remove, add} × {static, gated at detected step} × {layer sweep}.
- Pre-registered outcomes: natural-error accuracy (primary); behaviour frequency, ProcessBench, injected-error recovery (secondary).
- Include random-direction and off-manifold-norm-matched controls.
- Tests dimensions 1–4 in §6.2 directly.

**E2. Injected vs on-policy vs natural errors.**
- Same problems, three error origins, with Yee's evidence manipulation (copying / calculation / propagated).
- Measure recovery and probe signal at the error site and downstream.

**E3. Self-conditioning mechanism.**
- Use Sinha's running-sum task with controlled error-rate histories.
- Decode correct vs carried-wrong values per turn (Sun et al.-style probes).
- Patch role-tag/attention-to-own-history components (Tsui's role direction).
- Compare instruct vs thinking variants of Qwen3.

**E4. Detector → controller path patching.**
- Find verification heads (Lee et al. style) in a general reasoning model.
- Test whether the error-readout subspace at step t mediates head activation at t+k.

**E5. Difficulty-stratified decorative-backtracking replication.**
- Replicate Varma & Singh's necessity/sufficiency tests with per-model difficulty bins (Jia & Mu).
- Use on-policy resampled corrections instead of templated text.

**E6. Probe validity battery.**
- Apply Ikramullah's three criteria plus within-problem difficulty control, surprisal/length baselines and a regularisation sweep to every RC error probe before any causal claim.

**E7. Checkpoint emergence (OLMo-2).**
- At which point do decodability, the policy direction and causal coupling each appear?

---

## 11. Notes for the PI

- **Model choice:** R1-Distill-Llama-8B is the de facto shared testbed, appearing in 6+ papers including both sides of the contradiction. Using it would maximise comparability.
- **Overlap to check:** LPSR (Gupta & Kumar 2026) overlaps directly with RQ3/RQ4 (detect, then roll back and steer). Any RC proposal in this area should treat it as close prior work and check its full ablations (Appendix H; not read).
- **Possible novelty threats for an RQ3 "error signal is a readout" claim:** Yuan, Jia & Mu, Nwadike and Varma & Singh, all from 2026. The remaining open space is mechanism (P1, P3) and the conditional-timing reconciliation (P4), not "decodable-but-inert" alone.
