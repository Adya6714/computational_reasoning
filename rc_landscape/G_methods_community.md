# G. Methods Landscape and Community Sweep for RC (Reasoning Computation)

Prepared 2026-11-19 for the RC PI. Research only: no experiments run, no compute used, no repositories touched.

## 0. Provenance and verification legend

- **V-fetched**: the primary page (arXiv abstract page, transformer-circuits.pub, LessWrong, official blog) was fetched this session and the claims below come from it. Most fetches gave the abstract or page summary only, not the full PDF. Where a number is given, it comes from the fetched page.
- **V-search**: the existence, title and venue were confirmed through search results this session, but the page was not fetched. Content comes from my prior knowledge of the paper.
- **PK (prior knowledge)**: a well-known reference I did not re-check this session because the search budget ran out. The arXiv IDs are given from memory and should be spot-checked before citing.
- Searches were capped partway through (the session-wide web search budget ran out). Items I had planned but could not check are listed in Section 9.
- The Project's authoritative document (`RC_Research_Programme_Handoff_for_Claude.md`) was not reachable from this session. RQ1-RQ4 framing comes from the task brief.
- Skills used: literature-scout (invoked). paper-investigator was not invoked separately; papers were read at abstract level only.

**Evidence ladder used throughout:** decodability -> localization -> causal involvement -> computational role -> generalization.

---

## PART 1. METHODS LANDSCAPE

### 1.1 Linear probing (incl. control tasks, amnesic probing)

- **Can establish:** decodability. Sometimes coarse localization (the layer or position where decodability peaks). On its own it never establishes causal involvement.
- **Assumptions:** the information is linearly accessible. Probe capacity is low enough that the probe is not learning the task itself. Labels are not confounded with surface features (token identity, position, length).
- **Limitations/confounds:**
  - Expressive probes can "learn the task". Hewitt & Liang control tasks and selectivity are the canonical fix (PK: Hewitt & Liang 2019, "Designing and Interpreting Probes with Control Tasks", EMNLP, arXiv 1909.03368).
  - Decodable does not mean used (PK: Belinkov 2022, "Probing Classifiers: Promises, Shortcomings, and Advances", Computational Linguistics, arXiv 2102.12452).
  - Amnesic probing removes the probed information (INLP) and measures the behavioural change. It moves probing toward causal involvement, but removal can be incomplete or have side effects (PK: Elazar et al. 2021, TACL, arXiv 2006.00995).
- **Key 2026 negative result: "Represented Is Not Computed"** (Darade & Thorat, arXiv 2605.22488, 2026-05-21). **V-fetched.**
  - Setup: a transformer trained on base-digit extraction, 99.83% exact-answer accuracy on held-out number-base combinations, 3 seeds.
  - Linear probes decode the closed-form intermediates (floor(N/B^D), then mod B).
  - Causal interventions plus sparse circuit search show mostly separate N, B and D routes that combine late. The staged route the probes implied is not used.
  - Authors' conclusion: probe-based conclusions can diverge sharply from causal evidence even when an explicit algorithmic hypothesis is available.
  - *RC implication (my interpretation):* any RQ1 claim that "the model tracks intermediate state X" must be paired with causal tests. A probe showing X is decodable is the floor, not the claim.
- **Reasoning-domain probing examples:**
  - *Reasoning Models Know When They're Right* (Zhang et al., arXiv 2504.05419, 2025). **V-fetched.** Probes on hidden states verify intermediate-answer correctness with "highly calibrated" scores and predict future-answer correctness. Used as an early-exit verifier, the probe cuts inference tokens by 24% without hurting performance. The abstract gives no AUROC.
  - *Hidden Error Awareness in CoT: The Signal Is Diagnostic, Not Causal* (Yuan et al., arXiv 2605.09502, 2026-05-10). **V-fetched.** Details in Part 2.
- **Best-practice controls:**
  - Control tasks or selectivity; random-label and random-init-model baselines.
  - Lexical and positional confound checks; held-out templates and problems.
  - Report the probe-accuracy curve across all layers, with a multiple-comparison correction.
  - Compare against a text-surface classifier. Yuan et al. 2026 did this: text classifier 0.59 AUROC vs hidden-state probe 0.95.
  - Follow with an amnesic or causal intervention.
- **GDM negative result relevant here:** dense linear probes beat SAE-based probes out of distribution. Details in 1.5.

### 1.2 Logit lens / tuned lens / patchscopes / future lens / Jacobian lens

- **Can establish:** decodability of output-space or vocabulary-space content at intermediate layers. Patchscopes and other activation-to-language methods give a more flexible readout.
- **References:**
  - Logit lens (nostalgebraist 2020, LessWrong post; PK).
  - Tuned lens (PK: Belrose et al. 2023, arXiv 2303.08112). Learns a per-layer affine translator to the final layer.
  - Patchscopes (PK: Ghandeharioun et al., ICML 2024, arXiv 2401.06102).
  - Future lens (PK: Pal et al., CoNLL 2023, arXiv 2311.04897). Decodes tokens several steps ahead.
- **Jacobian lens (J-lens), new in 2026.** *Verbalizable Representations Form a Global Workspace in Language Models* (Gurnee, Sofroniew, ..., Lindsey; Anthropic; transformer-circuits.pub/2026/workspace, also arXiv 2607.15495; 2026-07-06). **V-fetched.**
  - Method: J_ℓ is the expected Jacobian of the final-layer residual with respect to the layer-ℓ residual, averaged over about 1,000 prompts and over positions. The readout is softmax(W_U·norm(J_ℓ h_ℓ)). The logit lens is the special case J = I. The authors argue the tuned lens "skips ahead" to the output instead of surfacing intermediate computation.
  - "J-space": sparse nonnegative combinations of J-lens vectors (k ≤ 25). It is workspace-like only in a middle band of layers (about 38-92% of depth).
  - Causal evidence (reported):
    - Pure J-lens vector swaps change verbal report about 88% of the time.
    - Two-hop intermediate swaps (e.g. spider→ant in a question about legs) redirect answers 54% (Haiku 4.5), 70% (Sonnet 4.5) and 70% (Opus 4.5) of the time.
    - Intermediate swaps act about 17% earlier in depth than answer swaps.
    - The France→China swap succeeds in 76 of 192 trials at standard strength.
    - Ablating the top-10 J-lens directions spares MMLU, SQuAD and sentiment but harms multi-hop reasoning and translation.
  - Stated limitations: single-token concepts only; layerwise signatures may partly be method artifacts; early layers are noisy; number words swap poorly.
  - Models: Claude models, with J-lens readouts for open models said to be on Neuronpedia. The page does not clearly state that the code is open-sourced.
- **J++ lens** (Ayonrinde & Lindsey, Anthropic Fellows, Circuits Updates October 2026, transformer-circuits.pub/2026/october-update). **V-fetched.**
  - Fits a separate Jacobian per activation cluster, adds "R-lens" backward-pass improvements, and filters spurious tokens.
  - Claimed to "more reliably surface intermediate latent variables used for the model's reasoning".
  - Released with code, lenses and a demo.
  - The "R-lens" itself was not traced to a primary source (unverified).
- **Assumptions/limitations:**
  - Assumes vocabulary space is the right basis. Intermediate quantities that are not tokens (carry bits, partial sums held in a non-token format, abstract state) may not be readable.
  - The lens is itself fitted or averaged, so it can import structure.
  - Readouts are correlational unless paired with swaps or patches. The J-lens paper did pair them; most lens papers do not.
- **Controls:**
  - Random-direction swaps and swaps between matched token pairs.
  - Compare the logit, tuned and J-lens on the same items.
  - Report readouts on incorrect trials too. In the GDM CODI study, the logit lens showed intermediate values even on wrongly answered prompts. Readout is not use.

### 1.3 Activation patching, path patching, attribution patching

- **Can establish:** causal involvement (necessity under noising, sufficiency under denoising) and localization. With path patching, also which routes carry the effect.
- **Core guidance:**
  - *How to use and interpret activation patching* (Heimersheim & Nanda, arXiv 2404.15255, 2024-04). **V-fetched.** The abstract confirms coverage of patching variants, interpretation, circuits and metric pitfalls. Specific recommendations below are PK:
    - Denoising tests sufficiency and noising tests necessity; they answer different questions.
    - Prefer logit difference to probability, because probability saturates.
    - Choose corrupted prompts as minimal pairs.
    - Be wary of backup or self-repair behaviour.
  - *Towards Best Practices of Activation Patching* (Zhang & Nanda, ICLR 2024, arXiv 2309.16042). **V-fetched.** "Varying these hyperparameters could lead to disparate interpretability results". The specific hyperparameters are corruption method (Gaussian noise vs symmetric token replacement; STR preferred) and metric (PK for the details).
  - *AtP\** (Kramár, Lieberum, Shah, Nanda, arXiv 2403.00745, 2024-03). **V-fetched.** Attribution patching has two classes of failure modes causing significant false negatives. AtP\* fixes them and provides a bound on the probability of remaining false negatives.
- **Critiques / robustness:**
  - *Transformer Circuit Faithfulness Metrics are not Robust* (Miller, Chughtai, Saunders, arXiv 2407.08734). **V-fetched.** Faithfulness scores are highly sensitive to ablation methodology. "The task a circuit appears to perform depends on the ablation used." Released the auto-circuit library.
  - *Mechanistic Interpretability as Statistical Estimation: A Variance Analysis* (Méloux, Portet, Peyrard, arXiv 2510.00845, v4 2026-05). **V-fetched.**
    - Single-input causal mediation scores have high intrinsic variance.
    - EAP-style approximations add noise, and circuit discovery amplifies it.
    - Small data or hyperparameter changes yield very different circuits.
    - Recommendation: report stability metrics routinely.
  - Hanna et al. 2024, "Have Faith in Faithfulness" (PK, arXiv 2403.17806). Circuit overlap is a poor proxy for faithfulness.
  - Optimal ablation (PK: Li & Janson 2024).
- **Patching in long CoT:**
  - *Sequential Activation Patching for CoT* (Dura, Öztürk, Tekir, arXiv 2608.22332, 2026-08). **V-fetched.** Argues that single-position patching misses effects spread across generated tokens. Uses cross-question and random-activation controls and zero-ablation, and finds "distributed reasoning-support sub-circuits". Models were not named on the abstract page. Evidence quality looks moderate (zero-ablation is a weak intervention by the Miller et al. standard).
  - GDM's agenda post names the core obstacle (see Part 2). Holding later CoT fixed takes the model off-policy, and resampled trajectories are hard to compare.
- **Controls:**
  - Minimal-pair corruptions; logit-difference metrics; both noising and denoising.
  - Mean and resample ablation instead of zero-ablation.
  - Report variance across prompt sets and seeds.
  - Check for backup heads.
  - Validate any attribution-patching screen with real patching on the top-k components.

### 1.4 Causal abstraction / interchange interventions / DAS

- **Can establish:** a computational role. The claim is that a high-level causal variable is realised in a subspace and that interventions on it behave as the algorithm predicts. This is the highest rung short of generalization, but only if the alignment map is constrained.
- **References:**
  - Geiger et al., causal abstraction theory (arXiv 2301.04709; surfaced in search, V-search).
  - DAS (PK: Geiger, Wu et al. 2023, arXiv 2303.02536).
  - Boundless DAS (PK: Wu et al. 2023, arXiv 2305.08809).
- **MIB benchmark** (Mueller, Geiger, Wiegreffe, ... Belinkov; arXiv 2504.13151; ICML 2025 per PMLR v267). **V-fetched.**
  - Two tracks: circuit localization and causal-variable localization.
  - Attribution and mask-optimization methods win circuit localization.
  - Supervised DAS wins causal-variable localization.
  - **SAE features are no better than raw neurons.**
- **Critiques:**
  - *Interpretability illusion for subspace patching* (Makelov, Lange, Nanda, arXiv 2311.17030; ICLR 2024). **V-fetched.** A patched subspace can change outputs by activating a dormant parallel pathway that has no causal role in normal operation. Shown in a toy example, in IOI, and in factual recall, where it is linked to rank-1 fact editing. The authors do not call subspace patching unfit, but say more evidence is needed before calling a subspace faithful.
  - *The Non-Linear Representation Dilemma* (Sutter, Minder, Hofmann, Pimentel, arXiv 2507.08802; NeurIPS 2025 poster per search). **V-fetched.**
    - With unrestricted nonlinear alignment maps, any network can be mapped to any algorithm.
    - **Randomly initialised LMs reached 100% interchange-intervention accuracy on IOI.**
    - Causal abstraction needs explicit representational assumptions (e.g. linearity) to be informative.
- **Controls:**
  - Constrain map complexity: linear, low-rank.
  - Run DAS on a random-init model and on a held-out variable.
  - Test generalization of the learned subspace to new inputs and templates.
  - Check against the dormant-pathway illusion: does the subspace carry the variable on clean runs, not only when patched?
  - Compare against neuron and PCA baselines (per MIB).

### 1.5 SAEs, transcoders, crosscoders, attribution graphs

- **Can establish:** unsupervised discovery of candidate features (decodability plus hypotheses). With attribution graphs on a replacement model, candidate circuits. Feature interventions give causal involvement within the replacement model; transfer to the real model must be checked.
- **Infrastructure:**
  - *Gemma Scope 2* (GDM, announced Dec 2025; LessWrong "Announcing Gemma Scope 2" and DeepMind blog dated 2025-12-19). **V-fetched.**
    - Covers all 10 Gemma 3 models (270M-27B, pretrained and instruction-tuned).
    - SAEs on residual, MLP and attention output at every layer.
    - Transcoders at every layer, with and without skip connections; the skip versions are recommended.
    - Cross-layer transcoders (CLTs) for 270M and 1B only.
    - Weakly causal crosscoders across 4 layers.
    - All JumpReLU with a Matryoshka loss.
    - Every pretrained-model SAE has a chat-tuned counterpart. Nothing specific for reasoning models.
  - *Open-source circuit tracing* (Anthropic and Decode Research, 2025-05-29). **V-fetched.** The library generates attribution graphs for open models (Gemma-2-2B, Llama-3.2-1B), with a Neuronpedia frontend. Graphs "(partially) reveal" internal steps.
  - Circuit tracing methods paper and *Biology of an LLM* (Ameisen et al.; Lindsey et al. 2025, transformer-circuits.pub). PK, not re-fetched. These include multi-hop, planning and arithmetic case studies.
  - *Transcoder Adapters for Reasoning-Model Diffing* (Hu, Ward, Icard, Potts, arXiv 2602.20904, 2026-02). **V-fetched.**
    - Qwen2.5-Math-7B vs DeepSeek-R1-Distill-Qwen-7B.
    - The adapters recover about 50-90% of the accuracy gains.
    - Only about 8% of adapter features are directly reasoning-related.
    - About 2.4% of the 5,600 features are necessary and sufficient for "wait" hesitation tokens. Removing them shortens responses, often with no accuracy loss.
  - *Verifying CoT via its computational graph (CRV)* (Zhao et al., Meta FAIR, arXiv 2510.09312). **V-fetched.**
    - A classifier on attribution-graph structural features detects reasoning-step errors.
    - The signatures are domain-specific.
    - Interventions on transcoder features correct some faulty reasoning.
  - Goodfire R1 SAEs (*Under the Hood of a Reasoning Model*, 2025-04-15). **V-fetched.**
    - Open SAEs on DeepSeek-R1 (671B) at layer 37 (per the HF repo name), with backtracking features.
    - Steering fails at the very start of the CoT and works only after the stock "Okay, so the user..." opening.
    - Oversteered models revert to their original behaviour; the authors' explanation is a hypothesis.
- **Negative results (central):**
  - *GDM: Negative Results for SAEs on Downstream Tasks* (Smith, Rajamanoharan, Conmy, McDougall, Kramár, Lieberum, Shah, Nanda; AF/LW, Progress Update #2, March 2025). **V-fetched.**
    - Task: harmful-intent detection on Gemma-2-9B-IT at layer 20.
    - Dense linear probes reach about 0.999 OOD AUROC. k-sparse SAE probes transfer worse OOD.
    - Probes on SAE reconstructions do worse than probes on the raw residual, so SAEs drop task-relevant information.
    - SAE fine-tuning on chat data closes only about half the gap.
    - The team **deprioritised fundamental SAE research**, while keeping SAEs as an exploratory debugging tool (they found a spurious question-mark feature).
  - *AxBench* (Wu, Arora, Geiger, ... Potts; ICML 2025, PMLR v267). **V-fetched.** Prompting beats all methods at steering, with finetuning second. Difference-in-means wins concept detection. SAEs are not competitive on either task.
  - *Automated Interpretability Metrics Do Not Distinguish Trained and Random Transformers* (Heap, Lawson, Farnik, Aitchison; arXiv 2501.17727, v2 retitled, 2026-01). **V-fetched.** SAEs on randomly initialised Pythia models often match trained-model SAEs on auto-interp and reconstruction. The authors recommend routine randomized baselines.
  - *Are SAE Benchmarks Reliable?* (Chanin, arXiv 2605.18229, 2026-05). **V-fetched.**
    - SAEBench's TPP and SCR metrics fail multiple reliability tests and "should not be used to evaluate SAEs".
    - The other metrics are noisier across seeds than assumed.
    - The sae-probes k-sparse probing variant is the most reliable.
  - Feature absorption (PK: Chanin et al. 2024, "A is for Absorption", arXiv 2409.14507).
  - Anthropic Circuits Update May 2026 (**V-fetched**): standard feature descriptors (top examples plus unembeds) fail to predict which feature actually steers. Adding downstream-connection info helps, but "the problem is far from solved". Normalized rank of the correct feature was 0.355 with all info, where 0 is ideal.
  - Anthropic Circuits Update June 2026 (**V-fetched**): turn-averaged SAEs. A model judge found turn-level features discriminate worse than per-token features (74% vs 95%) but give better coverage.
- **SAEBench** (Karvonen et al., arXiv 2503.09532; V-search). Note the Chanin critique above.
- **ICA Lens** (Liu & Han, arXiv 2606.11722, 2026-06-10). **V-fetched.**
  - GPU FastICA on activations with no dictionary training (GPT-2 Small, Gemma 2 2B, Qwen 3.5 2B Base).
  - Competitive with public SAEs on SAEBench sparse probing; outperforms SAEs on targeted probe perturbation at small-to-medium budgets.
  - **Cross-check (my interpretation):** that TPP advantage rests on a metric Chanin 2026 says is unreliable. Treat ICA's TPP win as unestablished. The sparse-probing parity is the more credible result.
- **Assumptions/limitations:** reconstruction error is non-trivial ("dark matter"); features split or absorb; interpretation leans on auto-interp, which does not separate trained from random models; replacement-model circuits may not match the real model.
- **Controls:**
  - Random-init SAE baseline.
  - Compare against a linear probe or difference-in-means on the same target.
  - Report reconstruction error and how much of the effect it carries (error nodes).
  - Validate interventions in the real model.
  - Do not rely on TPP/SCR.

### 1.6 Steering and ablation

- **Can establish:** causal involvement of a direction in a behaviour. Only with specificity controls can it establish that the direction carries the hypothesised computation and not a generic output bias.
- **References:**
  - CAA (PK: Rimsky/Panickssery et al. 2024, arXiv 2312.06681); RepE (PK: Zou et al. 2023, arXiv 2310.01405).
  - *Analyzing the Generalization and Reliability of Steering Vectors* (Tan, Chanin, Lynch, Kanoulas, Paige, Garriga-Alonso, Kirk; arXiv 2407.12404). **V-fetched.** Steerability varies widely across inputs in distribution, spurious biases drive some of the effect, and OOD generalization is mixed.
  - AxBench (above): prompting beats steering.
- **Specificity critique (key for RQ4):** *Evaluating the Semantic Specificity of Representation Steering* (Yuan & Vlachos, arXiv 2608.29431, 2026-08-29). **V-fetched.**
  - Cross-Rule Transfer (CRT) applies the steering vector to rule families the model already solves.
  - Late-layer steering for "contradiction blindness" mostly injects a global contradiction bias: accuracy on already-correct rules falls from 99.6% to 40.4%.
  - Four controls: logit-bias equivalence, control-vector label flipping, cross-model grafting, early-layer checks.
- **Reasoning-steering results with conflicting signs:**
  - *Decoding the Critique Mechanism in LRMs* (Phan et al., arXiv 2603.16331, v2 2026-05). **V-fetched.** Injected arithmetic errors; a "critique vector"; steering improves error detection and test-time scaling.
  - *Hidden Error Awareness ... Diagnostic, Not Causal* (Yuan et al. 2605.09502). **V-fetched.** Activation steering, probe-guided best-of-N, self-correction and patching all failed to fix errors.
  - *Interpretability without actionability* (Basu et al., arXiv 2603.18353, 2026-03). **V-fetched.**
    - Clinical triage task. The probe reaches 98.2% AUROC, but output sensitivity is only 45.1%.
    - Concept-bottleneck steering corrected 20% of misses but disrupted 53% of correct cases, no different from random perturbation (p=0.84).
    - SAE steering had no effect.
    - TSV steering corrected 24% of misses and disrupted 6% of correct cases.
  - Venhoff et al. 2510.07364 (Part 2): steering vectors for reasoning behaviours, combined with "when" classifiers, recover 76% of the gap for RL-trained models.
- **Controls (minimum):**
  - Random-direction baselines matched in norm.
  - A dose-response curve.
  - A direct logit-bias equivalence (can a plain output bias reproduce the gain?).
  - CRT or off-target tasks the model already solves.
  - Coherence and perplexity monitoring.
  - Mean vs zero ablation; a projection-out (directional ablation) variant.
  - Report both the fix rate and the break rate (the Basu et al. framing).

### 1.7 Controlled synthetic tasks and toy models

- **Can establish:** ground-truth-checked mechanism claims (the full ladder) within the toy setting. Transfer to pretrained LMs is the open question.
- **Examples:**
  - *(How) Do LMs Track State?* (Li, Guo, Andreas; arXiv 2503.02854; ICML 2025 poster per search). **V-fetched.**
    - Permutation composition. Models learn either an associative scan or a parity-pruning plus scan heuristic.
    - Associative-scan models generalize better and converge faster.
    - Intermediate training tasks steer which mechanism is learned.
  - Darade & Thorat (base-digit extraction) above.
  - *Geometry of Self-Verification* (Lee, Sun, Wendler, Viégas, Wattenberg; arXiv 2504.14379). **V-fetched.**
    - CountDown model trained with the R1 recipe.
    - As few as 3 attention heads disable self-verification.
    - Similar components appear in the base model and in general R1.
  - InterpBench (Gupta, Arcuschin, Kwa, Garriga-Alonso; arXiv 2407.14494). **V-fetched.** Semi-synthetic transformers with known circuits via Strict IIT, used to score circuit-discovery methods.
- **Community stance:** GDM's pragmatic-vision post explicitly does **not** count toy models or tiny LMs (e.g. GPT-2 Small) as "robustly useful settings" unless held to a higher bar (a convincing North Star and proxy task). Nanda (80k podcast, Sept 2025, **V-fetched**) said interpreting small algorithmic tasks "isn't super productive anymore". *Implication (mine):* toy models are fine as a ground-truth validation step for a method, but a top-venue paper needs the claim shown in real pretrained or reasoning models.

### 1.8 Intermediate-state tracking, error injection, counterfactual resampling

- **Counterfactual resampling:**
  - *Thought Anchors* (Bogdan, Macar, Nanda, Conmy; arXiv 2506.19143, v4 2025-10). **V-fetched.**
    - Black-box resampling of sentences measures each sentence's counterfactual importance.
    - Planning and uncertainty-management sentences are the "anchors".
    - Receiver attention heads attend to anchors.
    - Released a tool at thought-anchors.com.
  - *Thought Branches* (Macar, Bogdan, Rajamanoharan, Nanda; arXiv 2510.27484, v2 2026-04; ICLR 2026 poster per search). **V-fetched.**
    - Off-policy CoT edits give small, unstable effects; on-policy resampling works better.
    - A "resilience" metric: planning statements resist removal.
    - Unmentioned hints shape the CoT cumulatively.
  - **Method implication:** for long CoT, the community now treats resampling-based, on-policy, distributional causal estimates as the standard and hand-edited CoT as a weak intervention.
- **Error injection:**
  - Phan et al. 2026 (injected arithmetic errors).
  - Kumaran et al. 2026 (*How LLMs Detect and Correct Their Own Errors*, arXiv 2604.22271, GDM-affiliated authors). **V-fetched.**
    - Verify-then-correct paradigm on Gemma 3 27B and Qwen 2.5 7B, TriviaQA and MNLI.
    - Activations at the post-answer-newline (PANL) token predict error detection beyond verbal confidence and predict which errors are correctable.
    - Interventions show PANL rescues detection when answer information is corrupted.
    - Authors' reading: a second-order confidence architecture.
  - Critique of error injection (from Thought Branches and the GDM agenda): an injected error is off-policy text, so the model may detect the "unnatural token" rather than the error itself. *Control (mine):* compare against naturally occurring errors found by resampling, and against matched non-error perturbations.
- **Multi-token attribution in long CoT:** *FlashTrace* (Pan et al., arXiv 2602.01914; ICML 2026 oral per the arXiv page). **V-fetched.**
  - Intermediate reasoning tokens "absorb" attribution.
  - Recursive tracing back to the inputs improves faithfulness, with a 130x speedup.
  - Code: github.com/wbopan/flashtrace.

### 1.9 Behavioural evaluation methodology

- *Defeating Nondeterminism in LLM Inference* (Horace He et al., Thinking Machines, 2025-09-10). **V-fetched.**
  - Cause: lack of batch invariance, not "concurrency + floating point".
  - Qwen3-235B at temperature 0: 80 unique completions out of 1,000. With batch-invariant kernels: all 1,000 identical.
  - Sampler/trainer mismatch makes on-policy RL effectively off-policy.
  - *RC implication:* temperature-0 API runs on closed models (RC's tier 1) are not reproducible run to run. Use repeated samples and report variance. For open models, use batch-invariant or fixed-batch inference when reporting per-item flips.
- *Lessons from the Trenches on Reproducible Evaluation* (Biderman et al., arXiv 2405.14782, v3 2026-05). **V-fetched** (abstract only). Models are sensitive to evaluation setup; comparisons across papers are hard; the paper codifies lm-eval-harness practice. Concrete recommendations (PK): report the exact prompt and template, few-shot setup and normalization; share code and outputs; give bootstrap standard errors.
- **Noise floors (my synthesis):** estimate the item-level flip rate across reruns and seeds before attributing any change to an intervention. Report paired tests (McNemar or paired bootstrap) rather than comparing two accuracies.

### 1.10 Cross-model / cross-task generalization

- **Positive examples:**
  - The J-lens results replicate across Haiku, Sonnet and Opus 4.5.
  - Kumaran et al. replicate across 2 models x 2 tasks.
  - Lee et al. find the verification heads in the base model and in R1.
  - Venhoff et al. use 9 model pairs.
- **Negative/limiting examples:**
  - CRV's error signatures are domain-specific.
  - Steering vectors break under prompt changes (Tan et al.).
  - Mechanisms vary by training seed and curriculum (Li et al. state tracking).
  - Circuits vary with data and hyperparameters (Méloux et al.).
- **Best practice:** at least 2 model families and at least 2 scales; held-out task families; for toy work, multiple seeds; report where the claim fails.

### 1.11 Statistical practice in interpretability

- **Issues:**
  - Layer x head x position sweeps create large multiple-comparison families.
  - Single-seed circuits.
  - Unstable mediation scores (Méloux et al.).
  - Ablation-dependent faithfulness (Miller et al.).
  - Noisy SAE metrics (Chanin).
  - Auto-interp scores that do not separate trained from random models (Heap et al.).
- **Recommended practice (synthesised; the community recommendations are cited above):**
  - Preregister the target layer or component, or correct across the sweep (Holm, or permutation-based max-statistic).
  - Bootstrap over prompts.
  - Report effect sizes with CIs (e.g. fraction of logit difference recovered), not only p-values.
  - Use multiple seeds for trained probes, SAEs and toys.
  - Run random-model and random-direction baselines.
  - Report stability metrics for circuits.

### 1.12 Meta-evaluations, benchmarks and model organisms

- MIB (ICML 2025): circuit and causal-variable localization. DAS is best for variables; SAEs are no better than neurons.
- SAEBench (2503.09532), now with the Chanin 2026 reliability audit.
- InterpBench (2407.14494): ground-truth circuits.
- AxBench (ICML 2025): steering and concept detection.
- Model organisms: GDM's agenda calls for building and open-sourcing them and distilling naturalistic behaviours (eval awareness, emergent misalignment) into clean environments.
- Open Problems in Mechanistic Interpretability (Sharkey et al., arXiv 2501.16496; TMLR 2025 per search; V-search). Content PK: a broad list of methods and foundations gaps (feature validity, circuit faithfulness, scaling, ground truth).

---

## PART 2. COMMUNITY SWEEP (2025-2026)

| # | Item | Author / org | Date | Link | Claim (reported) | Evidence quality (my assessment) | Verification |
|---|---|---|---|---|---|---|---|
| 1 | A Pragmatic Vision for Interpretability | Nanda et al., GDM | 2025-12 (LW; mirror dated 2025-12-03) | lesswrong.com/posts/StENzDcD3kpfGJssR | Pivot from ambitious reverse-engineering to proxy-task-driven work with method minimalism. SAEs deprioritised; reconstruction error is "not a good proxy task". Toy models and tiny LMs are not "robustly useful settings". Reasoning-model computation is a robustly useful setting because "standard techniques often break here". | Strategy/opinion from a leading lab; high influence | V-fetched |
| 2 | How Can Interpretability Researchers Help AGI Go Well? | Nanda, Engels, Rajamanoharan, Conmy, Chughtai, McDougall, Kramár, Smith | 2025-12-01 | lesswrong.com/posts/MnkeepcGirnJn736j | Reasoning-model interpretability is "highly neglected" (open problems listed in Section 5) | Agenda | V-fetched |
| 3 | Negative Results for SAEs on Downstream Tasks (Progress Update #2) | Smith, Rajamanoharan et al., GDM | 2025-03 | greaterwrong.com/posts/4uXCAJNuPKtKBsi28 | Linear probes beat SAE probes OOD; SAEs deprioritised | Single task, careful; explicitly informal | V-fetched |
| 4 | Thought Anchors | Bogdan, Macar, Nanda, Conmy | 2025-06 (v4 Oct 2025) | arXiv 2506.19143 | Sentence-level counterfactual importance; planning sentences anchor the trace | Black-box causal, solid; model details not seen | V-fetched |
| 5 | Thought Branches | Macar, Bogdan, Rajamanoharan, Nanda | 2025-10 (v2 Apr 2026) | arXiv 2510.27484 | Resampling is needed; off-policy edits are unreliable | Case studies; ICLR 2026 poster | V-fetched |
| 6 | Base Models Know How to Reason, Thinking Models Learn When | Venhoff, Arcuschin, Torr, Conmy, Nanda | 2025-10 (v4 Jul 2026) | arXiv 2510.07364 | RL teaches when to use mechanisms that already exist in the base model; hybrids recover 76% of the gap for RL models, 11% for SFT-distilled | 9 model pairs; good | V-fetched |
| 7 | Can we interpret latent reasoning using current MI tools? | Cywiński, Bussmann, Conmy, Engels, Nanda, Rajamanoharan | 2025-12-22 | lesswrong.com/posts/YGAimivLxycZcqRFR | In CODI (Llama-3.2-1B), latent vectors 3 and 5 hold intermediates; patching confirms; effects modest | Time-boxed sprint; preliminary per authors | V-fetched |
| 8 | Are Latent Reasoning Models Easily Interpretable? | Dilgren, Wiegreffe | 2026-04 (v2 Aug 2026) | arXiv 2604.04902 | Latent tokens are often unnecessary; when needed, gold traces are decodable 65-93% of the time; interpretability signals correctness | Two LRMs; good | V-fetched |
| 9 | Dynamics Within Latent CoT | Li et al. | 2026-02 (ICML 2026) | arXiv 2602.08783 | Coconut and CODI steps act as "staged functionality with non-local routing"; gap between early output bias and late commitment | do-interventions; good | V-fetched |
| 10 | Emergent Introspective Awareness in LLMs | Lindsey, Anthropic | arXiv 2026-01-05 (the blog post came earlier) | arXiv 2601.01828 | Concept injection: models sometimes detect and name injected concepts; introspection is "highly unreliable and context-dependent" | Causal design; frontier closed models | V-fetched |
| 11 | Verbalizable Representations Form a Global Workspace (J-lens) | Gurnee, Sofroniew, ..., Lindsey, Anthropic | 2026-07-06 | transformer-circuits.pub/2026/workspace | J-space is a small, reportable, causally used subspace; two-hop swaps succeed 54-70% | Strong causal battery; closed models; method-artifact caveat | V-fetched |
| 12 | J++ Lens (Circuits Update Oct 2026) | Ayonrinde, Lindsey | 2026-10 | transformer-circuits.pub/2026/october-update | Better recovery of latent reasoning variables; code released | Informal update | V-fetched |
| 13 | Turn-averaged SAEs (June 2026); downstream connections predict steering (May 2026) | Anthropic Fellows / team | 2026 | transformer-circuits.pub/2026/june-update, /may-update | See 1.5 | Informal | V-fetched |
| 14 | Open-source circuit tracing | Anthropic + Decode | 2025-05-29 | anthropic.com/research/open-source-circuit-tracing | Attribution graphs for Gemma-2-2B, Llama-3.2-1B | Tooling | V-fetched |
| 15 | Gemma Scope 2 | GDM | 2025-12-19 | DeepMind blog; LW announcement | Full SAE, transcoder and CLT suite for Gemma 3 | Tooling | V-fetched |
| 16 | Under the Hood of a Reasoning Model (R1 SAEs) | Goodfire | 2025-04-15 | goodfire.com/research/under-the-hood-of-a-reasoning-model | R1 SAEs with backtracking features; steering is position-sensitive | Exploratory | V-fetched |
| 17 | Predictive Concept Decoders | Huang, Choi, Johnson, Schwettmann, Steinhardt (Transluce) | 2025-12-17 | arXiv 2512.15712 | End-to-end trained activation-to-language assistants detect jailbreaks, secret hints and implanted concepts | Promising; conference listing ambiguous | V-fetched (venue unverified) |
| 18 | Transcoder Adapters for Reasoning-Model Diffing | Hu, Ward, Icard, Potts | 2026-02 | arXiv 2602.20904 | "Wait" features are necessary and sufficient; removing them shortens CoT without accuracy loss | Good | V-fetched |
| 19 | CRV: Verifying CoT via its Computational Graph | Zhao et al., Meta | 2025-10 (v2 Feb 2026) | arXiv 2510.09312 | Attribution-graph signatures detect step errors; feature interventions fix some | Close RQ3/RQ4 competitor | V-fetched |
| 20 | Decoding the Critique Mechanism in LRMs | Phan et al. | 2026-03 | arXiv 2603.16331 | "Hidden critique": unverbalized recovery from injected errors; critique-vector steering helps | Positive steering; check specificity | V-fetched |
| 21 | Hidden Error Awareness: Diagnostic, Not Causal | Yuan et al. | 2026-05 | arXiv 2605.09502 | Probe AUROC 0.95 (0.79 at step 1); four interventions all fail | Direct negative result for RQ4 | V-fetched |
| 22 | How LLMs Detect and Correct Their Own Errors | Kumaran, Patraucean, Osindero, Veličković, Daw | 2026-04 | arXiv 2604.22271 | Second-order confidence signal at the PANL token predicts correctability; intervention rescue | Close RQ3 competitor; factual QA, not multi-step | V-fetched |
| 23 | Interpretability without actionability | Basu et al. | 2026-03 | arXiv 2603.18353 | Large knowledge-action gap; steering is no better than random | Clinical domain; strong negative | V-fetched |
| 24 | Geometry of Self-Verification | Lee, Sun, Wendler, Viégas, Wattenberg | 2025-04 | arXiv 2504.14379 | 3 heads disable verification in a CountDown model | Narrow model; good | V-fetched |
| 25 | Sequential activation patching for CoT | Dura et al. | 2026-08 | arXiv 2608.22332 | Distributed CoT-support heads | Moderate; zero-ablation | V-fetched |
| 26 | Beneath the Surface of CoTs | Jeong et al. | 2026-09 | arXiv 2609.04753 | Reasoning operations are separable mid-layer, controlling for lexical and positional confounds | Mostly decodability-level | V-fetched |
| 27 | FlashTrace | Pan et al. | 2026-02 (ICML 2026 oral) | arXiv 2602.01914 | Multi-token recursive attribution for long CoT | Methods; good | V-fetched |
| 28 | Survey: Mechanisms of Multi-Step Reasoning | Pan et al. | 2026-01 | arXiv 2601.14270 | Seven RQs, five future directions (not extracted) | Survey | V-fetched (abstract only) |
| 29 | Introspective Interpretability: Definition and Open Problems | Belinda Li | 2026-02-09 | lesswrong.com/posts/HHsWdj2FPWWR7nxEJ | Introspection defined as privileged, causal self-consistency; four open problem areas | Conceptual | V-fetched |
| 30 | CoT Monitorability: A New and Fragile Opportunity | Korbak et al. (41 authors) | 2025-07 (v2 Dec 2025) | arXiv 2507.11473 | CoT monitoring is useful but fragile | Position paper | V-fetched |
| 31 | Non-Linear Representation Dilemma | Sutter et al. | 2025-07 | arXiv 2507.08802 | Random models reach 100% IIA on IOI under nonlinear maps | Strong critique | V-fetched |
| 32 | MI as Statistical Estimation | Méloux et al. | 2025-10 (v4 May 2026) | arXiv 2510.00845 | Circuits are statistically unstable | Strong critique | V-fetched |
| 33 | Are SAE Benchmarks Reliable? | Chanin | 2026-05 | arXiv 2605.18229 | TPP and SCR unreliable | Strong critique | V-fetched |
| 34 | ICA Lens | Liu & Han | 2026-06 | arXiv 2606.11722 | ICA is competitive with SAEs | Moderate; leans on TPP | V-fetched |
| 35 | Represented Is Not Computed | Darade & Thorat | 2026-05 | arXiv 2605.22488 | Decodable intermediates are not on the causal route | Toy; 3 seeds; strong design | V-fetched |
| 36 | Cross-Rule Transfer | Yuan & Vlachos | 2026-08 | arXiv 2608.29431 | Reasoning-repair steering is a global label bias | Strong specificity critique; models not seen on abstract page | V-fetched |
| 37 | Neel Nanda on 80,000 Hours | Nanda | 2025-09 | EA Forum crosspost | Ambitious reverse engineering is "probably dead"; small algorithmic tasks are "not super productive anymore" | Opinion | V-fetched |

Items surfaced by search but not opened (leads): *On the CoT Monitorability of Looped Language Models* (arXiv 2610.02741); *How Transparent is DiffusionGemma?* (2606.20560); *A Concrete Roadmap towards Safety Cases based on CoT Monitoring* (2510.19476); *Is CoT Really Not Explainability? CoT Can Be Faithful without Hint Verbalization* (2512.23032); *CoT Is Not Explainability* (Barez et al., Oxford, 2025); *Rank-1 LoRAs Encode Interpretable Reasoning Signals* (2511.06739); *Locate, Steer, and Improve* survey (2601.14004); *Position: Don't Just "Fix it in Post"* (training dynamics, 2606.06533); *Post-hoc reasoning in chain of thought* (LessWrong); Apollo's APD/SPD parameter-decomposition line (2501.14926, 2506.20790).

---

## 3. Which methods are trustworthy for which claims (my synthesis)

| Claim type | Adequate methods | Inadequate alone |
|---|---|---|
| "Info X is present at layer L" (decodability) | Linear probe with control tasks, random-model baseline and a text-surface baseline; difference-in-means | SAE auto-interp labels; unconstrained nonlinear probes |
| "Component C matters for behaviour B" (causal involvement) | Activation patching with minimal pairs, logit diff, both noising and denoising, mean or resample ablation, variance over prompts; AtP\* as a screen then verified | Zero-ablation alone; attribution scores alone; single-seed circuits |
| "Variable V is computed and used via subspace S" (computational role) | DAS or interchange interventions with linear or low-rank maps, random-model control, held-out generalization, dormant-pathway check; J-lens-style swaps with matched controls | Probes (Darade & Thorat); unconstrained causal abstraction (Sutter et al.); single subspace-patch success (Makelov et al.) |
| "Step S in a CoT causally shapes the answer" | On-policy resampling (Thought Anchors/Branches), with distributions over continuations | Hand-edited CoT (off-policy) |
| "Intervention I improves reliability" (RQ4) | Steering or ablation with norm-matched random baselines, logit-bias equivalence, CRT or off-target tasks, fix-rate and break-rate, paired statistics over reruns, ≥2 model families | Benchmark gain alone (Yuan & Vlachos); SAE-feature steering (AxBench, Basu) |
| "The mechanism generalizes" | Replication across ≥2 families and scales, held-out task families, seeds | One model, one template set |

---

## 4. Minimum evidence bar for a NeurIPS/ICML/ICLR main-track mechanistic paper on reasoning (late 2026)

This is my judgement, inferred from what recent accepted work does (MIB at ICML 2025, AxBench at ICML 2025, Thought Branches at ICLR 2026, FlashTrace as an ICML 2026 oral, Latent CoT Dynamics at ICML 2026) and from what the critiques now make reviewers ask for.

1. **Causal, not just decodable.** At least one intervention-based result on the central claim. Probes alone will draw the Darade & Thorat / "diagnostic not causal" objection.
2. **Baselines that rule out cheap explanations:**
   - Random-init or random-direction controls (Heap; Sutter).
   - Linear probe or difference-in-means vs SAE (GDM; AxBench; MIB).
   - Logit-bias equivalence and off-target specificity for any steering (Yuan & Vlachos).
   - A prompting baseline for any "fix" (AxBench).
3. **On-policy handling of CoT:** resampling-based estimates, not only edited traces (Thought Branches).
4. **Statistics:**
   - Multiple-comparison control over layer and head sweeps.
   - Bootstrap CIs over prompts; multiple seeds.
   - Stability of discovered circuits (Méloux).
   - Behavioural noise floor under nondeterminism (He et al.).
5. **Generalization:** at least 2 model families, ideally including a real reasoning model (e.g. R1-distill, Qwen3 thinking) and not only a toy or GPT-2. Held-out task families. Toy results are acceptable only as ground-truth validation (pragmatic-vision stance).
6. **Report negatives:** where the mechanism or intervention fails, and the break rate alongside the fix rate.
7. **Clear novelty against 2026 competitors:** CRV (2510.09312), Kumaran et al. (2604.22271), Phan et al. (2603.16331), Yuan et al. (2605.09502), the J-lens workspace paper, Venhoff et al., and Transcoder Adapters. A paper on internal error signals in reasoning that ignores these will be judged derivative.

---

## 5. Saturated, deprioritised or "done" directions (as stated by the community)

- **Hill-climbing SAE sparsity-reconstruction trade-offs.** GDM explicitly deprioritised fundamental SAE research; reconstruction error is "not a good proxy task". AxBench and MIB show SAEs no better than simple baselines on steering, detection and variable localization.
- **Using SAEBench TPP/SCR as evidence.** Chanin 2026 says they should not be used.
- **Interpreting small algorithmic tasks or toy models as an end in itself.** Nanda calls it "not super productive anymore"; the pragmatic vision excludes toy models as robustly useful settings without a strong proxy task.
- **Ambitious near-complete reverse-engineering** as a primary goal ("probably dead" per Nanda; "far out of reach" per GDM). Note the post says this is not "useless", only one bet among several.
- **"Probe decodes the error or correctness signal" as a standalone contribution.** This is already shown repeatedly: Zhang et al. 2025 (2504.05419), Yuan et al. 2026 (0.95 AUROC), Basu et al. 2026 (98.2% AUROC), Kumaran et al. 2026. My interpretation: novelty now requires causal-role or intervention results.
- **Hand-edited CoT interventions** as causal evidence (Thought Branches shows these are small and unstable).
- **"Reasoning RL creates new capabilities" framed naively.** Venhoff et al. (RL mostly teaches *when*) and Transcoder Adapters (hesitation features removable without accuracy loss) already cover the base-vs-thinking diffing story for backtracking.

## 6. Important but open (as stated by the community)

From the GDM agenda (2025-12-01):
- How to reverse-engineer an answer that emerges over a long CoT with self-checks.
- Choosing which forward passes matter.
- Sampling is stochastic and non-differentiable, which breaks gradient attribution.
- CoTs run to thousands of tokens.
- Long CoT allows far more serial computation, so single-pass methods like attribution graphs, which assume few serial steps, may not hold.
- Causal interventions either go off-policy or yield incomparable trajectories.
- Latent-reasoning interpretability is a future priority, but it is unclear which current models are good proxies.

Other open directions:
- **Knowledge-to-action gap.** Internal error signals exist but interventions mostly fail to fix errors (Yuan et al.; Basu et al.); one positive counterexample is Phan et al. *Why* the signal is diagnostic but not causal, and which representations are levers versus readouts, is unresolved and maps directly onto RC RQ3/RQ4. My interpretation: this is the sharpest open seam for RC.
- **Second-order confidence and correctability in multi-step reasoning.** Kumaran et al. show it for factual QA and MNLI only.
- **The relationship between the J-space/workspace and multi-step computation.** Intermediate swaps act about 17% earlier in depth; J++ claims better recovery of latent reasoning variables. Open models now have J-lens readouts on Neuronpedia (per Anthropic).
- **Introspection:** scalable verification, generalization, and whether self-reports are causally coupled to mechanisms (Belinda Li's open problems; Lindsey: unreliable).
- **Faithful long-horizon attribution** (FlashTrace is a start).
- **Statistical robustness standards** for circuits (Méloux).
- **Better SAE and feature evaluations,** including predicting which features steer (Anthropic May 2026: "far from solved").

## 7. Disagreements to keep visible

- Steering to fix reasoning: positive (Phan et al. 2026; Venhoff et al.; CRV feature fixes) vs negative (Yuan et al. 2026; Basu et al. 2026; Yuan & Vlachos CRT). Possible reconciling variables (my hypotheses, untested): error type (arithmetic slips vs knowledge gaps), intervention site (early vs late layers), whether the gain survives a logit-bias-equivalence control, and on- vs off-policy errors.
- ICA vs SAEs: the ICA advantage relies partly on TPP, which Chanin says is unreliable.
- Latent reasoning: "interpretable with current tools" (Cywiński et al.; Dilgren & Wiegreffe) vs a caution that this may stem from joint training with verbal CoT and may not hold for RL-only or larger models (stated by Cywiński et al. themselves).

## 8. RC-specific implications (recommendations for PI decision; nothing frozen)

- Treat probes as a screening step only. Budget causal tests (patching or DAS with constrained maps, on-policy resampling) from the start of any RQ1/RQ2 study.
- Any RQ4 intervention should come with the full specificity battery: random-direction, logit-bias equivalence, CRT-style off-target, fix and break rates, and a prompting baseline.
- Use naturally occurring errors (found by resampling) alongside injected errors to avoid the off-policy artifact.
- Infrastructure that exists: Gemma Scope 2 (Gemma 3, all sizes, transcoders); circuit-tracer; Goodfire R1 SAEs; J-lens readouts on Neuronpedia; J++ code (per Anthropic). Check licences and availability before planning.
- RC's closed-model tier (Sol/Astra, Fable, Opus) supports only behavioural and resampling methods. Mechanistic claims must come from open models, and nondeterminism controls are needed for the API tier.

## 9. Gaps in this sweep (not verified; the search budget ran out)

- Anthropic's "natural language autoencoders" (surfaced only as a news headline; unverified).
- Chen et al. 2025, *Reasoning Models Don't Always Say What They Think* (Anthropic; PK, not re-fetched).
- Apollo Research reasoning-specific interpretability (only APD/SPD parameter-decomposition papers surfaced).
- MATS 2026 project lists; the five future directions in the Pan et al. survey; the full-text recommendations of Heimersheim & Nanda and Biderman et al.
- The papers listed as "leads" in Part 2.
- Venue status of Predictive Concept Decoders (listings for both ICML 2026 and NeurIPS 2026 appeared; unresolved).
