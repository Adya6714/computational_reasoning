# RC Literature Map, Direction A: RQ1 Representation of Computational State

Prepared for: RC (Reasoning Computation) programme, PI review
Date: 2026-11-19
Status: literature research only. No experiments run, no compute spent, no repositories touched. Nothing here is a PI-approved decision. Candidate experiments in Section 8 are ideas for discussion, not proposals to run.

---

## 0. Scope, method and verification legend

**Scope.** How LLMs (and small transformers used as model organisms) internally represent computational state during multi-step processing: variables, numbers and intermediate values; entity–attribute bindings; entity and world state across updates; board and world models; program-execution state; number geometry; represented-vs-used dissociations; persistence and decay of state over many updates; cross-model universality; latent and continuous reasoning tokens as carriers of state.

**Method.** I used the literature-scout skill workflow (broad search, then primary sources). Searches used WebSearch. Primary pages fetched were arXiv abs/html, alphaXiv mirrors of arXiv abstracts, ACL Anthology PDFs, transformer-circuits.pub and GitHub. The shared web-search budget for this session ran out partway through, so a few planned checks could not be done. These are listed in Section 10. The project's authoritative programme document (`RC_Research_Programme_Handoff_for_Claude.md`) cannot be reached from this session, so RQ framing comes from the task brief.

**Verification legend.**
- **[FT]**: key details verified from the full text (HTML/PDF) this session.
- **[ABS+]**: verified from the abstract plus page-level details (an extracted summary of the paper page), not a full read.
- **[ABS]**: abstract only.
- **[MEM]**: from my prior knowledge. Not re-fetched this session. Check before citing.

**Evidence ladder used throughout:**
1. **Decodability.** A probe can read it out.
2. **Localization.** Specific layers, positions, heads or subspaces carry it.
3. **Causal involvement.** Intervening on it changes behaviour.
4. **Computational role.** We know what operation consumes it and how.
5. **Generalization.** The finding holds across models, tasks, scales or distributions.

Each card below separates **Reports** (what the paper reports), **Authors' interpretation** and **My interpretation**.

---

## 1. One-page summary

- **Decodability of computational state is near-ubiquitous and cheap. It is a weak signal on its own.** Board states (Othello, chess, Sudoku, Tower of Hanoi), entity bindings, program values, numbers and intermediate arithmetic results are all linearly decodable, often at greater than 90% accuracy. Several 2026 papers show that decodable state can be causally unused or only weakly used:
  - Darade & Thorat 2026: R² 0.94–0.96 for intermediates that are not on the causal route.
  - Balogh & Jelasity 2026: chess board probes have little causal role.
  - Aswal et al. 2026: latent-reasoning patterns also appear in control models.
  - Ravulapalli & Chadha 2026: decodability on errors does not prove information was discarded.
- **Binding is the best-characterized state mechanism.** The account runs from binding IDs (Feng & Steinhardt 2024) to Ordering-ID subspaces (Dai et al.) to cell-based 2D binding subspaces (Dai et al., ACL 2026). Gur-Arieh et al. (ICLR 2026) show retrieval mixes positional, lexical and reflexive mechanisms, and the positional one gets noisy in middle positions as entity count grows. Lookback pointers (Prakash et al. 2025) and retrieval-time rebinding (Oh & Demberg 2026) complete the picture. The account is strong up to rung 4 on toy templates and weak on naturalistic text.
- **State updates are probably not tracked incrementally in pretrained LLMs on box-style tasks.**
  - Tang et al. (ICML 2026) find no incremental world-state tracking across tokens or layers. Models instead aggregate query-relevant information in parallel at the last token. REMOVE is implemented as a fragile global suppression tag that decays roughly linearly with the number of operations.
  - Oh & Demberg (2026) independently find that swaps are applied as remapping at retrieval time, not as a re-encoded state.
  - This conflicts in spirit with small-model results where state is built incrementally: Li, Guo & Andreas 2025 (associative scan) and the Sudoku and Hanoi world models.
- **Representation maintenance, not formation, is emerging as a failure locus.**
  - Pereira & Zuidema (2026): Qwen3.6-27B and R1-Distill-32B encode the Tower-of-Hanoi state-space geometry almost perfectly at prompt end, then lose it during planning. Re-injecting the prompt-time representation improves performance.
  - Chen et al. (2026, Brewing to Resolution): answers are linearly available about 38% of depth before they are usable. Re-injecting the earlier state rescues 47.8% of "overprocessed" failures.
  - Tang et al.: REMOVE-tag decay.
  - These are directly on the RQ1 to RQ3 boundary and are the most promising thread for RC.
- **Number representation geometry is well documented but contested in its details.** Proposals include Fourier/helix features (Zhou et al. 2024; Kantamneni & Tegmark 2025), per-digit circular base-10 codes (Levy & Geva 2025), universal sinusoidal codes (Štefánik et al., ACL 2026) and a "bag of heuristics" at the computation level (Nikankin et al.). Fu et al. (2026) show Fourier spikes appear even in raw token frequencies and do not imply usable modular geometry.
- **Latent reasoning tokens:**
  - The superposition story is theoretically clean: parallel BFS, Zhu et al. (NeurIPS 2025).
  - Empirically it holds mainly in from-scratch models (Rizvi-Martel et al. 2026).
  - Matched-control and causal studies show many "observable patterns" are not explanations (Aswal et al. 2026; Zhang et al. 2025).
- **The biggest gaps for RC:**
  1. No study tracks the same state variable from formation through maintenance to readout across many updates, in a pretrained LLM, with causal tests at every rung.
  2. Represented-vs-used dissociations exist almost only in toy models.
  3. Universality claims are mostly about static codes (numbers, boards), not dynamic state-update mechanisms.
  4. Very little work connects state representation in explicit long chain-of-thought (reasoning models) to errors.

---

## 2. Evidence cards: foundations and probing methodology

### 2.1 Probing methodology foundations [MEM]
- Hewitt & Liang 2019, "Designing and Interpreting Probes with Control Tasks" (EMNLP 2019).
- Elazar et al. 2021, "Amnesic Probing" (TACL).
- Belinkov 2022, "Probing Classifiers: Promises, Shortcomings, and Advances" (Computational Linguistics).
- Park, Choe & Veitch 2024, "The Linear Representation Hypothesis and the Geometry of LLMs" (ICML 2024).
- Engels et al., "Not All Language Model Features Are Linear" (ICLR 2025): circular day/month features.
- **Relevance:** these set up the rung-1 vs rung-3 distinction that 2026 work keeps rediscovering. Control tasks and amnesic or causal follow-ups should be minimum standards for any RC probing claim.
- **Verification:** [MEM]. Venues are from memory.

### 2.2 Li, Nye & Andreas 2021, "Implicit Representations of Meaning in Neural Language Models" (ACL 2021) [MEM]
- **Reports:** linear probes recover entity states in Alchemy and TextWorld from BART/T5 encodings, with some intervention evidence.
- **Relevance:** the earliest "entity state is linearly decodable" paper in pretrained LMs. It is the ancestor of the box-tracking line.
- **Verification:** [MEM].

---

## 3. Evidence cards: binding

### 3.1 How do Language Models Bind Entities in Context?
- **Source:** Jiahai Feng, Jacob Steinhardt. arXiv 2310.17191 (v2 May 2024). Venue ICLR 2024 [MEM, the venue is not shown on the arXiv page]. https://arxiv.org/abs/2310.17191
- **RQ:** how LMs bind entities to attributes in context.
- **Models/tasks:** Pythia and LLaMA families. Tasks: CAPITALS, PARALLEL, FRUITS, SHAPES, ONEHOP, plus an MCQ task.
- **Method:** causal interventions (activation swaps, position manipulations), extraction of difference vectors.
- **Reports:**
  - Binding is **factorizable**: swapping attribute activations rebinds.
  - Binding is **position-independent**.
  - Binding is **additive**: activation = feature + binding-ID vector.
  - Linear combinations of binding IDs remain valid. Too-close IDs drop accuracy to chance.
  - Difference vectors transfer across tasks.
  - The mechanism appears in every "sufficiently large" model tested and becomes more effective with scale.
  - The MCQ task appears to use "direct binding" instead.
- **Ladder:** decodability, localization (entity/attribute token activations), causal involvement, partial computational role (abstract IDs matched at retrieval). Generalization holds across two families and several tasks.
- **Limitations / alternatives:** templated, short contexts with 2–3 entities. Later work (Gur-Arieh et al. 2025/26) shows the "positional" account degrades as entity count grows. Dai et al. argue a separate Ordering-ID signal is not captured by binding IDs.
- **Open:** how IDs are written (which heads), capacity limits, behaviour under updates.
- **Verification:** [ABS+]. No numbers extracted.

### 3.2 Representational Analysis of Binding in Language Models
- **Source:** Qin Dai, Benjamin Heinzerling, Kentaro Inui. arXiv 2409.05448 (v3 Oct 2024). Venue not shown on the page. https://arxiv.org/abs/2409.05448
- **Models:** Llama2-7B (main), Llama3-8B, Qwen1.5-7B, Pythia-6.9B, Float-7B.
- **Tasks:** six relation datasets (is_in, sell, apply, move, bring, push), box-style entity tracking.
- **Method:** PCA/ICA on entity-token activations (about 1k samples per relation), then edits along the top PC with step count and scale α, plus steering vectors.
- **Reports:**
  - A low-rank subspace encodes an **Ordering ID (OI)**. PC1 tracks input order, most clearly in middle layers (layer 8 for Llama2-7B).
  - Editing along OI-PC shifts which attribute is bound. Logit-difference and logit-flip curves peak when the step count matches the target's binding ID.
  - Controls (pseudo-relations, fillers, interjections) address a pure-position explanation.
- **Authors' interpretation:** OI is a causal component of binding that Feng & Steinhardt's account misses.
- **Ladder:** decodability, localization (subspace), causal involvement. Generalization across 5 models.
- **Limitations:** OI and token position remain hard to separate fully. Templated data.
- **Verification:** [ABS+].

### 3.3 Cell-Based Representation of Relational Binding in Language Models
- **Source:** Qin Dai, Benjamin Heinzerling, Kentaro Inui. ACL 2026 (Long), pp. 47464–47524. https://aclanthology.org/2026.acl-long.2194.pdf
- **Models:** Llama3-8B-Instruct, Qwen3-8B.
- **Data:** synthetic discourses in 5 domains, rewritten into narratives by GPT-4o-mini, 1,000 narratives per context.
- **Method:** PLS regression from layer-15 attribute-token activations to (entity index, relation index), using 2–5 components. Activation patching along the top-2 PLS directions. Translation vectors for cross-domain transfer.
- **Reports:**
  - Near-perfect R² for entity and relation indices. The signal is strongest in layers 10–20, peaking near 15.
  - Activations form a **grid**: one axis for entity index, one for relation index.
  - Patching changes predicted attributes. Perturbing along CBR directions lowers accuracy, random directions do not.
  - Cross-context R² is 0.44–0.82 without a translation vector and 0.96–0.99 with it.
  - Index prediction is about 0.95 across 13 discourse patterns.
  - On a Feng et al. binding task: 0.95 / 0.94 accuracy (pro- / anti-stereotypical).
- **Ladder:** decodability, localization (subspace, layer band), causal involvement. Limited generalization (2 models, synthetic narratives).
- **Limitations (authors):** no head or neuron localization, no account of how the subspace forms, synthetic data.
- **My interpretation:** this extends binding IDs to a 2D index code. It is the clearest "coordinate system for state slots". It is a natural readout target for RC if state is defined as slot contents.
- **Verification:** [FT, partial: first ~100k characters].

### 3.4 Mixing Mechanisms: How Language Models Retrieve Bound Entities In-Context
- **Source:** Yoav Gur-Arieh, Mor Geva, Atticus Geiger. arXiv 2510.06182 (v2 May 2026). ICLR 2026 (per the ICLR virtual site and mlanthology listing). https://arxiv.org/abs/2510.06182
- **Reports:**
  - The **positional** retrieval mechanism becomes noisy and unreliable for **middle positions** as the number of bound entities grows.
  - Models compensate with a **lexical** mechanism (retrieval via the bound counterpart) and a **reflexive** mechanism (direct pointer).
  - The pattern is consistent across **9 models and 10 binding tasks**.
  - A causal model mixing all three mechanisms predicts next-token distributions with **95% agreement** and generalizes to longer open-ended text interleaved with entity groups.
- **Ladder:** causal involvement plus a computational-role model (a causal abstraction). Strong generalization across models.
- **Why it matters for RC:** it gives a mechanistic account of capacity-dependent degradation of state retrieval, a direct RQ1 to RQ3 bridge.
- **Open:** behaviour under state updates (no updates are studied), and naturalistic narratives.
- **Verification:** [ABS]. Model names not extracted.

### 3.5 Monitoring Latent World States in Language Models with Propositional Probes
- **Source:** Jiahai Feng, Stuart Russell, Jacob Steinhardt. ICLR 2025. https://arxiv.org/abs/2406.19501
- **Method:**
  - Domain probes (linear) decode entities and attributes.
  - A **Hessian-based binding subspace** (SVD of ∇x∇yF, top-k) is used to compose them into propositions.
- **Reports:**
  - The top 50 of 5120 dimensions capture binding, outperforming DAS.
  - Jaccard 0.99 on templated data. On paraphrased stories: 0.90 Jaccard but 0.55 exact match, versus 0.93 for prompting.
  - Under prompt injection, prompting accuracy fell from 1.00 to 0.07 while probes stayed at 0.98.
  - Under a backdoor, prompting scored 0.00 while probes kept 0.68 Jaccard.
- **Authors' interpretation:** models may encode faithful world models but decode them unfaithfully.
- **My interpretation:** this is the mirror image of "represented is not computed". Here the represented state is correct and the output ignores it. Both directions break the assumed link between representation and use.
- **Verification:** [ABS+]. The model was not named on the page (d=5120 suggests a 13B-class model).

### 3.6 Language Models use Lookbacks to Track Beliefs
- **Source:** Nikhil Prakash, Natalie Shapira, Arnab Sen Sharma, Christoph Riedl, Yonatan Belinkov, Tamar Rott Shaham, David Bau, Atticus Geiger. arXiv 2505.14685 (v3 Feb 2026). Preprint. Code and data: https://belief.baulab.info/
- **Data:** CausalToM, a dataset of two characters, two objects and state changes, with and without visibility.
- **Reports:**
  - A **lookback** mechanism binds character–object–state triples via Ordering IDs in low-rank subspaces of the state token.
  - Answering first retrieves the state ID, then the state token.
  - Visibility statements create a **visibility ID** used to update the observer's beliefs.
- **Ladder:** localization, causal involvement, computational role (pointer dereference via causal abstraction).
- **Relevance:** the clearest account of how a pointer-like state is read. It underlies Oh & Demberg's "dereferencer" group.
- **Verification:** [ABS]. Models not extracted (likely Llama-3-70B per my memory [MEM]; check).

### 3.7 When Models Decide and When They Bind: A Two-Stage Computation for MCQA
- **Source:** Hugh Mee Wong, Rick Nouwen, Albert Gatt. arXiv 2601.03914 (Jan 2026). Preprint.
- **Reports:** newline tokens at option boundaries carry linearly decodable correctness signals. The winning content is decodable first, and the output symbol only later. Permutation tests support "select in content space, then bind to symbol".
- **Relevance:** a minor but useful example of a staged binding computation with timing.
- **Verification:** [ABS].

### 3.8 Decodable In-Context State and Model Output Across Training
- **Source:** Manas Venkata Sai Ravulapalli, Samrath Singh Chadha. arXiv 2609.31401 (Sep 2026). Preprint.
- **Reports:**
  - In Pythia checkpoints, binding-probe accuracy on the model's *errors* rises over pretraining.
  - Probe-guided steering goes from negligible to larger benefit at 2 sizes.
  - Oracle-target steering repairs many early errors.
  - Final-state decoders show no advantage over candidate-logit decoders.
  - An information-theoretic counterexample shows that decodability on errors alone cannot establish that the model "discarded" output information.
- **Relevance:** directly relevant to RQ1/RQ3 methodology. It warns against "the model knew but didn't say" inferences.
- **Verification:** [ABS]. No numbers on the page.

---

## 4. Evidence cards: entity and state tracking across updates

### 4.1 Entity Tracking in Language Models
- **Source:** Najoung Kim, Sebastian Schuster. ACL 2023. https://virtual2023.aclweb.org/paper_P3911.html
- **Reports [MEM]:**
  - Introduces the box dataset: 7 boxes, objects, PUT/REMOVE/MOVE operations.
  - Among GPT-3/3.5 models, only those with substantial code pretraining tracked non-trivially.
  - Small models (T5) could learn tracking by fine-tuning, with limited generalization.
- **Relevance:** it is the canonical testbed used by Tang 2026, Oh & Demberg 2026, Prakash 2024 and Dai 2024.
- **Verification:** [MEM]. Details not re-fetched.

### 4.2 Code Pretraining Improves Entity Tracking Abilities of Language Models
- **Source:** Najoung Kim, Sebastian Schuster, Shubham Toshniwal. arXiv 2405.21068 (2024). https://arxiv.org/abs/2405.21068
- **Reports [MEM]:** comparisons of model pairs differing in extra training. Code pretraining improves entity tracking, math training does not consistently help, and alignment tuning has mixed effects.
- **Verification:** [MEM].

### 4.3 Fine-Tuning Enhances Existing Mechanisms: A Case Study on Entity Tracking
- **Source:** Nikhil Prakash, Tamar Rott Shaham, Tal Haklay, Yonatan Belinkov, David Bau. arXiv 2402.14811. ICLR 2024 [MEM]. https://arxiv.org/abs/2402.14811
- **Models [MEM]:** LLaMA-7B and its fine-tunes (Vicuna, Goat, FLoat).
- **Method:** path patching, DCM (desiderata-based component masking), CMAP (cross-model activation patching).
- **Reports:**
  - Base and fine-tuned models use largely the same circuit.
  - Entity tracking works by tracking the position of the correct entity.
  - Fine-tuning gains come from better handling of positional information.
  - The base model's circuit performs better when run on fine-tuned models.
- **Ladder:** localization (head groups A–D), causal involvement, computational role (positional pointer). Generalization across fine-tunes.
- **Note:** the A–D group scaffold is reused by Tang 2026 and Oh & Demberg 2026.
- **Verification:** [ABS+].

### 4.4 Do Language Models Track Entities Across State Changes? (KEY)
- **Source:** Zilu Tang, Qiao Zhao, Gabriel Franco, Derry Wijaya, Aaron Mueller, Sebastian Schuster, Najoung Kim. arXiv 2605.30233 (May 2026). ICML 2026 poster (icml.cc/virtual/2026/poster/64207). Code: https://github.com/PootieT/entity-tracking-mi
- **Models:** Gemma-2-2B, CodeLlama-13B (main mechanistic work), Llama-3.1-70B. Mostly 0-shot.
- **Tasks:** the Kim & Schuster boxes (7 boxes, 100 objects) with PUT/REMOVE/MOVE, plus new diagnostics of 300 items each: No-op Remove, Shared-label Objects, Re-introducing Removed Object.
- **Method:**
  - Global 8-way, local binary, mention and prior-state probes.
  - Path patching (groups A–D), desiderata-based masking, learned subspace patching.
  - Cross-circuit patching, logit/rank analysis, ternary probes.
  - Single-layer null-space intervention.
- **Reports (CodeLlama-13B):**
  - Global non-trivial probe accuracy is below 0.3, while local probes reach about 0.9.
  - Prior-state probes show no consistent earlier-layer peak, so there is no sequential processing of updates across layers.
  - **Models do not incrementally track world state across tokens or query-relevant state across layers. They aggregate relevant information in parallel at the last token once the query appears.**
  - PUT uses a circuit similar to the DESCRIPTION binding circuit but with partially different heads. Groups A/B overlap, C/D have minimal overlap. Positional information passes through shared subspaces.
  - REMOVE is a **global suppression tag**: removed objects' ranks rise even when REMOVE targets an irrelevant box.
  - The REMOVE tag at the box-ID token **weakens roughly linearly with the number of operations**. The object-token tag is more stable and is the causally relevant one. Tags do not accumulate across phrase boundaries.
  - Behavioural confirmation of predicted failures (DR = degeneration rate, lower is better; IS = intervention success, higher is better; 13B / 70B):

    | Scenario | DR 13B / 70B | IS 13B / 70B |
    |---|---|---|
    | No-op Remove | 0.84 / 0.49 | 0.66 / 0.59 |
    | Shared-label | 0.56 / 0.27 | 0.73 / 0.74 |
    | Re-introduction | 0.62 / 0.01 | 0.24 / 0.50 |

- **Authors' interpretation:** the decay of tags offers one reason chain-of-thought helps entity tracking, since it shortens the context over which tags must persist.
- **Ladder:** decodability (and its absence globally), localization, causal involvement, partial computational role (suppression tag). Rung 5 is partial: the predicted failures replicate at 70B, though the 70B degeneration rates are much lower.
- **Limitations:** main analyses use one model. The full REMOVE circuit was not found (negative results). The fix is single-layer and partial, and re-introduction is not fixed. MOVE labels are undetermined at the object token. Explicit-mention synthetic data.
- **My interpretation:** this is the most important recent paper for RC RQ1. It argues that "state" in pretrained LLMs on these tasks is **not a maintained variable** but is **reconstructed at query time** from token-local tags. That reframes RQ1: the question becomes when models maintain state versus reconstruct it, not only how state is represented.
- **Verification:** [FT, partial: first ~100k of ~247k characters].

### 4.5 A Retrieval Conditioned Rebinding Circuit for Dynamic Entity Tracking in LLMs (KEY)
- **Source:** Soyoung Oh, Vera Demberg. arXiv 2606.08644 (v2 Sep 2026). The ACL Anthology lists an EMNLP 2026 main entry (2026.emnlp-main.1238, seen in search results, not opened). Code: https://github.com/sori424/dynamicET
- **Models:** Gemma2-9B, Gemma3-12B, Llama3.2-3B, Llama3.1-8B (all instruction-tuned).
- **Task:** 3 boxes with a single **Swap**, plus a 5-box variant with a distractor swap.
- **Hypotheses tested:** Global State Update (re-encode after the swap) vs Retrieval-Conditioned Rebinding (keep the original bindings and apply the swap as a permutation of binding IDs at readout).
- **Method:** interchange interventions (IIA), path patching (V/Q), attention-pattern interchange (content vs pointer), binding-ID interventions in Q/K subspaces.
- **Reports:**
  - The circuit has 5 groups: A answer retriever, B dereferencer, C position updater, D swap-position transmitter, E binding anchor.
  - Circuit sizes: 38/672 heads (Gemma-9B), 83/768 (Gemma-12B), 42/672 (Llama-3B), 40/1024 (Llama-8B).
  - Faithfulness (full / circuit / random): Gemma-9B 1.00 / 0.89 / 0.34, Gemma-12B 1.00 / 0.91 / 0.38, Llama-3B 0.71 / 0.71 / 0.34, Llama-8B 0.99 / 0.84 / 0.38.
  - Group B routes addresses rather than content (Gemma-9B pointer intervention Δlogit 6.79 vs 0.26).
  - **Family difference:** in Gemma, binding information sits in query/key subspaces (Q-intervention Δlogit 4.25; Q+K cancels). In Llama it is mainly in keys.
- **Authors' interpretation:** supports retrieval-conditioned rebinding over a global state update. It is consistent with Tang et al.'s parallel aggregation.
- **Ladder:** localization, causal involvement, computational role (permutation over IDs at readout). Partial generalization: 2 families, and the representational signature differs.
- **Limitations (authors):** a single swap, alphabetic boxes, single-token objects. Backup components may be missing. Linear-ID assumption.
- **My interpretation:** two independent 2026 papers converge on "lazy" state, where updates are resolved at query time. Neither tests long update sequences. That is an obvious gap: does lazy resolution break down as the number of operations grows, and is that where errors originate?
- **Verification:** [FT, partial].

### 4.6 (How) Do Language Models Track State?
- **Source:** Belinda Z. Li, Zifan Carl Guo, Jacob Andreas. arXiv 2503.02854 (v3 Oct 2025). ICML 2025 (icml.cc poster 46279).
- **Task:** permutation composition (S5-style swaps). Many state-tracking tasks (finite automata, Boolean evaluation) reduce to it.
- **Reports:**
  - Trained or fine-tuned LMs consistently learn one of two mechanisms:
    - an **associative scan** (as in Liu et al. 2023 and Merrill et al. 2024 theory), or
    - a **parity-associative** algorithm that uses parity to prune, then a scan.
  - Associative-scan models generalize better and converge faster.
  - Intermediate training tasks steer which mechanism emerges.
- **Ladder:** computational role and some generalization across training setups.
- **My interpretation:** this shows incremental, hierarchical state composition is learnable when trained for. Contrast this with Tang et al.'s finding in 0-shot pretrained models on natural language. The difference may come from training regime and task format (symbolic permutations vs narrative). This disagreement is worth resolving.
- **Verification:** [ABS]. No numbers on the page.

### 4.7 Scaling Laws for State Dynamics in Large Language Models
- **Source:** Jacob X. Li, Shreyas S. Raman, Jessica Wan, Fahad Samman, Jazlyn Lin. arXiv 2505.14892 (May 2025). Preprint.
- **Models:** GPT-2 XL, Pythia-1B.
- **Reports:**
  - Box tracking is about 70% at low complexity and below 30% beyond 5 boxes.
  - DFA accuracy is below 50% with more than 10 states.
  - Patching finds state-carrying heads (GPT-2 XL L22H20; Pythia L10–14).
  - Action information is not reliably routed to the final token.
- **Caveat:** small and old models. Low-rigour preprint.
- **Verification:** [ABS+].

### 4.8 Entity tracking emerges in sub-billion parameter LMs and exceeds human performance in naturalistic narratives
- **Source:** Karolina Drożdż, Micha Heilbron. arXiv 2608.18083 (2026). Preprint.
- **Models:** Pythia 70M–12B, OLMo 2 1B–32B, Llama 3.3 70B, Qwen 2.5 72B. Humans N=48.
- **Reports:**
  - Human accuracy is 75.3% (explicit) / 79.3% (implicit) and degrades with complexity (about −32% odds per complexity unit) but not with length.
  - Pythia implicit accuracy rises from 53.5% (70M) to 89.6% (12B).
  - Contemporary large models stay near ceiling.
  - Instruction tuning improves explicit but not implicit performance.
- **Relevance:** behavioural only. It is useful because it supplies **naturalistic narrative stimuli** and Pythia/OLMo checkpoint models with public training data, enabling mechanistic follow-up.
- **Verification:** [FT, partial].

---

## 5. Evidence cards: world models and board state

### 5.1 Othello-GPT (Li et al. 2023, ICLR 2023) and linear world models (Nanda, Lee & Wattenberg 2023, BlackboxNLP)
- **Reports [MEM]:**
  - Li et al.: nonlinear probes recover the board, and interventions on it change move predictions.
  - Nanda et al.: the board is **linearly** decodable in "mine/theirs" coordinates, and linear interventions work.
- **Ladder:** decodability, causal involvement. A canonical example.
- **Verification:** [MEM]. Nanda et al. venue seen in search (aclanthology 2023.blackboxnlp-1.2).

### 5.2 Emergent World Models and Latent Variable Estimation in Chess-Playing Language Models
- **Source:** Adam Karvonen. arXiv 2403.15498 (v2 Jul 2024). Code: https://github.com/adamkarvonen/chess_llm_interpretability
- **Reports:**
  - 8-layer (25M) and 16-layer (50M) models trained on about 16M Lichess games.
  - Legal-move rate 99.6–99.8%.
  - Board probes reach 99.1–99.6% (randomly initialized models about 75%).
  - Skill probes reach 88.6–90.5% (random models about 70%).
  - Removing a piece from the internal board raised legal-move rate on the modified board from about 41% to 90–92%.
  - Skill-vector interventions change win rate (e.g. 16.7% to 43.2% on randomized openings).
- **Ladder:** decodability, causal involvement (imperfect: about 8% of moves remain illegal).
- **Verification:** [FT, partial].

### 5.3 Revisiting the Othello World Model Hypothesis
- **Source:** Yifei Yuan, Anders Søgaard. arXiv 2503.04421 (Mar 2025). ICLR 2025 workshop (per mlanthology listing).
- **Models:** GPT-2, T5, BART, Flan-T5, Mistral, LLaMA-2, Qwen2.5, all trained on Othello.
- **Reports:**
  - Up to 99% unsupervised grounding.
  - Up to 93.1% supervised representation alignment across models (e.g. GPT-2 vs BART).
  - Natural-language pretraining does not reliably help.
  - 2-hop prediction drops significantly.
- **Relevance:** cross-architecture universality of a state representation, with a static board.
- **Verification:** [ABS+].

### 5.4 MetaOthello: A Controlled Study of Multiple World Models in Transformers
- **Source:** Aviral Chawla, Galen Hall, Juniper Lovato. arXiv 2602.23164. PMLR v306 (proceedings.mlr.press/v306/chawla26a, seen in search). Exact venue not confirmed.
- **Reports:**
  - Small GPTs trained on mixtures of Othello variants learn a **mostly shared** board representation.
  - Probes from one variant steer another.
  - Isomorphic variants with remapped tokens differ by **a single orthogonal rotation**.
  - Layer specialization: early layers are game-agnostic, a middle layer identifies the game, later layers specialize.
  - α-scores above 0.98.
- **Caveat:** some figures (90% Procrustes overlap, the rotation detail) came from an AI overview on alphaXiv, not the abstract. Verify against the PDF.
- **Verification:** [ABS] for the core claims, unverified for the specific numbers.

### 5.5 Verification of the Implicit World Model in a Generative Model via Adversarial Sequences
- **Source:** András Balogh, Márk Jelasity. arXiv 2602.05903 (Feb 2026). Preprint.
- **Models:** 24 GPT-2-style chess models (86M), across 6 datasets and 4 objectives (including joint board-probe training).
- **Reports:**
  - **No model is sound.** The Illegal-Move-Oracle adversary succeeds at 0.387–1.000.
  - Board-State-Oracle adversaries are weak.
  - For large datasets, only a small share of BSO-induced illegal moves are illegal by the probe (e.g. 0.023). The probe tracks the true board better than the model's own predictions do.
  - Gradients for the board probe and next-token head are nearly orthogonal (cosine distance about 0.97–1.00), and joint training does not help.
- **Authors' interpretation:** linear board-state probes have little causal role in next-move prediction for most models.
- **My interpretation:** strong evidence for represented-but-not-(fully)-used in a world-model setting. It complicates the Karvonen intervention results. The difference may lie in intervention method (adding probe directions vs adversarial sequences) and data scale.
- **Verification:** [FT, partial].

### 5.6 Transformers Linearly Represent Highly Structured World Models (Sudoku)
- **Source:** Roman Kniazev, Nathanaël Fijalkow. arXiv 2605.18847 (May 2026). Preprint.
- **Model:** 8-layer transformer trained on solver traces. 98.4% per-cell accuracy.
- **Reports:**
  - Probes for "digit d in substructure S" (row/column/box) are perfect in mid-layers, while per-cell probes plateau at about 0.8. **The state code follows the constraint structure, not the surface grid.**
  - Patching substructure directions at layer 4 drops the target logit by about 24.8 and changes the top-1 prediction in about 99% of cases.
  - Frozen probes keep AUC near 1.0 across the solving trace, so the representation persists.
  - Substructure-aligned heads exist.
  - A naked-single circuit of 91 final-MLP neurons, each boosting placement logits by about +3.0.
- **Ladder:** a rare case reaching rungs 1–4 (computational role) in one model.
- **Limitations:** one size, one puzzle, a single patching protocol.
- **Verification:** [FT, partial].

### 5.7 Transformers Struggle to Use Their Emergent World Models: Revisiting the Tower of Hanoi, and the Illusion of Thinking (KEY)
- **Source:** Devin Pereira, Willem Zuidema. arXiv 2608.07077 (Aug 2026). Preprint.
- **Models:** small from-scratch transformers, Qwen3.6-27B, DeepSeek-R1-Distill-Qwen-32B.
- **Reports:**
  - Small models develop a linearly decodable, geometrically faithful **Sierpinski-triangle** representation of the state space that is causally involved.
  - Both large reasoning models encode it "almost perfectly" at prompt end, yet fail most tasks with more than 3 rings.
  - The failure is traced to **decay of the world-model representation during planning (CoT)**.
  - **Injecting the prompt-time representation at inference improves performance.**
- **Authors' interpretation:** current LRMs build a world model and then lose it. The failure is one of maintenance, not of acquisition.
- **Ladder:** decodability, causal involvement (via rescue injection), and an RQ3-relevant failure mechanism.
- **Caveats:**
  - No numbers were obtained (the page summary lacked them; the arXiv full text was rate-limited).
  - "Decay" might reflect the probe's distribution shift across CoT positions rather than information loss. Compare Kniazev & Fijalkow, where an exact-match drop was a threshold artifact while AUC held.
  - The rescue effect needs careful controls: does injecting any prompt-state vector help, or only the correct one?
- **Verification:** [ABS+]. **The full text must be read before RC relies on it.**

### 5.8 Evaluating the World Model Implicit in a Generative Model (Vafa et al. 2024, NeurIPS 2024) [MEM]
- **Reports:** Myhill–Nerode-based metrics show that models with high next-token accuracy (NYC taxi routes, Othello) have incoherent implicit world models.
- **Relevance:** a behavioural counterpart to the probe-based optimism.
- **Verification:** [MEM].

### 5.9 Transformers Represent Belief State Geometry in their Residual Stream
- **Source:** Adam S. Shai, Sarah E. Marzen, Lucas Teixeira, Alexander Gietelink Oldenziel, Paul M. Riechers. arXiv 2405.15943 (v2 Nov 2024). NeurIPS 2024 poster (neurips.cc 94708).
- **Reports:**
  - Transformers trained on HMM-generated data linearly represent **Bayesian belief states** over hidden states, including fractal geometries.
  - These are sometimes spread across layers.
  - They encode information about the entire future.
- **Relevance:** a normative theory of what "state" should be represented: the predictive belief state, not the literal world state. It offers a principled definition of computational state for RQ1. Follow-ups exist (LessWrong "Constrained belief updates…", Simplex progress report July 2025) but were not fetched.
- **Verification:** [ABS].

---

## 6. Evidence cards: program and execution state, intermediate values

### 6.1 Emergent Representations of Program Semantics in Language Models Trained on Programs
- **Source:** Charles Jin, Martin Rinard. arXiv 2305.11169 (v3 Aug 2024). ICML 2024 [MEM].
- **Reports:**
  - A 350M model trained on Karel programs (no execution traces).
  - Probes decode program state (direction, position, obstacles) at 60–90% in the final phase. This correlates with generation correctness (R² above 0.8).
  - States are encoded up to 2 steps ahead.
  - **Semantic probing intervention:** redefine the semantics and show that probes trained on alternative semantics do worse, separating what the model represents from what the probe learns.
- **Relevance:** a key methodological control for "is the state in the model or in the probe?"
- **Verification:** [ABS+].

### 6.2 How Do Transformers Learn Variable Binding in Symbolic Programs?
- **Source:** Yiwei Wu, Atticus Geiger, Raphaël Millière. ICML 2025 (PMLR 267). https://arxiv.org/abs/2505.20896. Interactive: variablescope.org
- **Model/task:** a 12-layer, 37.8M transformer trained on 16-line programs (`var=const`, `var=var`) with chains up to 4 hops and distractors.
- **Reports:**
  - Three training phases: about 12% accuracy, then about 56% via line-1/2 heuristics, then 99%+ with a general mechanism.
  - Root values are carried along the RHS token positions of the chain, with specific heads per hop.
  - **The general mechanism is layered on top of the heuristics, not replacing them.**
  - Constants and variable names occupy separable subspaces (swap success 92.17% / 87.08%).
  - **Linear probes of full program state reach only 8.90%, and the best variable-value probe 30.87%.**
  - Generalizes to 13 hops when the answer is not on lines 1–2.
- **My interpretation:** a striking inverse of Darade & Thorat. Here the computation is causally clear and the state is *not* linearly decodable. State can be carried as pointers or addresses (dereferencing) rather than as values. RQ1 must allow for value-coded vs pointer-coded state.
- **Verification:** [FT, partial].

### 6.3 From Brewing into Resolution: Tracing Internal Reasoning Trajectories in LLMs (KEY)
- **Source:** Siyue Chen, Yifu Guo, et al. arXiv 2606.17648 (v3 Oct 2026). Preprint.
- **Models:** Qwen2.5-Coder-7B (anchor) plus 15 more from the Qwen, Llama and DeepSeek families.
- **Tasks:** 6 code families (Computing, Function Call, Loop, Loop-unrolled, Conditional, Value Tracking), 24,300 programs with single-digit answers, plus CRUXEval-O.
- **Method:**
  - **Availability:** a layer-wise linear probe.
  - **Readiness:** context-stripped decoding, Patchscopes-style.
  - Landmarks: FPCL (first probing-correct layer), FJC (first joint-correct layer).
  - Four outcome classes: Resolved, Overprocessed, Misresolved, Unresolved.
- **Reports:**
  - Probing is correct no later than CSD in 74.2% of samples.
  - The "Brewing" interval is about 10.7 layers (about 38% of depth) in the anchor model and 24–42% across models.
  - Re-injecting the FJC state restores 47.8% of Overprocessed samples. Re-injecting the FPCL state recovers 22–38% of Unresolved samples.
  - Loop vs unrolled programs diverge between availability and readiness. Late-MLP transplant closes 82.6% of the logit gap.
  - Arithmetic steps 2 to 4: Resolved falls from 42.6% to 12.6%. Call depth 1 to 3: Resolved falls from 61.1% to 2.5%.
- **Ladder:** decodability, localization (layers), causal involvement (rescue).
- **My interpretation:** introduces the useful distinction **available vs usable state**. Its "Overprocessed" class (correct, then lost) parallels Pereira & Zuidema's maintenance failure, but across depth within one token rather than across CoT tokens.
- **Limitations:** single-digit answers, short programs. The operational definitions depend on the readout.
- **Verification:** [FT, partial].

### 6.4 LLMs Faithfully and Iteratively Compute Answers During CoT: A Systematic Analysis With Multi-step Arithmetics
- **Source:** Keito Kudo, Yoichi Aoki, Tatsuki Kuribayashi, Shusaku Sone, Masaya Taniguchi, Ana Brassard, Keisuke Sakaguchi, Kentaro Inui. arXiv 2412.01113. Code: github.com/keitokudo/faithful-cot-multistep-arithmetic. Venue not shown.
- **Models:** 9 models, including Qwen2.5 7–32B, Yi1.5, Llama3.1-8B, Llama3.2-3B, Mistral-Nemo.
- **Reports:**
  - Before CoT, variable values are poorly decodable (about 18–26% for the deepest variable).
  - During CoT they become decodable at the position where they are written (97–100%).
  - Unneeded variables stay about 24% decodable.
  - Patching shows **recency**: the model relies on the most recent relevant intermediate result.
- **Authors' interpretation:** the models compute sub-answers on the fly during CoT, so the CoT is faithful.
- **Relevance:** in explicit CoT, intermediate state is externalized into tokens and re-read. The relevant "state" for long CoT may be token-anchored.
- **Verification:** [FT, partial].

### 6.5 Do LLMs Really Think Step-by-step in Implicit Reasoning?
- **Source:** Yijiong Yu. arXiv 2411.15862 (v4 Jan 2025). Preprint.
- **Reports:** when prompted, models hardly represent intermediate steps of multi-step arithmetic. When trained for implicit CoT, they do. Both are format-sensitive.
- **Verification:** [ABS].

### 6.6 Interpreting the Latent Structure of Operator Precedence in Language Models
- **Source:** Dharunish Yugeswardeenoo et al. COLM 2025. https://arxiv.org/abs/2510.13908
- **Reports (Llama-3.2-3B-Instruct):**
  - The intermediate value appears as top logit-lens token in 63.6% of correctly answered prompts, mostly layers 16–27, first after MLP blocks.
  - A precedence probe reaches 100%.
- **Caveat:** internal inconsistencies in reported layer numbers. Low weight.
- **Verification:** [FT, partial].

### 6.7 Physics of Language Models Part 2.1 (Ye, Xu, Li, Allen-Zhu 2024) [MEM]
- **Reports:** on synthetic GSM-style problems, probes reveal that models internally compute which parameters are "necessary" before generation, and dependency-graph state.
- **Verification:** [MEM].

### 6.8 On the Biology of a Large Language Model (addition and multi-hop sections)
- **Source:** Jack Lindsey, Joshua Batson, Wes Gurnee, Emmanuel Ameisen et al. (Anthropic), Transformer Circuits, 27 Mar 2025. https://transformer-circuits.pub/2025/attribution-graphs/biology.html
- **Reports (Claude 3.5 Haiku, attribution graphs on cross-layer transcoders):**
  - Addition (36+59) uses parallel paths: a low-precision magnitude path through lookup-table features, and a ones-digit path ("ends in 5"). Interventions confirm both.
  - The model's self-explanation (carry-the-one) does not match its internal process.
  - Dallas to Texas to Austin: a "Texas" intermediate representation is causally swappable (California gives Sacramento), alongside a direct shortcut edge.
- **Relevance:** intermediate-value representation at production scale, with causal validation. It is not open-weights.
- **Verification:** [FT, the relevant sections].

---

## 7. Evidence cards: number representation geometry

### 7.1 Pre-trained Large Language Models Use Fourier Features to Compute Addition
- **Source:** Tianyi Zhou, Deqing Fu, Vatsal Sharan, Robin Jia. NeurIPS 2024. https://arxiv.org/abs/2406.03445
- **Reports:**
  - Hidden states encode numbers with frequency-sparse features.
  - **MLPs use low-frequency (magnitude) components and attention uses high-frequency (mod 2/5/10) components.**
  - Ablating the low-frequency components gives errors in multiples of 10/50/100. Ablating the high-frequency ones gives small (<6) errors.
  - Pretrained accuracy 99.74% vs 94.44% from scratch.
  - Transplanting pretrained embeddings gives 100% accuracy.
- **Ladder:** decodability, localization, causal involvement, partial computational role.
- **Verification:** [ABS+].

### 7.2 Language Models Use Trigonometry to Do Addition
- **Source:** Subhash Kantamneni, Max Tegmark. arXiv 2502.00873 (Feb 2025). ICLR 2025 listing seen in search results (iclr.cc/virtual/2025/32780). Venue type (main or workshop) not confirmed.
- **Reports:**
  - Three mid-size LLMs (GPT-J, Pythia-6.9B, Llama3.1-8B [MEM]) represent numbers on a **generalized helix** (a linear component plus periodic components, T = 2, 5, 10, 100).
  - A "**Clock**" algorithm manipulates the helices to compute a+b, validated by causal interventions on MLPs, heads and neurons.
- **Verification:** [ABS]. Model names from memory.

### 7.3 Language Models Encode Numbers Using Digit Representations in Base 10
- **Source:** Amit Arnold Levy, Mor Geva. NAACL 2025 (short). https://aclanthology.org/2025.naacl-short.33
- **Reports:**
  - About 80% of Llama-3-8B errors on 7-operand addition involve a single digit.
  - Circular per-digit probes decode all digits 91% (Llama 3 8B) / 92% (Mistral 7B). Other bases mostly score below 20%. Whole-value decoding is below 1%.
  - Digit edits produce exact single-digit changes in 10–15% of cases, plus 47–50% near-hits.
- **Verification:** [ABS+].

### 7.4 Arithmetic Without Algorithms: Language Models Solve Math With a Bag of Heuristics
- **Source:** Yaniv Nikankin, Anja Reusch, Aaron Mueller, Yonatan Belinkov. arXiv 2410.21272 (v2 May 2025). ICLR 2025 [MEM].
- **Reports:** a sparse circuit explains arithmetic. Neurons implement simple pattern heuristics (e.g. operand-range detectors), and their unordered combination accounts for most accuracy. This appears early in training.
- **Relevance:** representation (Fourier/helix) can be clean while computation is a heuristic ensemble. This sharpens the represented-vs-computed issue.
- **Verification:** [ABS].

### 7.5 Language Models Learn Universal Representations of Numbers and Here's Why You Should Care
- **Source:** Michal Štefánik et al. ACL 2026 (Long), pp. 30663–30681. arXiv 2510.26285.
- **Models:** OLMo 2, Llama 3, Phi 4 (about 1B–15B).
- **Reports:**
  - The top 63 Fourier frequencies of number tokens agree perfectly (IoU) across all models compared.
  - A sinusoidal "param-sin" probe reaches above 80–90% accuracy in most settings.
  - Probes trained on math templates fail on natural language, while the reverse transfer works.
  - Steering toward the sinusoidal pattern fixes up to 30% of multiplication and 42% of division errors.
- **Ladder:** decodability, causal involvement (steering repairs errors), generalization (universality).
- **Verification:** [FT, partial].

### 7.6 Convergent Evolution: How Different Language Models Learn Similar Number Representations
- **Source:** Deqing Fu, Tianyi Zhou, Vatsal Sharan, Robin Jia, Mikhail Belkin. arXiv 2604.20817 (Apr 2026). Preprint.
- **Reports:**
  - **Spectral convergence** (Fourier spikes at T = 2, 5, 10) appears in every model, *and in raw number-token frequencies*.
  - **Geometric convergence** (linearly separable mod-T classes) appears only sometimes. Transformer κ ≈ 85, Gated DeltaNet κ ≈ 78, LSTM at chance despite strong spikes.
  - The authors prove that Fourier sparsity is necessary but not sufficient for mod-T separability.
  - Data co-occurrence is required.
  - Single-token 3-digit addition does not converge across optimizers. Multi-token 9-digit addition does.
- **My interpretation:** directly challenges reading Fourier spectra as evidence of computation. It is a sober counterweight to the universality claims.
- **Verification:** [FT, partial].

### 7.7 When Models Manipulate Manifolds: The Geometry of a Counting Task
- **Source:** Wes Gurnee, Emmanuel Ameisen, Isaac Kauvar, Julius Tarng, Adam Pearce, Chris Olah, Joshua Batson (Anthropic). Transformer Circuits, 21 Oct 2025. https://transformer-circuits.pub/2025/linebreaks/index.html
- **Reports (Claude 3.5 Haiku):**
  - Line character count is a **1-D curved manifold in about 6 dimensions**, tiled by about 10 place-cell-like features, with rippling.
  - Boundary heads rotate the count manifold via QK to compare it with line width.
  - The break decision is roughly linearly separable (AUC 0.91).
  - Ablation and on-manifold substitution change newline prediction. "Visual illusions" (inserting "@@") disrupt counting.
- **Ladder:** one of the few full rungs 1–4 accounts of a *running counter*, i.e. a state variable updated token by token.
- **Verification:** [FT, summary-level].

### 7.8 Geometry of Ordinal Representations in Language Models
- **Source:** Saksham Bassi, Sharvi Tomar. arXiv 2607.04167 (Jul 2026). Preprint.
- **Reports (Gemma-2-2B/9B, Qwen3-4B; bracket depth, indentation, table position, numeric magnitude):**
  - Clean 1-D manifolds with place-cell tiling appear **only when the variable is locally computable from token identity**.
  - Variables that need integration across positions produce higher-dimensional or incoherent codes.
  - Architecture-dependent twisting.
  - Manifold ablation hurts probe accuracy more than random ablation.
- **Relevance:** suggests that *accumulated* state (integration over positions) is represented less cleanly than local state. This is a direct RQ1 lead.
- **Verification:** [ABS].

### 7.9 Other number papers [MEM]
- Heinzerling & Inui 2024, "Monotonic Representation of Numeric Attributes in Language Models" (ACL 2024).
- Zhu et al. 2025, "Language Models Encode the Value of Numbers Linearly" (COLING 2025).
- Gurnee & Tegmark 2024, "Language Models Represent Space and Time" (ICLR 2024).
- Nanda et al. 2023, "Progress measures for grokking" (ICLR 2023): Fourier/clock modular addition.
- **Verification:** [MEM].

---

## 8. Evidence cards: represented vs used (dissociations)

### 8.1 Represented Is Not Computed: A Causal Test of Candidate Algorithmic Intermediates in a Transformer (KEY)
- **Source:** Ishita Darade, Sushrut Thorat. arXiv 2605.22488 (May 2026). Preprint.
- **Model/task:**
  - A 10-layer, width-384, 12-head transformer trained from scratch on 3 seeds, plus a 5-layer companion.
  - Base-digit extraction: given N, B, D, output the coefficient of B^D. Closed form ⌊N/B^D⌋ mod B.
- **Reports:**
  - 99.83% held-out exact accuracy.
  - Probes (5-fold R²): B^D 1.00, N/B^D and ⌊N/B^D⌋ 0.96, ⌊N/B^D⌋ mod B 0.94.
  - **Initialization baselines were already substantially decodable.**
  - Patching the D-route with a donor differing only in D gives 99.84% donor-exact. Donors differing only in N or only in B give 100% source-exact. So the D-route carries D-selective information, not the intermediates.
  - The sparse circuit (93.40% accuracy) has separate N, B and D routes converging late. 17/18 relations are shared across seeds (94.44% IoU).
- **Authors' interpretation:** the intermediates are "representationally plausible" but are not the causal intermediates on the identified route. Probes should generate hypotheses, not confirm them.
- **Limitations (authors):** 3 networks. Output streams not decomposed, so nonlinear integration at the output is not excluded. The circuit is sufficient, not unique.
- **My interpretation:**
  - The strongest clean demonstration that high R² can coexist with non-use.
  - The "random-init already decodable" observation is a crucial control many papers skip.
  - It is a toy model, so whether the dissociation is common in pretrained LLMs is unknown.
- **Verification:** [FT].

### 8.2 Other dissociation evidence (cross-references)
- Balogh & Jelasity 2026 (5.5): board probes are weakly causal.
- Aswal et al. 2026 (10.3): latent-reasoning patterns appear in controls.
- Wu, Geiger & Millière 2025 (6.2): the reverse case, a causal mechanism with poor decodability.
- Feng, Russell & Steinhardt 2025 (3.5): the state is faithful and the output unfaithful.
- Chen et al. 2026 (6.3): available ≠ usable.
- Ravulapalli & Chadha 2026 (3.8): limits of error-decodability arguments.
- Nikankin et al. (7.4): clean representation with heuristic computation.
- Jin & Rinard (6.1): a semantic-intervention control for probes.

**Synthesis:** there are at least four distinct dissociation types. RC should name them explicitly.
- (a) Decodable but causally inert (Darade; Balogh).
- (b) Causally used but not linearly decodable: pointer or nonlinear codes (Wu et al.).
- (c) Decodable and correct, but output ignores it or is overridden (Feng et al. 2025; Chen "Overprocessed"; Pereira "decay").
- (d) Decodable due to input statistics or architecture, not learning (Darade init baseline; Fu et al. spectra in raw frequencies).

---

## 9. Evidence cards: persistence and decay over long update sequences

- **Tang et al. 2026 (4.4):** the REMOVE tag at the box token decays roughly linearly with the number of operations. Object-token tags are stable. *Mechanistic and quantitative in the paper (curve not extracted here).*
- **Pereira & Zuidema 2026 (5.7):** the world-model representation decays during CoT planning in 27–32B LRMs. Re-injection helps. *Mechanistic, numbers not extracted.*
- **Kniazev & Fijalkow 2026 (5.6):** the Sudoku substructure representation **persists** (AUC ≈ 1.0) across the solving trace. A drop in exact match came from a decision-threshold shift. *This warns that "decay" findings need threshold-free metrics.*
- **Gur-Arieh et al. 2026 (3.4):** positional retrieval degrades for middle positions as entity count grows. *A capacity-type decay.*
- **Chen et al. 2026 (6.3):** state is lost after being ready, within depth (Overprocessed). Steps and depth sharply reduce Resolved.
- **Kudo et al. (6.4):** recency reliance on the latest intermediate result during CoT.
- **The Topological Trouble With Transformers** (Mozer, Siddiqui, Liu; arXiv 2604.17121, v5 Sep 2026; position paper) [ABS]: argues each new input pushes state deeper into the layer stack until depth is exhausted. Recurrence is needed. *This gives a theoretical reason for decay. Relevant for predictions about where (layer-wise) maintained state should live as the number of updates grows.*
- **Merrill et al.** ("The Illusion of State in State-Space Models", ICML 2024 [MEM]) and the circuit-complexity line: fixed-depth transformers cannot compose arbitrary permutations (an NC¹-complete problem) without CoT. *This is the theoretical ceiling against which representational decay should be read.*
- **Behavioural-only:**
  - WMF-AM (Hou et al. 2026, arXiv 2603.27343): cumulative-update accuracy collapses with K. K_crit ranges from 1.3 (qwen2.5:3b) to 55.3 (Claude Sonnet 4). CoT lifts 20/28 models to ≥0.90. Direct-assignment updates are much easier (0.92) than arithmetic ones (0.20–0.72).
  - Binding Drift (Suresh Babu & Indukuri 2026, arXiv 2607.18316): the per-step wrong-entity rate rises from about 8% to 28% by step 3 in agent workflows.
  - Scaling Laws for State Dynamics (4.7).
  - "The Illusion of Diminishing Returns" (arXiv 2509.09677; title seen in search only) on long-horizon execution and self-conditioning.
  - "Language models fail at extended rule following" (arXiv 2605.02028; title seen in search only).

**Assessment:** decay is documented in a handful of mechanistic papers (Tang, Pereira) and many behavioural ones. No paper measures, in a pretrained LLM, a **dose-response curve of representation quality vs number of updates** with threshold-free metrics, causal checks at each depth, and an error link. That is a genuine gap.

---

## 10. Evidence cards: latent and continuous reasoning tokens

### 10.1 Coconut: Training LLMs to Reason in a Continuous Latent Space (Hao et al., arXiv 2412.06769, Dec 2024) [MEM]
- **Reports:** feed the last hidden state back as the next input embedding. This helps on ProsQA/ProntoQA-style search tasks, and the authors observe BFS-like latent frontiers.
- **Verification:** [MEM].

### 10.2 Reasoning by Superposition: A Theoretical Perspective on Chain of Continuous Thought
- **Source:** Hanlin Zhu, Shibo Hao, Zhiting Hu, Jiantao Jiao, Stuart Russell, Yuandong Tian. NeurIPS 2025. https://arxiv.org/abs/2505.12514
- **Reports:**
  - A 2-layer transformer with D continuous thoughts (D = graph diameter) solves graph reachability, while the best known discrete construction needs O(n²) steps.
  - The thoughts are superpositions of frontiers, i.e. parallel BFS.
  - Training recovers this construction without supervision.
- **Verification:** [ABS].

### 10.3 Observable Patterns Are Not Explanations: A Causal-Geometric Analysis of Latent Reasoning Models
- **Source:** Darpan Aswal, Thomas Palmeira Ferraz, Yongxin Zhou, Maxime Peyrard. arXiv 2606.12689 (Jun 2026). Preprint.
- **Reports:**
  - In Coconut and CODI vs control models without recurrence or curriculum, BFS-like frontiers and decodable arithmetic also appear in the controls and do not always affect behaviour.
  - Use of latent thoughts is **graded** and tracks causal effect, concentrated in low-rank directions.
- **Authors' interpretation:** latent thoughts are "hidden computation, not hidden explanation". Matched controls and causal tests are required.
- **Verification:** [ABS].

### 10.4 The Illusion of Superposition? A Principled Analysis of Latent Thinking in Language Models
- **Source:** Michael Rizvi-Martel, Guillaume Rabusseau, Marius Mosbach. arXiv 2604.06374 (v2 Aug 2026). An ICLR 2026 listing titled "The Illusion of Superposition in Latent CoT via Soft Thinking" appeared in search results and may be a related or earlier version (unconfirmed).
- **Reports:**
  - Superposition appears only in **from-scratch** latent models.
  - In training-free (soft thinking) and fine-tuned regimes it collapses or goes unused, and shortcuts dominate.
  - Attributed to natural-language pretraining biasing models toward committing to one token in late layers, and to capacity.
- **Verification:** [ABS].

### 10.5 Do Latent Tokens Think? A Causal and Adversarial Analysis of Chain-of-Continuous-Thought
- **Source:** Yuyi Zhang, Boyu Tang, Tianjie Ju, Sufeng Duan, Gongshen Liu. arXiv 2512.21711 (Dec 2025). Preprint.
- **Reports:** Coconut tokens are insensitive to steering (unlike CoT tokens) and exploit dataset artifacts on MMLU/HotpotQA. The authors call it "pseudo-reasoning".
- **Verification:** [ABS].

### 10.6 Interpreting Latent CoT Reasoning as Dynamical Systems
- **Source:** Sabari Iyyappan Duraipandian et al. arXiv 2607.09698 (Jun 2026). Preprint.
- **Reports:** CODI behaves as a stable attractor and Coconut as an unstable expanding system. SIM-CoT tightens both.
- **Verification:** [ABS]. Low weight.

**Assessment:** whether latent tokens carry reasoning state is **contested**. Theory and from-scratch models say yes (superposition). Fine-tuned pretrained models with matched controls say "partly and graded, often shortcut". For RC, latent reasoning is a tempting but methodologically treacherous target. Explicit-CoT LRMs (Pereira & Zuidema) may be the better substrate.

---

## 11. Cross-model universality of state representations

| Claim | Evidence | Strength |
|---|---|---|
| Number token codes are near-universal (sinusoidal) | Štefánik et al. ACL 2026 (OLMo2, Llama3, Phi4, IoU of top-63 frequencies); Fu et al. 2026 (all models incl. SSMs show spectra) | Strong for spectra. **But** Fu shows spectra also appear in raw token frequencies, and geometric usability is not universal (LSTM fails) |
| Board-state codes align across architectures | Yuan & Søgaard 2025 (7 architectures, up to 93.1% alignment); MetaOthello (rotation between isomorphic games) | Moderate. Small models trained on a single game |
| Binding-ID mechanism is general | Feng & Steinhardt (Pythia, LLaMA); Dai et al. 2024 (5 models); Gur-Arieh (9 models, 10 tasks); Dai 2026 (Llama3, Qwen3) | Moderate–strong for existence. **Implementation differs by family** (Oh & Demberg: Q/K in Gemma vs K in Llama) |
| Circuit universality across seeds | Darade & Thorat: 94.44% IoU of retained relations across 3 seeds | Toy only |
| Same mechanism across fine-tunes | Prakash et al. 2024 | Moderate |
| State-update mechanism universality | Tang (Gemma-2-2B, CodeLlama-13B, Llama-70B; mechanistic mostly on one) and Oh & Demberg (2 families) converge on query-time resolution | **Weak–moderate. Underexplored** |

**My interpretation:** "universality" is well supported for *static codes* (what a number or square looks like) and weakly supported for *dynamic mechanisms* (how state changes are handled). Oh & Demberg's family-specific Q/K vs K finding suggests the functional role converges while the implementation varies. That is a testable universality claim at the level of causal abstraction rather than raw geometry.

---

## 12. Classification of central questions

| # | Question | Status | Evidence | Confidence |
|---|---|---|---|---|
| Q-A | Is task-relevant state (board, binding, values) linearly decodable from LLM residual streams? | **Well established** | Othello/chess/Sudoku/Hanoi; binding papers; Kudo; Štefánik; Chen | High |
| Q-B | Does decodability imply the model uses that information? | **Well established that it does not necessarily**; how often it fails in pretrained LLMs is **poorly understood** | Darade; Balogh; Aswal; Fu; Hewitt & Liang; Elazar | High on the principle, low on the base rate |
| Q-C | How are entity–attribute bindings represented and retrieved (short contexts, ≤ ~5 entities)? | **Partially understood → well characterized on templates** | Feng & Steinhardt; Dai ×2; Gur-Arieh; Prakash ×2 | Medium-high on templates, low on naturalistic text |
| Q-D | How are state *updates* (move/remove/swap) represented? | **Actively investigated** | Tang; Oh & Demberg (both 2026); Li, Guo & Andreas (symbolic) | Medium. Two convergent papers on box tasks |
| Q-E | Do pretrained LLMs maintain an incrementally updated state, or reconstruct it at query time? | **Contested** | Tang and Oh & Demberg say reconstruct at query time; Li/Guo/Andreas (trained), Sudoku and Hanoi small models say incremental; Hanoi LRMs say encode then lose | Medium-low. Depends on regime and task |
| Q-F | How do state representations persist or decay over many updates / long CoT? | **Poorly understood** (few mechanistic studies) | Tang (linear tag decay); Pereira & Zuidema (decay in CoT); Kniazev (persistence); behavioural WMF-AM etc. | Low |
| Q-G | Is decay a cause of errors (vs a correlate)? | **Not adequately addressed** | Only rescue injections (Pereira; Chen; Tang's partial fix) | Low |
| Q-H | Number representation geometry (Fourier/helix/digit-circular) | **Partially understood; contested in details** | Zhou; Kantamneni; Levy & Geva; Štefánik; Fu | Medium |
| Q-I | Are number representations the substrate of arithmetic computation? | **Contested** | Kantamneni (Clock) vs Nikankin (heuristics) vs Lindsey et al. (parallel lookup paths) | Medium-low |
| Q-J | Are state representations universal across models? | **Partially understood** (static codes yes; dynamic mechanisms unclear) | Section 11 | Medium for codes, low for mechanisms |
| Q-K | Do continuous latent thoughts carry reasoning state (superposition)? | **Contested** | Zhu (theory); Rizvi-Martel; Aswal; Zhang | Medium-low |
| Q-L | How is program execution state represented in code LLMs? | **Actively investigated** | Jin & Rinard; Wu et al.; Chen et al. | Medium-low |
| Q-M | What determines value-coded vs pointer-coded state? | **Not adequately addressed** | Wu et al. (pointer, poor decodability); Prakash lookback; Oh & Demberg dereferencer vs Kudo/Štefánik (value-coded) | Low |
| Q-N | How does integrated (accumulated) state differ from locally computable state? | **Poorly understood** | Bassi & Tomar (incoherent for integrated variables); Gurnee et al. counting (a clean running counter) | Low |

---

## 13. Disagreements and their likely sources

1. **Incremental tracking vs query-time reconstruction.** Tang 2026 and Oh & Demberg 2026 vs Li, Guo & Andreas 2025, Kniazev 2026 and Pereira's small models.
   - *Likely sources:* **training regime** (0-shot pretrained vs trained on the task), **task format** (natural-language narrative with an explicit query at the end vs symbolic traces where every step requires output), **design** (the probe target is world state vs query-relevant state).
   - Pereira's LRMs show state encoded at prompt end, which looks incremental over the prompt. This differs from Tang, possibly because Hanoi's state is fully specified up front (no updates in the prompt).
   - *Resolution:* the same model and the same updates, varying only whether a query is expected after each update (an online query vs a final query).

2. **Do board probes reflect used state?**
   - Karvonen and Li/Nanda say interventions work. Balogh & Jelasity say probes are weakly causal and the models are unsound.
   - *Sources:* **measurement**. Additive probe-direction interventions on typical boards vs adversarially chosen legal sequences, and legal-move rate vs soundness under worst case. Also **data scale**.
   - Both can be true: the probe direction is *sufficient* to steer in-distribution while the model also relies on heuristics that adversaries exploit.

3. **Number codes: value helix vs per-digit circles vs universal sinusoids vs "spectra are just frequency statistics".**
   - *Sources:* **definitions and probes** (a helix fit vs circular digit probes vs param-sin), **models** (GPT-J/Pythia/Llama vs Llama3/Mistral vs OLMo2/Phi4), **token context** (bare numbers vs in arithmetic vs natural language), and **tokenization** (single-token 0–999 vs multi-token).
   - These are probably compatible: periodic components at T = 10, 100 are what per-digit circles look like in a helix basis. Fu et al. show spectral evidence alone is insufficient.
   - Štefánik's finding that template-trained probes fail on natural language suggests many earlier results are context-specific.

4. **Representation vs algorithm in arithmetic.** Kantamneni (Clock), Nikankin (bag of heuristics), Lindsey et al. (parallel magnitude and ones-digit paths, lookup-table features).
   - *Sources:* **granularity and method** (helix fits vs neuron classification vs transcoder features) and **models**.
   - Possibly compatible ("heuristic neurons that read helix features"), but no paper reconciles them.

5. **Latent-thought superposition.** Zhu et al. and Coconut (yes) vs Rizvi-Martel and Zhang (collapses or unused) vs Aswal (patterns also appear in controls).
   - *Sources:* **regime** (from-scratch vs fine-tuned pretrained), **controls** (Aswal adds matched controls), **tasks**.

6. **Is CoT state faithful?** Kudo et al. (faithful, computed during CoT) vs Lindsey et al. (self-explanation mismatch) vs Pereira (state decays in CoT).
   - *Sources:* different notions. "Values written in CoT are computed there" is not the same as "verbal explanations match the mechanism" or "global state is maintained through CoT".

---

## 14. Open problems (with what would resolve them)

### OP1. A dose-response curve of state representation quality vs number of updates in pretrained LLMs, linked causally to errors
- **Why it matters:** this is the RQ1 to RQ3 bridge. Errors on long state-tracking tasks may come from (i) never forming the update, (ii) formation followed by decay, or (iii) correct state with faulty readout.
- **What would resolve it:**
  - For K = 1…N updates, measure per-variable representation quality with threshold-free metrics (AUC, rank, mutual information) and with causal metrics (interchange accuracy) at the update token, at intermediate tokens and at the query.
  - Partition errors into (i), (ii) and (iii) per item.
- **Meaningful contribution:** showing that the type of error is predictable from internal state before the answer, and that it differs by operation type (put/remove/swap/arithmetic).
- **Alternatives to rule out:**
  - Probe distribution shift with context length.
  - Positional confounds (the RoPE distance).
  - Reconstruction at query time, which makes "maintained state" undefined. Tang's result means the target must be chosen carefully: query-relevant state at the query vs world state at each token.
- **Genuine gap?** Yes. Tang and Pereira touch it, but no paper does the full partition with causal tests across K.

### OP2. When do LLMs maintain state vs reconstruct it lazily?
- **Why it matters:** this determines what "representation of computational state" even means for RQ1.
- **What would resolve it:** within-model manipulation of the expectation of intermediate queries (online vs offline), of the task format (narrative vs code vs symbolic), and of CoT vs no CoT. Then test whether a world-state probe at update tokens becomes causally used.
- **Contribution:** a regime map.
- **Alternatives:** query-position effects, prompt-format confounds.
- **Genuine gap?** Yes.

### OP3. Represented-vs-used base rates in pretrained LLMs
- **Why it matters:** much of the "LLMs represent X" literature may be type (a) or (d) dissociation.
- **What would resolve it:**
  - Systematically pair every probe with (1) a random-init or shuffled-weights baseline, (2) control tasks, (3) interchange interventions and (4) Jin & Rinard-style semantic redefinition.
  - Report the fraction of decodable intermediates that are causally used, across tasks and models.
- **Contribution:** a validated protocol and base-rate estimates.
- **Genuine gap?** Yes for pretrained LLMs. Darade & Thorat is a toy-model existence proof.

### OP4. Representation maintenance in explicit long CoT (reasoning models)
- **Why it matters:** reasoning models are where RC's tier plan lands. Pereira & Zuidema suggest a maintain-then-lose failure that is partially recoverable.
- **What would resolve it:**
  - Replicate on other state-heavy tasks and other open LRMs (Qwen3 family, R1-distills, GPT-OSS, which have transcoders).
  - Distinguish decay of information from decay of readout alignment (probe retraining per position vs frozen probes, AUC vs exact match).
  - Rescue with correct vs mismatched state vectors.
- **Contribution:** a causal account of where in the CoT state is lost and whether written-out tokens refresh it (Kudo's recency finding suggests re-reading the latest intermediate value).
- **Genuine gap?** Yes. There is only one preprint, and its numbers are unverified here.

### OP5. Value-coded vs pointer-coded state
- **Why it matters:** probing for values misses pointer-coded state (Wu et al.: 8.9% full-state probe despite a perfect mechanism). RQ1 needs a taxonomy.
- **What would resolve it:** tasks where the same information can be stored as a value or as a reference (variable chains vs explicit values), with both value probes and address interventions (lookback/dereferencer analyses), in pretrained LLMs.
- **Genuine gap?** Mostly. The pieces exist across papers but have not been unified.

### OP6. Integrated vs locally computable state geometry
- **Why it matters:** Bassi & Tomar find clean manifolds only for locally computable variables. Gurnee et al. find a clean running counter. Which properties make accumulated state clean or messy?
- **What would resolve it:** running counters with varying increment rules (constant, data-dependent, with resets) and a geometric analysis across layers and positions.
- **Genuine gap?** Partially. There are few publications rather than a known hard barrier.

### OP7. Universality of dynamic state mechanisms at the causal-abstraction level
- **Why it matters:** static-code universality is well covered. Dynamic mechanisms differ in implementation across families (Oh & Demberg).
- **What would resolve it:** the same causal model (e.g. retrieval-conditioned rebinding, a REMOVE tag) tested by interchange interventions across 4–6 families and scales, reporting IIA per family.
- **Contribution:** a claim of the form "function universal, implementation family-specific", or its refutation.
- **Genuine gap?** Yes, though partly just a lack of publications.

### OP8. Training dynamics of state representations
- **Why it matters:** links to RC's interest in how abilities form.
- **What would resolve it:** on Pythia/OLMo checkpoints, track the emergence of binding-ID and update mechanisms (positional → lexical → reflexive, per Gur-Arieh), and of decay rates, against behavioural entity tracking (Drożdż & Heilbron give naturalistic stimuli; Ravulapalli & Chadha give a precedent for checkpoint analysis).
- **Genuine gap?** Partially. Wu et al. do this in a toy model, but there is little for pretrained LLMs on dynamic state.

### OP9. Does strengthening a state representation improve reliability? (RQ4 preview)
- **Evidence so far:**
  - Štefánik: sinusoidal steering fixes up to 30–42% of multiplication/division errors.
  - Pereira: re-injection helps.
  - Chen: re-injection rescues 47.8% of Overprocessed samples.
  - Tang: partial null-space fix.
  - Karvonen: board-edit interventions.
- **Gap:** no controlled comparison against matched random or mismatched injections across tasks, and no non-oracle method (the injected state usually comes from a privileged prompt-time position).

---

## 15. Benchmarks, tasks and models used in this literature

**Synthetic tasks:**
- Kim & Schuster boxes (PUT/REMOVE/MOVE), used by Tang, Prakash and Dai. The Swap variant is from Oh & Demberg.
- CausalToM (Prakash et al. 2025).
- Feng & Steinhardt binding tasks (CAPITALS, PARALLEL, FRUITS, SHAPES, ONEHOP).
- Gur-Arieh's 10 binding tasks.
- Dai's relation datasets and CBR narratives.
- Permutation composition / S5 (Li, Guo & Andreas).
- DFA sequences.
- Variable-chain programs (Wu et al.; variablescope.org).
- Karel (Jin & Rinard).
- Code families of Chen et al. 2026, plus CRUXEval-O.
- Multi-step arithmetic levels (Kudo et al.).
- WMF-AM cumulative updates.
- Base-digit extraction (Darade & Thorat).
- Line-break counting (Gurnee et al.).
- Ordinal tasks (bracket depth, indentation).

**Games and world models:** Othello / MetaOthello; chess (Lichess; Karvonen; Balogh & Jelasity; Chess-World-Model 10M-game benchmark, arXiv 2605.30100, title only, not fetched); Sudoku (sudoku-3m); Tower of Hanoi (flat-to-flat).

**Naturalistic:** Drożdż & Heilbron narratives; Feng et al. PARA stories.

**Open models commonly used:** Pythia (with checkpoints), Llama-2/3/3.1/3.2, Gemma-2 (2B, 9B), Gemma-3-12B, Qwen1.5/2.5/3, CodeLlama-13B, Mistral-7B, OLMo 2 (with checkpoints), Phi-4, Qwen3.6-27B, DeepSeek-R1-Distill-Qwen-32B, GPT-J.

**Public SAEs / transcoders (relevant open models):**
- From circuit-tracer README [FT]:
  - Gemma-2-2B: Gemma Scope transcoders and CLTs.
  - Llama-3.2-1B: PLTs and CLTs.
  - Qwen3 0.6B, 1.7B, 4B, 8B and 14B: PLTs.
  - GPT-OSS-20B: CLT.
  - Gemma-3 270M–27B, PT and IT: Gemma Scope 2 transcoders.
  - Llama-3.1-8B-Instruct: TopK PLTs, facebook/crv-8b-instruct-transcoders.
- From memory, verify before use [MEM]:
  - Gemma Scope SAEs for Gemma-2 2B/9B/27B.
  - Llama Scope SAEs for Llama-3.1-8B.
  - EleutherAI SAEs for Llama-3-8B and Pythia.
  - Goodfire SAEs for Llama-3.3-70B and DeepSeek-R1.
- **Implication:** Gemma-2-2B (used by Tang), Gemma-3-12B (used by Oh & Demberg), Qwen3-8B/14B (Dai 2026 used Qwen3-8B) and Llama-3.1-8B (used by Oh & Demberg and Levy & Geva) are the best-supported substrates where prior mechanistic results and public dictionaries overlap.

---

## 16. Candidate experiment designs suggested by the literature (ideas only, not proposals to run)

1. **Update-depth dose-response with a three-way error partition** (OP1).
   - Boxes with K ∈ {1…16} mixed operations, on Gemma-2-2B / Gemma-3-12B / Qwen3-8B / Llama-3.1-8B.
   - Measure per-K: local probe AUC (Tang-style), binding-subspace quality (Dai CBR or Feng Hessian subspace), interchange accuracy of the Oh & Demberg / Tang circuits, and REMOVE-tag strength.
   - Partition errors into never-formed / formed-then-decayed / readout failure.
   - Controls: random-init baselines, position-matched filler, frozen vs retrained probes.
2. **Online vs final query manipulation** (OP2): identical update sequences, with or without intermediate queries, testing whether incremental world-state representations appear when queries are expected.
3. **Represented-vs-used audit** (OP3): apply the Darade & Thorat protocol (probe, then route patching, then donor-differs-in-one-variable tests, plus an init baseline) to pretrained-LLM intermediate values in multi-step arithmetic (Kudo tasks) and code (Chen tasks).
4. **CoT maintenance in LRMs** (OP4):
   - Replicate the Pereira & Zuidema decay on a second state task (e.g. box tracking in CoT, or WMF-AM-style accumulation) in a Qwen3 reasoning model with transcoders.
   - Rescue tests with correct vs shuffled vs other-item state vectors.
   - Check whether CoT tokens that restate state "refresh" it (link to Kudo's recency).
5. **Value vs pointer** (OP5): variable-chain prompts in pretrained code LLMs, with value probes vs lookback/dereferencer interventions.
6. **Cross-family causal-abstraction universality** (OP7): fixed high-level causal models (rebinding; suppression tag) with IIA reported per family and scale.
7. **Checkpoint emergence** (OP8): OLMo 2 / Pythia checkpoints on naturalistic entity tracking plus box tasks, tracking the positional → lexical → reflexive mechanism mix.

---

## 17. Items not verified, and leads for follow-up

- **Search budget:** the shared web-search budget ran out. I could not run planned searches on:
  - "Probing for Arithmetic Errors in Language Models" (Sun et al. 2025).
  - Systematic "decodable but unused" 2026 papers.
  - Binding in VLMs (e.g. Saravanan et al.).
  - Simplex / belief-state follow-ups.
  - Coconut's venue.
  - Additional 2026 work on code-execution state (e.g. CoRE benchmark, arXiv 2604.25399; "What I cannot execute, I do not understand", arXiv 2503.05703; titles seen only).
  - "Failure by Interference" (arXiv 2507.00322; parentheses errors from faulty mechanisms overshadowing sound ones; title seen only, highly relevant to RQ3).
  - "Bucketing the Good Apples" (arXiv 2605.02234; causal abstraction diagnostics; title seen only).
  - "Long-Horizon State Tracking… MD5" (arXiv 2609.00012; title only).
  - "Entity Binding Failures in Tool-Augmented Agents / Speech LLM Reasoning" (arXiv 2606.30531, 2606.04474; titles only).
- **Must read in full before relying on:**
  - Pereira & Zuidema 2026 (numbers missing).
  - Tang et al. 2026, second half (decay curve figure).
  - MetaOthello (numbers from an AI overview).
  - Gur-Arieh et al. (model list, details).
  - Prakash et al. 2025 (models).
- **Venue checks:**
  - Kantamneni & Tegmark (main track or workshop).
  - Oh & Demberg (EMNLP 2026 main, inferred from an Anthology URL in search results, not opened).
  - MetaOthello (PMLR v306).
  - Jin & Rinard, Prakash 2024, Feng & Steinhardt, Nikankin (venues from memory).

---

## 18. Source link index (primary pages consulted)

- Darade & Thorat 2026: https://arxiv.org/abs/2605.22488
- Tang et al. 2026: https://arxiv.org/abs/2605.30233 | code https://github.com/PootieT/entity-tracking-mi
- Oh & Demberg 2026: https://arxiv.org/abs/2606.08644 | code https://github.com/sori424/dynamicET
- Feng & Steinhardt: https://arxiv.org/abs/2310.17191
- Dai et al. 2024: https://arxiv.org/abs/2409.05448
- Dai et al. ACL 2026: https://aclanthology.org/2026.acl-long.2194.pdf
- Gur-Arieh et al.: https://arxiv.org/abs/2510.06182
- Feng, Russell & Steinhardt: https://arxiv.org/abs/2406.19501
- Prakash et al. 2025: https://arxiv.org/abs/2505.14685 | https://belief.baulab.info/
- Prakash et al. 2024: https://arxiv.org/abs/2402.14811
- Wong et al.: https://arxiv.org/abs/2601.03914
- Ravulapalli & Chadha: https://arxiv.org/abs/2609.31401
- Li, Guo & Andreas: https://arxiv.org/abs/2503.02854
- Li et al. (scaling laws state dynamics): https://arxiv.org/abs/2505.14892
- Drożdż & Heilbron: https://arxiv.org/abs/2608.18083
- Kim, Schuster & Toshniwal: https://arxiv.org/abs/2405.21068
- Karvonen: https://arxiv.org/abs/2403.15498 | https://github.com/adamkarvonen/chess_llm_interpretability
- Yuan & Søgaard: https://arxiv.org/abs/2503.04421
- MetaOthello: https://arxiv.org/abs/2602.23164
- Balogh & Jelasity: https://arxiv.org/abs/2602.05903
- Kniazev & Fijalkow: https://arxiv.org/abs/2605.18847
- Pereira & Zuidema: https://arxiv.org/abs/2608.07077
- Shai et al.: https://arxiv.org/abs/2405.15943
- Nanda et al. 2023: https://arxiv.org/abs/2309.00941
- Jin & Rinard: https://arxiv.org/abs/2305.11169
- Wu, Geiger & Millière: https://arxiv.org/abs/2505.20896
- Chen et al. (Brewing): https://arxiv.org/abs/2606.17648
- Kudo et al.: https://arxiv.org/abs/2412.01113
- Yu: https://arxiv.org/abs/2411.15862
- Yugeswardeenoo et al.: https://arxiv.org/abs/2510.13908
- Lindsey et al. (Biology): https://transformer-circuits.pub/2025/attribution-graphs/biology.html
- Gurnee et al. (Manifolds): https://transformer-circuits.pub/2025/linebreaks/index.html
- Zhou et al.: https://arxiv.org/abs/2406.03445
- Kantamneni & Tegmark: https://arxiv.org/abs/2502.00873
- Levy & Geva: https://aclanthology.org/2025.naacl-short.33
- Nikankin et al.: https://arxiv.org/abs/2410.21272
- Štefánik et al.: https://aclanthology.org/2026.acl-long.1415.pdf
- Fu et al.: https://arxiv.org/abs/2604.20817
- Bassi & Tomar: https://arxiv.org/abs/2607.04167
- Mozer et al.: https://arxiv.org/abs/2604.17121
- WMF-AM: https://arxiv.org/abs/2603.27343
- Binding Drift: https://arxiv.org/abs/2607.18316
- Zhu et al. (superposition): https://arxiv.org/abs/2505.12514
- Rizvi-Martel et al.: https://arxiv.org/abs/2604.06374
- Aswal et al.: https://arxiv.org/abs/2606.12689
- Zhang et al. (Coconut): https://arxiv.org/abs/2512.21711
- Duraipandian et al.: https://arxiv.org/abs/2607.09698
- circuit-tracer (transcoder list): https://github.com/safety-research/circuit-tracer
