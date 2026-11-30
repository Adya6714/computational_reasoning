# E. Benchmarks and Tasks for RC (Reasoning Computation)

- Prepared: 2026-11-19, research agent (literature-scout skill invoked; evidence standards followed)
- Scope: procedurally generated / dynamic reasoning benchmarks; contamination-resistant live benchmarks; benchmarks with intermediate-state labels; contamination detection
- Status of everything here: **information for the PI, not a decision**. No benchmark is frozen, no experiment proposed as done, no compute spent, no repo touched.
- Caveat: I could not read the project doc `RC_Research_Programme_Handoff_for_Claude.md` (no Projects tool here). RQ1-RQ4 are taken from the task brief:
  - RQ1 representation of computational state
  - RQ2 how computation is performed
  - RQ3 error persistence / recovery
  - RQ4 causal improvement of reliability

## 0. Verification legend

- **V**: verified this session against a primary source (arXiv abstract/HTML, official repo, HF dataset card, official site)
- **PV**: partly verified (primary source checked, but some fields came from a secondary page or from memory)
- **SEC**: only from a secondary aggregator (benchlm.ai, benchmarklist.com, news). Treat as indicative only.
- **UNV**: not verified this session (my background knowledge or my estimate). Must be checked before use.
- "Cost" figures are **my order-of-magnitude estimates (UNV)** unless stated otherwise.
- Model names such as "GPT-6.2 Astra", "Claude Opus 5.5", "Gemini 3.8 Flash" are copied exactly as the sources report them.

---

## 1. Headline findings (read first)

1. **Natural-language competition maths is saturated or close to it for frontier models.**
   - AIME 2026: top reported scores 97-99% (SEC, benchlm.ai, refreshed 2026-11-19; GLM-5.2 at 99.2)
   - HMMT Feb 2026: open models above 90% (SEC; Qwen3.7 Max 97.1%, DeepSeek V4 Pro 95.2%, Kimi K2.6 92.7%)
   - Only 30 problems (AIME) and 33 problems (HMMT Feb 2026, HF card, V). Too few items for mechanistic statistics.
   - So they work as **ecological-validity endpoints**, not as primary RC instruments.
2. **Classic "hard" benchmarks are crossing their noise ceilings.**
   - HLE: the HLE team released HLE-Diamond on 2026-09-22 as "a migration path once frontier models approach the noise ceiling of the original HLE" (V, lastexam.ai).
   - ARC-AGI-2: interim Kaggle high score 88.06% (Tufa Labs, board refreshed 2026-10-09; SEC, toolnavs.com). This is a competition entry, not a frontier LLM measured zero-shot.
   - PlanBench Blocksworld: GPT-5 reaches 92.5% on Random Blocksworld, and 99.0% with TMK prompting (V, arXiv 2602.03900).
3. **Synthetic state-tracking tasks still break frontier models, which makes them the strongest current fit for RC.**
   - StateBench (Petty, Merrill, Sabharwal; arXiv 2611.03094, Nov 2026, V): Claude Opus 5.5, GPT-6 Sol/Luna and Gemini 3.8 Flash handle r-trivial and aperiodic state tracking well. They fall **to near chance on soluble and general-finite tasks at roughly 10K-64K tokens**. Olmo-3 7B is at chance on general-finite tasks.
   - ARC-AGI-3 (interactive, launched about March 2026): frontier models scored 0.25-0.37% versus 100% for humans (SEC, eWeek 2026-03-26). It is agentic and visual, so it is a poor fit for mechanistic work.
4. **Few benchmarks ship per-step ground-truth state labels** (needed for RQ1 probing). The ones that ship them, or make them trivial to derive:
   - Kim & Schuster boxes: a query after every operation
   - Tang et al. 2026: probe labels from known world states
   - Permutation word problems: a prefix state at every token
   - Sinha et al.: a running sum per turn
   - PI-LLM: the latest value per key
   - Reasoning Core: traces where possible
   - CLRS-Text: execution traces
   - CoRE (2026): intermediate execution states
   - Most "reasoning" benchmarks (BBEH, KOR, ZebraLogic, AIME, HLE, LiveBench) are **final-answer only**.
5. **RQ3 (error persistence/recovery) has measurement protocols but no benchmark.**
   - Error-injection protocols exist: Sinha's self-conditioning with injected wrong histories, and the MD5 study's first-divergence counterfactual.
   - **No benchmark labels "error introduced at step t; recovered / not recovered at step t′" with ground-truth state.** This is the clearest gap that could justify building a generator (Section 7).
6. **Contamination detection through membership inference is unreliable** on pre-training data. Min-K%-style MIAs "barely outperform random guessing" on Pythia/Pile (V, Duan et al. 2402.07841). Semantic "soft contamination" escapes n-gram decontamination (V, arXiv 2602.12413). Fresh procedural generation with private seeds is the most defensible control.

---

## 2. Evidence cards: procedurally generated / dynamic benchmarks (exact solvers, difficulty knobs)

Field order on every card:
- Link / year / venue
- Measures
- Generator
- Exact verifier
- Intermediate-state labels
- Difficulty control
- Contamination risk
- Saturation
- Licence
- Size
- Cost
- Mechanistic suitability
- RQs served
- Verification

### 2.1 Reasoning Gym
- **Link / year / venue:** arXiv 2505.24760 (2025); NeurIPS 2025 Datasets & Benchmarks track (V, NeurIPS proceedings listing); repo github.com/open-thought/reasoning-gym
- **Measures:**
  - More than 100 procedural generators
  - Domains: algebra, arithmetic, computation, cognition, geometry, graph theory, logic, games (V)
- **Generator:** Yes, seeded: `create_dataset(name, size, seed, **config)` (V, README)
- **Exact verifier:** Yes, `score_answer` per task (V)
- **Intermediate-state labels:** Not provided as a product feature (V: the paper does not state it). Many generators compute the intermediate states internally, so labels can be extracted by modifying the generator (UNV: per task).
- **Difficulty control:** Three kinds of parameter (V):
  - difficulty (graph nodes, polynomial degree, word length)
  - structural (proof depth, constraint types)
  - stylistic (variable names, number formats, framing), which leave difficulty unchanged. Useful for surface-form controls.
- **Contamination risk:**
  - Low for fresh seeds and configs
  - Moderate for the task *families*, since they are public and were used for RLVR training, so models may have been trained on the distribution
  - Item-level memorisation is very unlikely
- **Saturation:** Zero-shot on hard configs, 2025 models (V, paper): o3-mini 63.5%, DeepSeek-R1 59.5%, Claude 3.5 Sonnet 40.3%, Gemma 3 27B 20.3%. No 2026 frontier numbers found. Status on Opus 5.5 / GPT-6-class models is unknown.
- **Licence:** Apache-2.0 (V)
- **Size:** Unbounded
- **Cost:** Generation is free. Evaluation cost scales with the number of items (UNV).
- **Mechanistic suitability:** High for small and medium models.
  - Many tasks have short prompts and short answers (some single-token, such as counts or letters)
  - The difficulty curriculum allows matched easy/hard pairs
- **RQs:** RQ2 (primary), RQ1 (after adding state extraction), RQ4 (training interventions)
- **Verification:** V

### 2.2 Reasoning Core (2026)
- **Link / year:** arXiv 2603.02208 (2026); repo github.com/sileod/reasoning_core (V)
- **Measures:** 28 symbolic task families with external solvers (V):
  - Vampire/E (first-order logic)
  - FastDownward (PDDL planning)
  - SymPy (equations)
  - gramforge (grammars)
- **Generator:** Yes. **Exact verifier:** Yes, solver-backed.
- **Intermediate-state labels:** **Yes where possible** (V): TPTP proofs, bottom-up arithmetic steps, BFS traces, planning state changes. About 50% of pre-training examples included traces.
- **Difficulty:** A single continuous difficulty knob per task (levels 0-5 used) (V)
- **Contamination:** Low (fresh generation)
- **Saturation:** GPT-5 (medium effort) found the hard setting challenging (V, qualitative only)
- **Licence:** MIT (V)
- **Size:** Unbounded
- **Mechanistic suitability:**
  - High: traces give step labels
  - Planning and proof outputs are long, so RQ1 probing needs alignment of trace steps to token positions
- **RQs:** RQ1, RQ2
- **Verification:** V

### 2.3 GSM-Infinite (GSM-∞)
- **Link / year / venue:** arXiv 2502.05252; ICML 2025 (PMLR v267) (V); repo github.com/Infini-AI-Lab/gsm_infinite; PyPI `gsm-infinite`
- **Measures:** Grade-school-style maths generated from computational graphs, with distractor nodes and edges that scale context length (V)
- **Subsets:** Symbolic, Medium (≤2-entity implicit relations), Hard (≤3-entity), each 0-32K+ tokens (V, repo)
- **Generator:** Yes. **Exact verifier:** Yes (numeric answer).
- **Intermediate-state labels:** Not advertised (V: not mentioned). However, the problem is a computational graph, so every intermediate node value exists in the generator. This makes it a strong candidate for deriving labels (UNV: needs code inspection).
- **Difficulty:** Number of operations / graph complexity, plus context length via noise (PV: the paper says "fine-grained control"; the exact knob name was not confirmed)
- **Contamination:** Low for fresh instances
- **Saturation:** The paper reports a "sigmoid decline" with complexity, and exponentially more inference compute buys only linear gains (V). No 2026 frontier leaderboard numbers were checked (the leaderboard exists, but I did not read it).
- **Licence:** Not stated on the repo page (V). Must check before redistribution.
- **Mechanistic suitability:**
  - Symbolic subset at low op-count: good for small models (short prompts, numeric answers)
  - Long-context settings are expensive for activation caching
- **RQs:** RQ2, RQ1 (graph node values as probe targets), RQ3 (degradation with length)
- **Verification:** PV

### 2.4 DyVal (and DyVal 2 / Meta Probing Agents)
- **Link / year:** arXiv 2309.17167 (2023, v3 2024); code in microsoft/promptbench (V). DyVal 2 / MPA (arXiv 2402.14865) not checked this session (UNV).
- **Measures:** DAG-generated maths, logic and algorithm problems with controllable complexity (V)
- **Generator:** Yes. **Verifier:** Yes.
- **Intermediate labels:** The DAG nodes are the intermediate values, so labels are derivable (UNV)
- **Contamination:** Low
- **Saturation:** Only GPT-4-era results (V). Current status unknown.
- **Licence:** promptbench is MIT (UNV)
- **Mechanistic suitability:**
  - Good: short, DAG-structured, with explicit dependency depth
  - Older and less maintained than Reasoning Gym
- **RQs:** RQ1, RQ2
- **Verification:** PV

### 2.5 NPHardEval
- **Link / year:** arXiv 2312.14890 (2023); github.com/casmlab/NPHardEval (V)
- **Measures:** 900 algorithmic questions spanning complexity classes up to NP-hard. **Refreshed monthly** (V).
- **Generator / verifier:** Yes / yes (PV)
- **Intermediate labels:** No (UNV)
- **Contamination:** Low to moderate (monthly refresh)
- **Saturation:** Unknown for 2026 models
- **Licence:** Not checked (UNV)
- **Mechanistic suitability:** Moderate. Outputs are structured solutions (tours, colourings), not single tokens.
- **RQs:** RQ2 (complexity scaling)
- **Verification:** PV

### 2.6 BeyondBench (2025, revised 2026)
- **Link / year / venue:** arXiv 2509.24210; the ICLR 2026 proceedings page lists it (V, iclr.cc proceedings URL in search results); repo github.com/ctrl-gaurav/BeyondBench; PyPI `beyondbench`
- **Measures:** 44 algorithmic tasks with 117 variations (V), in three suites:
  - Easy: 29 tasks
  - Medium: 5 tasks
  - Hard: 10 NP-complete / CSP tasks
- **Contamination design:** Each task space exceeds 10^15 instances, with isomorphic rephrasings (V)
- **Generator / verifier:** Yes / yes (deterministic) (V)
- **Intermediate labels:** No (UNV)
- **Saturation:** Hard suite (V): Gemini-2.5-pro 56.21%, Qwen2.5-72B 33.37%. Removing tools drops GPT-5 by 16.81 points. 2025-era models only.
- **Licence:** Not checked (UNV)
- **Mechanistic suitability:** Moderate to high for the Easy and Medium suites (arithmetic, statistics, sequences)
- **RQs:** RQ2
- **Verification:** V

### 2.7 Enigmata
- **Link / year:** arXiv 2505.19914 (2025); seed-enigmata.github.io (V)
- **Measures:** 36 puzzle tasks across 7 categories, with rule-based verifiers and controllable difficulty. Includes the Enigmata-Eval benchmark (size not stated on the abstract page).
- **Contamination:** Moderate. Released explicitly as RL training data, so frontier and open models (especially ByteDance Seed models) may have trained on the distribution.
- **Intermediate labels:** No (UNV)
- **Licence:** Not checked
- **RQs:** RQ2
- **Verification:** PV

### 2.8 SynLogic
- **Link / year:** arXiv 2505.19641 (2025); github.com/MiniMax-AI/SynLogic (V)
- **Measures:** 35 logic tasks with rule-checkable answers and adjustable difficulty (V)
- **Contamination:** Moderate. It is an RLVR training set used for MiniMax models (V: the paper trains 7B/32B models on it).
- **Intermediate labels:** No (UNV)
- **RQs:** RQ2
- **Verification:** PV

### 2.9 KOR-Bench
- **Link / year:** arXiv 2410.06526 (2024, rev. 2025) (V)
- **Measures:** "Knowledge-orthogonal" rule application across five categories: Operation, Logic, Cipher, Puzzle, Counterfactual. Novel rules are supplied in the prompt (V).
- **Generator:** No, it is a static set (UNV; size not stated on the abstract page)
- **Saturation:** o1-preview 72.88% (2024) (V). Likely much higher now (UNV).
- **Contamination:** Moderate to high (static, public since 2024)
- **Intermediate labels:** No
- **RQs:** RQ2 (rule following versus retrieval)
- **Verification:** PV

### 2.10 BIG-Bench Extra Hard (BBEH)
- **Link / year / venue:** arXiv 2502.19187; ACL 2025 (V, ACL Anthology preview)
- **Measures:** 23 hardened replacements for BBH tasks (task count UNV)
- **Generator:** No (static). **Verifier:** exact match.
- **Saturation:**
  - Paper-era best was o3-mini (high) at 44.8% (SEC, imported from the BBEH leaderboard)
  - **Gemma 4 31B reported at 74.4% on its HF model card (SEC, 2026-06-05)**, which suggests rapid progress
- **Contamination:** Rising (static, public, used as a target metric, e.g. SynLogic reports BBEH gains)
- **Intermediate labels:** No
- **RQs:** Endpoint only
- **Verification:** PV / SEC

### 2.11 ZebraLogic
- **Link / year:** arXiv 2502.01100 (2025, v2 July 2025) (V)
- **Measures:** Logic-grid CSPs with quantifiable search-space complexity. Coined the "curse of complexity" (V).
- **Generator:** Yes (the puzzle generator is in the ZeroEval/WildEval ecosystem; repo not confirmed, UNV)
- **Verifier:** Exact (cell-level and puzzle-level)
- **Intermediate labels:** Cell assignments can be derived from the solver (UNV)
- **Contamination:** **Demonstrated soft contamination.** The soft-contamination paper (2602.12413) found semantic duplicates of ZebraLogic items in Olmo 3 training data (V: ZebraLogic is in its studied set).
- **Saturation:** Leaderboard values not verified (only aggregator pages found)
- **RQs:** RQ2
- **Verification:** PV

### 2.12 Knights and Knaves (Xie et al.)
- **Link / year:** arXiv 2410.23123 (2024); memkklogic.github.io (V)
- **Measures:** Dynamically generated K&K puzzles plus perturbations. Gives a per-sample memorisation score (accuracy on the original versus on a perturbed version) (V).
- **Difficulty:** Number of people (UNV; the abstract does not name it)
- **Value to RC:**
  - Its **perturbation-based memorisation score** is a ready-made contamination control usable on any generator
  - The paper also probes internals for reasoning versus memorisation (V: "probing" mentioned)
- **Contamination:** Original puzzles are public (moderate). Fresh generation is low risk.
- **Intermediate labels:** Truth assignments are derivable (UNV)
- **RQs:** RQ2, RQ1 (probing), contamination methodology
- **Verification:** PV

### 2.13 PlanBench / Blocksworld (incl. Mystery / Random obfuscations)
- **Link / year:** arXiv 2206.10498 (PlanBench; UNV this session); arXiv 2409.13373 (o1 evaluation; search result); arXiv 2602.03900 (2026 TMK prompting, V)
- **Saturation:** Near-saturated (V, 2602.03900):
  - GPT-5 Random Blocksworld 92.5% plain, 99.0% with TMK
  - o1 Random rose from 31.5% to 97.3% with TMK
- **Intermediate labels:** Yes in principle: a PDDL validator (VAL) gives the world state after each action (UNV)
- **Contamination:** High for classic Blocksworld. Mystery/Random obfuscation is a useful surface-form control.
- **RQs:**
  - RQ1: planning-state probes on small models, where the task is still hard
  - Not useful as a frontier discriminator
- **Verification:** PV

### 2.14 BonaFide (CoT faithfulness ground truth)
- **Link / year:** arXiv 2605.25052 (May 2026); github.com/yoavgur/BonaFide; HF collection yoavgurarieh/bonafide (V)
- **Note on the brief:** The paper's title is "Faithfulness Metrics Don't Measure Faithfulness: A Meta-Evaluation with Ground Truth". BonaFide is the benchmark inside it.
- **Measures:** Whether faithfulness metrics detect faithfulness, using step-level and CoT-level ground truth built by task design (V):
  - "Outright" setting: procedurally generated tasks (arithmetic, graph traversal, cryptography, logic) with forced "bottleneck" steps
  - "Diversionary" setting: hint-following
- **Size:** 3,066 CoTs (about 4M tokens), 10 models (Qwen3, OLMo 3, R1-Distill, Llama 3.3; 4B-70B), 13 tasks, 1,946 step labels, 1,120 CoT labels (V)
- **Labelling:** An LLM-judge pipeline with 98.9% precision against human annotation (V)
- **Key result:** Most of 8 metrics are near chance (AUROC about 0.5). Best: CC-SHAP 0.70 (CoT level), Filler Tokens 0.59 (step level) (V).
- **Intermediate labels:** **Yes** (step-level faithful/unfaithful). The bottleneck design ties intermediate computations to the final answer.
- **Contamination:** Low (procedural, 2026)
- **Licence:** Paper CC BY 4.0; data/code licence not stated (V)
- **Mechanistic suitability:** High. Built for open-weight models and internals.
- **RQs:** RQ1/RQ2 (does the verbalised step reflect the internal computation?), RQ4 (faithfulness as a reliability lever)
- **Verification:** V

### 2.15 CRUXEval
- **Link / year:** arXiv 2401.03065 (2024) (V)
- **Measures:** 800 Python functions (3-13 lines), with input prediction and output prediction (V)
- **Saturation:** GPT-4 + CoT reached 81% on output prediction in 2024 (V). Likely near-saturated for 2026 frontier models (UNV).
- **Intermediate labels:** Not shipped, but **cheaply generated**: run each function under `sys.settrace` to get every line's variable state (UNV: a method, not a released artefact)
- **Contamination:** High (public since January 2024)
- **Mechanistic suitability:** Very good for small and medium models (short prompts, short outputs)
- **RQs:** RQ1, RQ2 (after adding trace labels)
- **Verification:** V

### 2.16 CodeMind
- **Link:** arXiv 2402.09664 (latest v6 2026-04-07) (V)
- **Tasks:** Independent Execution Reasoning, Specification Reasoning, Dynamic Semantics Reasoning (V)
- **Key finding:** Bug-repair performance does not correlate with execution reasoning (V)
- **Intermediate labels:** No (final output only)
- **RQs:** RQ2
- **Verification:** V

### 2.17 REval
- **Link:** arXiv 2403.16437 (2024); r-eval.github.io (V)
- **Measures:**
  - "Runtime Behavior Reasoning": intermediate behaviour during execution. Coverage, state, path and output per my background knowledge (UNV).
  - "Incremental Consistency" (V)
  - Average accuracy 44.4%; average IC score 10.3 (V)
- **Intermediate labels:** **Yes, program state at a line** (UNV in detail)
- **Contamination:** Built on HumanEval/ClassEval-type sources (UNV), so contamination risk is high
- **RQs:** RQ1, RQ3 (incremental consistency means an error at an earlier step propagates)
- **Verification:** PV

### 2.18 CoRE (2026)
- **Link:** arXiv 2604.25399 (2026-04-28); github.com/ZJUSig/CoRE (V)
- **Measures:** Code reasoning on **intermediate execution states** and robustness across functionally equivalent implementations (V)
- **Key finding:** Models "often reach correct final outputs without correctly reasoning about intermediate execution states" (V). This is directly relevant to RC's computation-versus-answer distinction.
- **Size / languages:** Not stated on the abstract page
- **RQs:** RQ1, RQ2
- **Verification:** PV

### 2.19 LiveCodeBench (incl. code execution and test output prediction)
- **Link:** arXiv 2403.07974 (2024) (V)
- **Contamination control:** A **time window** (problems tagged by contest date from LeetCode/AtCoder/Codeforces). Four scenarios: generation, self-repair, code execution, test output prediction (V).
- **LiveCodeBench Pro:** arXiv 2506.11928 (NeurIPS 2025 D&B) (V title only)
- **Intermediate labels:** No (only the output for execution and output prediction)
- **Use for RC:** Pick a post-cutoff window per model for an uncontaminated natural code endpoint
- **Verification:** PV

### 2.20 MATH-Perturb
- **Link:** arXiv 2502.06453 (2025) (V)
- **Measures:** Two variants of 279 items each, built from MATH level 5 (V):
  - MATH-P-Simple: the original solution still works
  - MATH-P-Hard: the original solution no longer applies
- **Key finding:** o1-mini drops 16.49% on Hard; models "blindly apply learned problem-solving patterns" (V)
- **Value to RC:** A **retrieval-versus-computation** probe on natural maths
- **Intermediate labels:** No
- **RQs:** RQ2
- **Verification:** V

### 2.21 GSM-Symbolic
- **Link:** arXiv 2410.05229; HF apple/GSM-Symbolic (V)
- **Variants:** main, P1 (+1 clause), P2 (+2 clauses). Templates released; only a sample of the generated data is on HF (V).
- **Licence:** **CC BY-NC-ND 4.0 (V)**
  - "ND" (no derivatives) restricts distributing modified versions
  - Generating new instances from the templates and publishing them may conflict with ND
  - Non-commercial use only
  - Not legal advice; flag for the PI
- **Contamination:** Moderate (templates public since October 2024; GSM8K base is heavily contaminated)
- **Saturation:** Likely saturated for frontier models (UNV)
- **Intermediate labels:** Template variables give intermediate quantities (UNV)
- **RQs:** RQ2 (surface invariance)
- **Verification:** PV

### 2.22 GSM-Plus
- **Link / venue:** arXiv 2402.19255; ACL 2024 (V)
- **Measures:** Perturbed GSM8K (statements added, targets changed); 25 LLMs evaluated (V). Size "about 10.5K" from memory (UNV).
- **Saturation:** Likely saturated on frontier models (UNV)
- **Contamination:** High
- **RQs:** Weak fit
- **Verification:** PV

### 2.23 LongProc
- **Link:** arXiv 2501.05414 (2025); princeton-pli.github.io/LongProc (V)
- **Measures:** Six long procedural-generation tasks (e.g., HTML to TSV, travel-plan search), with output limits of 500 / 2K / 8K tokens (V)
- **Intermediate labels:** Partial: procedures have deterministic intermediate outputs (UNV)
- **Key results:** Open models struggle at 2K; GPT-4o degrades at 8K (V)
- **RQs:** RQ3 (coherence over long outputs)
- **Verification:** PV

### 2.24 LLMs Get Lost in Multi-Turn Conversation
- **Link:** arXiv 2505.06120 (2025) (V)
- **Measures:** Single-turn versus multi-turn ("sharded" instructions per my background knowledge, UNV) across 6 tasks and more than 200K simulated conversations (V)
- **Key result:** An average 39% drop, mostly from increased unreliability. "when LLMs take a wrong turn ... they get lost and do not recover" (V).
- **Intermediate labels:** No
- **RQs:** RQ3 (behavioural: early wrong assumptions persist)
- **Verification:** V

### 2.25 PI-LLM: proactive interference (arXiv 2506.08184)
- **Link:** arXiv 2506.08184 (v3 July 2025); github.com/zhuangziGiantfish/Unable-to-Forget (V)
- **Task:** A stream of key-value updates (up to 46 keys, 3-400 updates per key); the model is asked for each key's latest value (V)
- **Knobs:** Updates per key, number of keys, value length (1-40 words), order (random or sequential), prompt interventions (V)
- **Labels:** **Ground truth is the latest value. Errors are classified by source**: which earlier update, off-value, or off-key (V). This gives an error taxonomy for free.
- **Key results** (V):
  - Accuracy decays roughly log-linearly to zero
  - Endurance correlates with parameter count, not context window (p = 0.886)
  - CoT does not help
  - "Forget" instructions barely help
- **Mechanistic suitability:** High. Short values (single words); the state is "current value of key k"; it scales from Qwen3-0.6B upward.
- **Contamination:** Low (random draws)
- **Licence:** Code/data not stated
- **RQs:** RQ1 (probe the current value versus stale values per layer), RQ3 (interference as persistence of stale state), RQ4 (the "mock QA reset" helped)
- **Verification:** V

### 2.26 Entity tracking: Kim & Schuster boxes (2023)
- **Link / venue:** arXiv 2305.02363, "Entity Tracking in Language Models", ACL 2023 (title and venue UNV this session; design details V)
- **Design** (V):
  - 7 boxes, at most 3 objects each, 100 nouns
  - 2,200 scenarios × 12 operations (move / remove / put)
  - **A cloze query for every box after every operation (91 queries per scenario)**, so intermediate states are fully labelled
  - No emptying op; disjoint phrasings; signature-based splits; a NumOps length-generalisation split
- **Key result (2023):** Only text-davinci-003 tracked non-trivially in context. Trivial cases inflate accuracy (an always-initial-state baseline gets 62.7%) (V).
- **Mechanistic suitability:** Very high. It is the standard testbed for entity-binding circuits.
- **Saturation:** Likely solved by frontier models at 12 ops (UNV). Difficulty must be raised (more ops, boxes, distractors).
- **RQs:** RQ1, RQ2
- **Verification:** PV

### 2.27 Tang et al. 2026: "Do Language Models Track Entities Across State Changes?"
- **Link:** arXiv 2605.30233 (28 May 2026); github.com/PootieT/entity-tracking-mi (V)
- **Authors:** Tang, Zhao, Franco, Wijaya, Mueller, Kim (Boston U.); Schuster (U. Vienna) (V)
- **Design:** Kim & Schuster boxes plus three diagnostic sets (No-op Remove, Shared-label objects, Re-introducing Removed Object; 300 each). Probe labels come from known world states: global location, local presence, prior states per timestep, ternary exists/removed (V).
- **Models:** Gemma-2-2B, CodeLlama-13B, Llama-3.1-70B (V)
- **Findings** (V):
  - No incremental global world state: global probes stay low while local probes reach about 0.9
  - Prior states are aggregated **in parallel at the final token**, not sequentially across layers
  - REMOVE uses a global object-level "remove tag"
  - The predicted failure scenarios degenerate often; a single-layer intervention on the tag partly fixes them
- **Value to RC:** The closest existing template for **RQ1 + RQ4 on one task**: representation, mechanism, predicted failure, then causal fix.
- **Contamination:** Low (templated)
- **Licence:** Paper CC BY 4.0; code unstated
- **Verification:** V

### 2.28 Drożdż & Heilbron 2026 (entity tracking emergence)
- **Link:** arXiv 2608.18083; github.com/karolinadrozdz/entity_tracking_EMNLP (V)
- **Design:** Templated tidy-room narratives, complexity C1-C5, human baseline (N = 48). Pythia 70M-12B and OLMo 2 1B-32B (V).
- **Findings:** Human-level implicit tracking at 410M parameters; instruction tuning helps explicit but not implicit tracking (V)
- **Value to RC:** Checkpointed suites (Pythia, OLMo 2) enable **training-dynamics** analysis (V: checkpoints available; specific revisions not listed)
- **Intermediate labels:** No (final location only) (V)
- **RQs:** RQ1 (emergence)
- **Verification:** V

### 2.29 State tracking: permutation composition / "Illusion of State"
- **Illusion of State:** Merrill, Petty, Sabharwal, ICML 2024, arXiv 2404.08819; jpetty.org/ssm-illusion (V)
  - Tasks: S5 (NC1-complete), A5, plus solvable controls A4×Z5 and Z60 (V)
  - Fixed-depth transformers and SSMs fail to learn S5; RNNs succeed (V)
- **(How) Do Language Models Track State?:** Li, Guo, Andreas, arXiv 2503.02854; github.com/belindal/state-tracking (V)
  - S3/S5 permutation word problems on Pythia-160M+ (fine-tuned)
  - Linear probes for the **intermediate state at every layer**, plus activation patching
  - Mechanisms: an associative-scan algorithm and a parity-associative algorithm; no sequential composition (V)
- **Labels:** **The prefix state at every position is defined exactly.** This is the cleanest RQ1 target available.
- **Answer format:** Single-token permutation IDs are possible
- **Contamination:** Nil (random)
- **Saturation:** Hard for transformers at length by theory (TC0 versus NC1). See StateBench for frontier numbers.
- **RQs:** RQ1, RQ2
- **Verification:** V

### 2.30 StateBench: fine-grained state-tracking hierarchy (Nov 2026)
- **Link:** arXiv 2611.03094 (Petty, Merrill, Sabharwal; AI2) (V)
- **Hierarchy (word problems on finite monoids):** r-trivial (immutable assignment), aperiodic (mutable by value), soluble (self-referential), general finite (arbitrary swaps) (V)
- **Generator:** Yes. Samples derive from one general-finite source and are rewritten to the lower levels (V).
- **Knobs** (V):
  - Number of variables m
  - Number of assignments n (8 to 64,000)
  - Sensitivity
  - Six textual formats
- **Answer format:** Multiple choice (1 correct + 4 incorrect final states) or generative (V)
- **Per-step labels:** Not mentioned (V), but derivable by construction (UNV)
- **Results (V):** Frontier models (Claude Opus 5.5, GPT-6 Sol/Luna, Gemini 3.8 Flash) are near chance on soluble and general-finite at about 10K-64K tokens. Olmo-3 7B is at chance on general-finite. Formatting strongly matters.
- **Release:** Code and data "will be released"; no URL found (V)
- **Contamination:** Nil
- **Value to RC:**
  - **One generator spans the small-open-model regime and the frontier failure regime**, with a theory-grounded difficulty axis
  - The strongest single candidate for RQ1/RQ2 behaviour-to-mechanism bridging
  - Novelty risk: the AI2 group is clearly working this direction (competitor)
- **Verification:** V

### 2.31 Long-horizon execution (Sinha et al.)
- **Link / venue:** arXiv 2509.09677; ICLR 2026 poster (iclr.cc listing in search results) (PV for venue)
- **Authors:** Sinha, Arun, Goel, Staab, Geiping (V)
- **Task (V):**
  - About 100 five-letter keys mapped to integers in [-99, 99], in the prompt
  - Each turn gives K keys; the model updates a running sum. Knowledge and plan are supplied, which **isolates execution**.
- **Labels:** **The running sum after every step/turn (exact)**
- **Self-conditioning protocol (V):** Replace the history with injected outputs at 0/25/50/75/100% error rate, then measure accuracy at turn 100.
  - The effect does not shrink with scale for non-thinking models
  - Qwen3 thinking models do not self-condition
- **Results (V):** Single-turn steps at 80% accuracy:
  - GPT-5 about 2,176
  - Claude-4 Sonnet 432
  - Grok 4 384
  - Gemini 2.5 Pro 120
  - Without CoT, Qwen3-32B is below 50% within 15 turns
- **Mechanistic suitability:** Excellent. Integer state; small Qwen3/Gemma3 models fail at short horizons, so activations stay small.
- **Contamination:** Nil
- **Code:** Supplementary material (URL not seen)
- **RQs:** RQ1, RQ2, **RQ3 (best existing error-persistence protocol)**, RQ4
- **Verification:** V

### 2.32 Long-horizon MD5 via tool calls (2026)
- **Link:** arXiv 2609.00012 (Pai & Xian, Leanmcp.com) (V)
- **Design:** 196 dependent tool calls carry four 32-bit words. The **first divergence is injected into a reference to get a counterfactual digest**, which separates the fresh error from its propagation (V).
- **Scope:** Small study (gpt-oss-120b; 21/34 successes on one endpoint) from a non-academic group. Treat as a methodological idea, not a benchmark.
- **RQs:** RQ3 (method)
- **Verification:** V

### 2.33 CLRS-Text
- **Link:** arXiv 2406.04229 (DeepMind, 2024); code at google-deepmind/clrs/.../clrs_text (V)
- **Measures:** 30 algorithms with textual execution traces, procedurally generated for any input distribution (V)
- **Labels:** **Yes, algorithm hints/traces** (intermediate states) (V: "textual version of algorithmic execution traces")
- **Contamination:** The family is public; fresh instances are low risk
- **Licence:** Apache-2.0 per the CLRS repo (UNV)
- **RQs:** RQ1, RQ2
- **Verification:** PV

### 2.34 Other 2026 items found but not deeply read (leads)
- **SciR**, a controllable scientific reasoning benchmark (arXiv 2606.13020): not read (UNV)
- **ClosureBench**, a constructive benchmark for compositional graph reasoning (arXiv 2608.18242): **could not read** (arXiv rate-limited twice); title only
- **"When LLMs Forget What They Believe: State Integrity Collapse in Long-Horizon Dialogues"** (arXiv 2610.31314): not read; likely RQ3-relevant
- **"From Trace to Fix: Residual Task State in Long-Horizon Agents"** (arXiv 2610.25776): not read
- **"Failure Recovery via Belief Updates and World Modeling for Long-Horizon Agents"** (arXiv 2610.18082): not read
- **FaithCoT-Bench** (arXiv 2510.04040): instance-level CoT faithfulness; not read

---

## 3. Evidence cards: contamination-resistant live benchmarks

### 3.1 MathArena (AIME 2026, HMMT Feb 2026, USAMO 2026, ArXivMath monthly)
- **Link:** matharena.ai; github.com/eth-sri/matharena (MIT) (V)
- **Coverage:** 2026 competitions include AIME 2026, HMMT Feb 2026, USAMO 2026 (proof-based, judged), and monthly ArXivMath / BrokenArXiv / ArXivLean subsets through 10/2026 (V)
- **Dataset licence:** HMMT Feb 2026 is 33 problems, **CC BY-NC-SA 4.0** (V, HF card)
- **Overall leaderboard (V, matharena.ai, read 2026-11-19; expected performance across non-deprecated competitions):**
  - GPT-6.2 Astra (max): 92.2% ±2.4
  - GPT-6.2 Sol (max): 89.5% ±2.2
  - Gemini 4 Carbon (high): 85.4% ±3.3
  - Best open: Kimi K3.1 Pro (max) 54.3% ±5.5
  - Per-competition numbers did not render (JavaScript)
- **Per-competition numbers (SEC, benchlm.ai 2026-11-19):**
  - AIME 2026: GLM-5.2 99.2
  - HMMT Feb 2026: Qwen3.7 Max 97.1%
  - These are saturated
- **RC use:**
  - **ArXivMath monthly** is the most contamination-resistant natural maths stream (items postdate model cutoffs). Few items per month.
  - Final answers plus full traces are published on HF (V). This is useful for behavioural error analysis of frontier CoTs (RQ3).
- **Mechanistic suitability:** Poor. Long, hard problems; small open models fail.
- **Verification:** PV

### 3.2 LiveBench
- **Link / venue:** arXiv 2406.19314, ICLR 2025 Spotlight (V). Monthly question updates with objective ground truth (V).
- **Current status:** The livebench.ai landing page (read 2026-11-19) describes a "contamination-free long-horizon AI benchmark" with tasks such as decks, reports and apps. **The product appears to have changed focus.** I could not render the leaderboard, so the latest release date is unknown (V for the page text; status unclear).
- **Intermediate labels:** No
- **Mechanistic suitability:** Low to moderate (some tasks, such as the zebra puzzles and web-of-lies in the older categories, are generator-based; UNV for current releases)
- **RQs:** Endpoint
- **Verification:** PV

### 3.3 Humanity's Last Exam
- **Facts (V, lastexam.ai):**
  - 2,500 public questions, finalised 2025-04-03
  - A private held-out set (size unstated)
  - HLE-Rolling (2025-10-08)
  - Nature publication 2026-01-28
  - **HLE-Diamond 2026-09-22**, explicitly because of approaching noise ceilings
- **Official table:** Shows an older snapshot (Gemini 3 Pro 38.3%). Newer frontier numbers exist only on aggregators (not used).
- **Licence:** Not stated on the site (V)
- **RC fit:** Weak. Knowledge-heavy, final-answer only, label-noise issues.
- **Verification:** PV

### 3.4 FrontierMath
- **Access (V, epoch.ai blog):**
  - 300 problems commissioned and owned by OpenAI; Epoch cannot share questions or answers without OpenAI's written permission
  - A 50-problem holdout (OpenAI gets statements only)
  - **Not accessible to RC** beyond public sample problems (not confirmed)
- **Scores:** Claude Opus 4.8 80.0% on Tiers 1-3 and 56.1% on Tier 4 (SEC, benchlm.ai)
- **RC fit:** Not usable as an instrument
- **Verification:** PV

### 3.5 ARC-AGI-2 / ARC-AGI-3
- **ARC-AGI-2:** Kaggle ARC Prize 2026 interim high score 88.06% (Tufa Labs, 2026-10-09; on about half of the test data) (SEC)
- **ARC-AGI-3:** Interactive games, 135 environments (about 1,000 levels). At launch (about 2026-03-26): Gemini 3.1 Pro 0.37%, GPT-5.4 0.26%, Claude Opus 4.6 0.25%; humans 100% (SEC, eWeek)
- **RC fit:** Low. Visual/grid, agentic, long multi-token outputs. ARC-AGI-3 is not saturated but is far from RC's mechanistic regime.
- **Verification:** SEC

### 3.6 PostTrainBench (checked as the brief asked)
- **Link / authors:** arXiv 2603.08640; Rank, Bhatnagar, Prabhu, Eisenberg, Karina, Bethge, Andriushchenko; github.com/aisa-group/PostTrainBench; PostTrainBench.com (V)
- **What it actually is:** **It evaluates LLM agents that autonomously post-train small base models** (Qwen3-1.7B/4B, SmolLM3-3B, Gemma-3-4B) within 10 h on one H100, scored on AIME 2025, GSM8K, GPQA, HumanEval, BFCL, ArenaHard-Writing and HealthBench-Easy (V).
  - Best agent: Claude Opus 4.6 (Claude Code) at 23.2% versus 51.1% for official instruct models (V)
  - Documents reward hacking (V)
- **Verdict:** **Not a reasoning-capability benchmark.** It measures AI R&D automation. It is not relevant as an RC instrument, except as a cautionary example of contamination and reward hacking.
- **Venue:** Listed on both ICLR 2026 and ICML 2026 virtual sites in search results (unresolved)
- **Verification:** V
- **Note:** No other "post-training-cutoff benchmark 2026" product was found under that name. If the PI meant "post-cutoff" (items created after model training cutoffs), the relevant options are MathArena ArXivMath monthly, LiveCodeBench date windows, NPHardEval monthly, LiveBench, HLE-Rolling, and fresh procedural generation.

---

## 4. Contamination detection and control methods

| Method | Source | What it does | Reliability evidence | Fit for RC |
|---|---|---|---|---|
| Min-K% Prob / Min-K%++ | Shi et al. 2310.16789 (ICLR 2024); Zhang et al. 2404.02936 (UNV this session) | Low-probability-token MIA score | **Duan et al. 2402.07841 (V): MIAs "barely outperform random guessing"** on Pythia/Pile (AUC mostly < 0.6). Earlier strong results came from temporal distribution shift between member and non-member sets. | Do not rely on it as proof of cleanliness. At most a weak signal; needs n-gram-matched non-member controls. |
| N-gram overlap / exact search | infini-gram (Liu et al. 2401.17377, UNV); WIMBD (2310.20707, UNV) | Exact n-gram counts in open corpora | Precise for open corpora; misses paraphrases | Use for OLMo / Pythia (open data). Impossible for closed models. |
| OLMoTrace | Liu et al. 2504.07096, ACL 2025 demo (V title/venue via search) | Traces output spans to verbatim matches in OLMo training data | Verbatim only | Useful for auditing OLMo-family mechanistic subjects |
| Semantic / soft-contamination audit | "Soft Contamination Means Benchmarks Test Shallow Generalization", arXiv 2602.12413, NeurIPS 2026 poster (V via search + summary) | Embedding search of Olmo 3 data for semantic duplicates (MBPP, CodeForces, MuSR, ZebraLogic); fine-tuning tests | Found semantic duplicates that n-gram filters miss; gains generalise only within a benchmark | Shows static synthetic benchmarks (even ZebraLogic) are not immune once public |
| Perturbation / memorisation score | K&K (2410.23123, V); MATH-Perturb (V); GSM-Symbolic (V) | Accuracy gap between original and perturbed or isomorphic items | Behavioural; works on closed models | **Recommended** as a standard control |
| Time-window / post-cutoff items | LiveCodeBench (V), MathArena (V), NPHardEval monthly (V) | Evaluate only items created after the model's cutoff | Strong if cutoffs are known; closed-model cutoffs are uncertain | Endpoint evaluations |
| Fresh procedural generation with private seeds | Reasoning Gym, BeyondBench (>10^15 instances, V), StateBench | Items never existed before evaluation | Strongest available; residual risk = trained on the *distribution* | **Primary control** |

---

## 5. Comparison matrix (condensed)

Legend:
- Gen = generator
- Ver = exact verifier
- IS = intermediate-state labels (Y = shipped; D = derivable from the generator with modest work; N = no)
- Sat = saturation on 2026 frontier models (S = saturated; Near; Open = not saturated; ? = unknown)
- Mech = suitability for small/medium open-model mechanistic work (H/M/L)

| Benchmark | Gen | Ver | IS | Difficulty knob | Contam. risk | Sat (frontier) | Licence | Mech | RQs | Verif |
|---|---|---|---|---|---|---|---|---|---|---|
| StateBench (2611.03094) | Y | Y | D | monoid class, m, n up to 64K, format | Nil | **Open** (near chance soluble/general) | CC BY 4.0 paper; code pending | H | 1,2 | V |
| Permutation S3/S5 (Li et al.; Merrill et al.) | Y | Y | **Y** | length, group | Nil | Open at length | code public (licence UNV) | **H** | 1,2 | V |
| Sinha long-horizon sum | Y | Y | **Y** | K, turns, error injection | Nil | Open (horizon metric) | supp. material | **H** | 1,2,**3**,4 | V |
| PI-LLM key-value | Y | Y | **Y** + error source | updates, keys, value len | Nil | Open (log-linear decay) | unstated | **H** | 1,**3**,4 | V |
| Kim & Schuster boxes | Y (templ.) | Y | **Y** | ops, boxes | Low | ? (likely S at 12 ops) | ? | **H** | 1,2 | PV |
| Tang et al. 2026 diagnostics | Y | Y | **Y** | scenario type | Low | ? | CC BY paper | **H** | 1,2,4 | V |
| Reasoning Core | Y | Y (solvers) | **Y** (traces) | single knob 0-5 | Low | Open (GPT-5 struggles hard) | MIT | M-H | 1,2 | V |
| CLRS-Text | Y | Y | **Y** | input size | Low | ? | Apache (UNV) | M-H | 1,2 | PV |
| Reasoning Gym | Y | Y | D | difficulty/structure/style | Low (family public) | ? (2025: 40-64% hard) | Apache-2.0 | H | 2,(1),4 | V |
| GSM-Infinite | Y | Y | D (graph nodes) | ops, noise, context | Low | Open (sigmoid decline) | unstated | M | 1,2,3 | PV |
| BeyondBench | Y | Y | N | suites, size | Low | ? (2025 hard 56%) | ? | M | 2 | V |
| DyVal | Y | Y | D | DAG depth | Low | ? | MIT (UNV) | M-H | 1,2 | PV |
| NPHardEval | Y (monthly) | Y | N | complexity class | Low-Mod | ? | ? | M | 2 | PV |
| BonaFide | Y | Y + judge labels | **Y** (step faithfulness) | task | Low | n/a (meta-eval) | CC BY paper | H | 1,2,4 | V |
| CoRE (2026) | N | Y | **Y** (exec states) | impl. variants | Mod | ? | ? | M | 1,2 | PV |
| REval | N | Y | **Y** (state at line) | n/a | High | ? | ? | M | 1,3 | PV |
| CRUXEval | N | Y | D (settrace) | n/a | High | likely S | ? | H | 1,2 | V |
| ZebraLogic | Y | Y | D | grid / search space | **Soft-contaminated** (2602.12413) | ? | ? | M | 2 | PV |
| K&K | Y | Y | D | people (UNV) | Low fresh | ? | ? | M | 2, contamination | PV |
| PlanBench Blocksworld | Y | Y (VAL) | D | blocks; obfuscation | High (classic) | **Near-S** (GPT-5 92.5-99%) | ? | M | 1 (small models) | PV |
| Enigmata / SynLogic | Y | Y | N | per task | **Mod (RL train sets)** | ? | ? | M | 2 | PV |
| KOR-Bench | N | Y | N | n/a | Mod-High | ? | ? | M | 2 | PV |
| BBEH | N | Y | N | n/a | Rising | rising (Gemma 4 31B 74.4% SEC) | ? | L-M | endpoint | PV |
| MATH-Perturb | N | Y | N | simple vs hard | Mod | ? | ? | L | 2 | V |
| GSM-Symbolic | templates | Y | D | +1/+2 clauses | Mod | likely S | **CC BY-NC-ND 4.0** | M | 2 | PV |
| GSM-Plus | N | Y | N | perturb type | High | likely S | ? | M | weak | PV |
| LongProc | partial | Y | partial | 0.5K/2K/8K output | Low-Mod | Open at 8K (2025) | ? | L | 3 | PV |
| Lost in Conversation | sim | Y | N | sharding | Low | Open (−39% avg) | ? | L | 3 | V |
| LiveCodeBench (exec/output pred.) | live | Y | N | date window | Low in window | ? | ? | L-M | endpoint | PV |
| MathArena AIME/HMMT 2026 | live | Y | N | n/a | Low then rising | **S** (SEC 97-99%) | CC BY-NC-SA | L | endpoint | PV |
| MathArena ArXivMath monthly | live | Y/judge | N | n/a | **Lowest** natural | Open (V overall) | ? | L | endpoint, 3 (traces) | PV |
| HLE / HLE-Diamond | static + rolling | Y | N | n/a | Mod | approaching ceiling (V) | ? | L | weak | PV |
| FrontierMath | private | Y | N | tiers | n/a | Tier 4 open | **no access** | none | none | PV |
| ARC-AGI-2 / -3 | static / interactive | Y | N | n/a | Low | AGI-2 near-S (Kaggle, SEC); AGI-3 open | ? | L | none | SEC |
| PostTrainBench | n/a | n/a | n/a | n/a | n/a | n/a | n/a | none | **not a reasoning benchmark** | V |

---

## 6. Ranked-by-suitability shortlists per RQ

These are information, not a decision. Ranking criteria, roughly in order:
1. Exact intermediate-state labels
2. Nil or low contamination
3. Not saturated in the relevant model tier
4. Short prompts and short or single-token answers for mechanistic work on small models
5. One difficulty axis spanning open-model and frontier regimes

### RQ1: How is computational state represented?
1. **Permutation / monoid word problems (S3/S5; StateBench hierarchy).** Exact prefix state at every token, single-token answers, theory-graded difficulty, frontier failure documented (V). Risk: AI2 and MIT groups are active here (novelty pressure).
2. **Kim & Schuster boxes + Tang et al. 2026 diagnostics.** Per-operation labels, existing probes and circuits on Gemma-2-2B, CodeLlama-13B and Llama-70B. Needs a harder variant for frontier relevance.
3. **Sinha running-sum task.** Integer state per step; small Qwen3/Gemma3 already fail at short horizons.
4. **PI-LLM key-value updates.** Latest versus stale values per key; ideal for probing whether stale states remain decodable.
5. **Reasoning Core / CLRS-Text traces.** Richer algorithmic state; needs trace-to-token alignment.
6. **GSM-Infinite / DyVal graph nodes.** Natural-language arithmetic with exact node values (after generator modification).

### RQ2: How is the computation performed (mechanism, compute versus retrieve)?
1. **StateBench + permutation tasks.** Algorithm identification (associative scan versus sequential) is already shown possible (Li et al., V).
2. **Sinha running-sum.** Isolates execution from knowledge and planning (V).
3. **Reasoning Gym subsets** (arithmetic, graph, algorithmic) with stylistic knobs for surface-form invariance.
4. **BonaFide outright tasks.** Bottleneck steps tie verbalised steps to required computation; built for open models.
5. **CoRE / CRUXEval + settrace.** Natural-ish code with exact execution states; CoRE shows correct outputs without correct intermediate reasoning (V).
6. **MATH-Perturb / K&K perturbations.** Behavioural retrieval-versus-computation contrast on natural problems.

### RQ3: Error persistence and recovery
1. **Sinha self-conditioning protocol.** Inject a controlled error-rate history and measure downstream accuracy. Exact state, so the step where an error first appears is known.
2. **PI-LLM.** Stale-value intrusion with an error-source taxonomy (which prior update wins).
3. **MD5 first-divergence counterfactual (method).** Separates a fresh error from its propagation.
4. **Lost in Conversation.** Natural multi-turn persistence of early wrong assumptions (behavioural only).
5. **GSM-Infinite / LongProc.** Degradation with complexity and output length (no recovery labels).
6. **MathArena published frontier traces.** Natural self-correction episodes in frontier CoTs (needs annotation).
- **Caveat:** None of these provides labelled recovery events. See the gaps in Section 7.

### RQ4: Can mechanistic understanding causally improve reliability?
1. **Tang et al. 2026 boxes.** Already demonstrates a predicted failure fixed by a single-layer intervention (V). Natural template for replication and extension.
2. **PI-LLM.** "Mock QA reset" improves accuracy (V); a candidate target for internal analogues (resetting stale state).
3. **Sinha running-sum.** Interventions targeting self-conditioning, with exact measurement.
4. **StateBench.** Would test whether interventions extend length generalisation.
5. **Transfer endpoints** (for ecological validity, not mechanism):
   - MathArena ArXivMath monthly
   - LiveCodeBench post-cutoff windows (code execution and test output prediction)
   - MATH-Perturb Hard

### Frontier-model behavioural tier (closed and open frontier)
- Unsaturated and contamination-resistant as of November 2026:
  - StateBench soluble/general-finite at long lengths (V)
  - Sinha horizon metric (V; 2025 models, needs re-measurement)
  - PI-LLM at high interference (V; 2025 models)
  - Reasoning Gym / Reasoning Core hard configs (status for 2026 models unknown)
  - MathArena ArXivMath monthly (V overall)
  - ARC-AGI-3 (not RC-shaped)
- Avoid as primary instruments: AIME/HMMT 2026, GSM-family, CRUXEval, Blocksworld, HLE (saturated or noisy)

---

## 7. Key trade-offs

1. **Synthetic / generated versus natural tasks**
   - Synthetic gives exact state labels, nil contamination, difficulty control, and matched minimal pairs.
   - Risks of synthetic:
     - (a) Models solve them with task-specific shortcuts unlike natural reasoning
     - (b) Format sensitivity is large (StateBench: "formatting strongly affects results", V), so a "representation" may be format-specific
     - (c) Public generator families get absorbed into RLVR training (Reasoning Gym, Enigmata, SynLogic are explicit RL datasets), so the *distribution* may be contaminated even when items are not
   - Natural tasks have ecological validity but no intermediate labels, small item counts (30-33 per maths contest), fast saturation and soft contamination.
2. **Ecological validity versus control**
   - A defensible design pattern (my interpretation, not an established standard): discover the mechanism on a controlled generator, then test whether the same signature predicts errors on natural post-cutoff items.
   - Example: does a probe-read state error predict CoT errors in ArXivMath or LiveCodeBench execution tasks?
3. **Prompt length versus mechanistic cost**
   - Frontier failures in state tracking appear at about 10K-64K tokens (StateBench). Caching activations at that length on 7B+ models is expensive.
   - Small models fail at much shorter lengths, so the "same task, different regime" comparison requires care: the failure *cause* may differ between regimes.
4. **CoT versus no-CoT**
   - Sinha: thinking removes self-conditioning (V). PI-LLM: CoT does not help (V). The MD5 study: keeping reasoning in context is the largest lever (V).
   - Where the state lives (residual stream versus written tokens) changes with CoT. RC must decide per study whether to probe latent or verbalised state.
5. **Multiple choice versus generative answers**
   - Multiple choice (StateBench option) gives single-token readouts for probing and logit analysis but allows elimination shortcuts.
   - Generative is more valid but harder to align.
6. **Licences**
   - GSM-Symbolic: CC BY-NC-ND 4.0 (no derivatives)
   - MathArena data: CC BY-NC-SA 4.0
   - Several repos are unlicensed (GSM-Infinite page; PI-LLM; BonaFide data)
   - Apache/MIT: Reasoning Gym, Reasoning Core, MathArena code
   - Check before redistributing derived datasets

---

## 8. Recommended contamination controls (recommendations for PI review)

1. **Fresh instances from private seeds**, generated after the model's release. Publish the generator, not a fixed test set (or publish with canary strings and keep a private split).
2. **Paired perturbation controls on every item:** an isomorphic surface variant and a hard variant that breaks the memorised solution (MATH-Perturb and K&K logic). Report the original-versus-perturbed gap as a memorisation score.
3. **Stylistic-knob invariance:** rerun with renamed variables and number formats (Reasoning Gym stylistic parameters) and different textual formats (StateBench's six formats).
4. **For open-data models (OLMo, Pythia):** n-gram search (infini-gram / OLMoTrace) for verbatim overlap, plus embedding search for semantic duplicates (2602.12413 method).
5. **Do not certify cleanliness using Min-K%-type MIAs** (Duan et al. evidence). If used, construct non-members with matched n-gram overlap.
6. **Natural endpoints:** only items dated after each model's stated cutoff (LiveCodeBench windows; MathArena ArXivMath monthly). Record cutoff assumptions per model.
7. **Distribution-level contamination check:** test whether performance on a family jumps discontinuously between model versions released after that family became a public RL dataset.

---

## 9. Gaps where no good benchmark exists (possible justification for a generator)

1. **Recovery-labelled multi-step computation.** No benchmark provides exact ground-truth state per step **and** labelled error events (first error step, whether and when the model recovers, whether recovery was verbalised).
   - Closest: Sinha (injected histories, but no natural recovery labels); MD5 (counterfactual divergence, small scale); REval incremental consistency
   - A generator combining exact state + natural or injected errors + recovery labelling would serve RQ3 directly
2. **Token-aligned state labels inside free-form CoT.** Benchmarks label states in the *problem* (boxes, permutations) but not where in a model's own CoT a state should be held or updated. Trace-to-token alignment tooling is missing.
3. **One difficulty axis across tiers with natural-language surface variety.** StateBench comes closest (theory-graded, 6 formats) but is formal-assignment style. Nothing equivalent exists for arithmetic/word-problem state with exact labels at frontier difficulty. GSM-Infinite is closest but labels are not shipped.
4. **Interference plus computation.** PI-LLM covers retrieval of updated values; Sinha covers accumulation. No benchmark combines stale-state interference with dependent computation (where a stale value propagates through later operations).
5. **Faithfulness ground truth on frontier models.** BonaFide is open-weight only (by design). Closed-model faithfulness needs behavioural proxies.
6. **Checkpointed-emergence benchmarks with step labels.** Drożdż & Heilbron use Pythia/OLMo checkpoints but final-answer labels only. No step-labelled emergence suite was found.

---

## 10. Unread or unverified items to check next

- **ClosureBench** (2608.18242): arXiv rate-limited; not read
- **StateBench code release URL:** not yet available
- GSM-Infinite and ZebraLogic leaderboards (2026 numbers); Reasoning Gym eval repo (`reasoning-gym-eval`) for newer model results
- Licences: GSM-Infinite, PI-LLM, BonaFide data, Kim & Schuster data, Tang et al. code, CLRS-Text
- DyVal 2 / MPA (2402.14865), Min-K%++ (2404.02936), infini-gram (2401.17377), WIMBD (2310.20707): IDs from memory, not opened
- 2026 RQ3 leads: 2610.31314 (state integrity collapse), 2610.25776 (residual task state), 2610.18082 (failure recovery via belief updates)
- livebench.ai apparent repositioning toward long-horizon agentic tasks: confirm and check whether the classic reasoning categories (zebra, web-of-lies, spatial) are still maintained
- Aggregator numbers (benchlm.ai, benchmarklist.com, toolnavs, eWeek) are SEC. Replace with MathArena / ARC Prize / model-card primary numbers before citing.

## 11. Sources consulted (primary unless marked)

- Reasoning Gym: https://arxiv.org/html/2505.24760v2 ; https://github.com/open-thought/reasoning-gym
- Reasoning Core: https://arxiv.org/html/2603.02208v1
- GSM-Infinite: https://arxiv.org/abs/2502.05252 ; https://github.com/Infini-AI-Lab/gsm_infinite ; https://proceedings.mlr.press/v267/zhou25m.html
- DyVal: https://arxiv.org/abs/2309.17167
- NPHardEval: https://arxiv.org/abs/2312.14890
- BeyondBench: https://arxiv.org/abs/2509.24210
- Enigmata: https://arxiv.org/abs/2505.19914
- SynLogic: https://arxiv.org/abs/2505.19641
- KOR-Bench: https://arxiv.org/abs/2410.06526
- ZebraLogic: https://arxiv.org/abs/2502.01100
- K&K: https://arxiv.org/abs/2410.23123
- PlanBench TMK 2026: https://www.arxiv.org/pdf/2602.03900
- BonaFide: https://arxiv.org/html/2605.25052 ; https://github.com/yoavgur/BonaFide
- CRUXEval: https://arxiv.org/abs/2401.03065
- CodeMind: https://arxiv.org/abs/2402.09664
- REval: https://arxiv.org/abs/2403.16437
- CoRE: https://arxiv.org/abs/2604.25399
- LiveCodeBench: https://arxiv.org/abs/2403.07974
- MATH-Perturb: https://arxiv.org/abs/2502.06453
- GSM-Symbolic: https://huggingface.co/datasets/apple/GSM-Symbolic/blob/main/README.md
- GSM-Plus: https://arxiv.org/abs/2402.19255
- LongProc: https://arxiv.org/abs/2501.05414
- Lost in Conversation: https://arxiv.org/abs/2505.06120
- PI-LLM: https://arxiv.org/html/2506.08184v3
- Kim & Schuster: https://arxiv.org/abs/2305.02363
- Tang et al. 2026: https://arxiv.org/html/2605.30233
- Drożdż & Heilbron: https://arxiv.org/pdf/2608.18083
- Illusion of State: https://arxiv.org/html/2404.08819v3
- Li, Guo, Andreas: https://arxiv.org/html/2503.02854v3
- StateBench: https://arxiv.org/html/2611.03094v1
- Sinha et al.: https://arxiv.org/abs/2509.09677v2 ; https://www.alphaxiv.org/abs/2509.09677.md
- MD5 long-horizon: https://arxiv.org/pdf/2609.00012
- CLRS-Text: https://arxiv.org/abs/2406.04229
- MathArena: https://matharena.ai/ ; https://github.com/eth-sri/matharena ; https://huggingface.co/datasets/MathArena/hmmt_feb_2026
- LiveBench: https://arxiv.org/abs/2406.19314 ; https://livebench.ai/
- HLE: https://lastexam.ai/
- FrontierMath access: https://epoch.ai/blog/openai-and-frontiermath
- PostTrainBench: https://arxiv.org/html/2603.08640
- Duan et al. MIA: https://arxiv.org/html/2402.07841v2
- Soft contamination: https://arxiv.org/html/2602.12413v1 (summary read via https://www.gleech.org/files/papers/soft-contamination)
- SEC aggregators: https://benchlm.ai/math ; https://benchmarklist.com/benchmarks/big_bench_extra_hard/ ; https://www.eweek.com/news/ai-test-reality-check-neuron/ ; https://toolnavs.com/article/2447-arc-agi-2-high-score-refresh-tufa-labs-tops-the-board-at-8806-past-the-85-bonus
