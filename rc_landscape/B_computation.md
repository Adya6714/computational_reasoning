# RC Literature Landscape B: RQ2 COMPUTATION

How LLMs transform, update and use information during multi-step reasoning.

- Prepared: 2026-11-19, by a research subagent for the RC (Reasoning Computation) programme. PI: Adya.
- Skills used: `literature-scout` (I followed its evidence standards). I did not invoke `paper-investigator` separately. Reading was done with WebFetch on arXiv abstract pages and HTML/PDF full text where I could get it.
- Scope: research only. No experiments run, no compute used, no repositories touched.
- **Search limits (read this first):**
  - The shared web-search budget for this turn ran out partway through. WebFetch on known arXiv IDs still worked, so the last part of the review was done that way.
  - **Two items the brief named could not be found before the budget ran out:**
    - "Tang et al. ICML 2026 parallel aggregation." Not located. No claim in this report depends on it. It should be the first follow-up search.
    - "EMNLP 2026 two-hop generalization." No paper with that exact identity was located. Two closely related late-2026 preprints were found instead (cards B13 and B14). The EMNLP 2026 proceedings exist (aclanthology.org/volumes/2026.findings-emnlp/), but I could not search inside them.
- **Verification legend:**
  - **FT**: full text read, at least partly (the HTML or PDF was fetched; long papers were cut at roughly 100k characters).
  - **ABS**: arXiv abstract page or official listing read.
  - **SNIP**: only a search-result title or URL was seen.
  - **UNV**: from background knowledge, not re-checked this session. Treat as unverified.
- **How claims are labelled:** **[R]** means the paper reports it. **[A]** means it is the authors' interpretation. **[Me]** means it is my interpretation.

---

## 0. Executive orientation

The RQ2 literature sits on five fairly separate foundations. They rarely cite each other properly:

1. **Circuit and feature studies of single-step computation in pretrained LLMs**, such as arithmetic and two-hop recall. These are strong on localization and causal involvement, mostly for one forward pass.
2. **Toy-model and synthetic-task studies**, such as search, state tracking, implicit reasoning, grokking and iGSM. These are strong on computational role and generalization, but it is unclear how far they transfer to pretrained LLMs.
3. **Expressivity theory**, covering depth, chain-of-thought (CoT) and TC^0. This gives sharp limits but makes no claim about what trained models actually do.
4. **CoT faithfulness**, which is behavioural, causal-intervention or interpretability-based. There are many measurements, but they are poorly comparable. 2026 work shows that the metrics themselves are unreliable.
5. **Reasoning-model and latent-reasoning architectures**: R1-distill, RLVR, Coconut, Huginn, Ouro. These are moving fast. Interpretability of them is thin, and the 2025–26 findings are often negative ("less latent CoT than hoped").

**[Me]** The biggest structural gap is that almost no work follows a single computation across the full ladder (decodability → localization → causal involvement → computational role → generalization) inside a pretrained or reasoning model, *across many steps of a generated trace*. Single-pass mechanistic work stops at the end of the forward pass. Trace-level work (Thought Anchors, faithfulness studies) treats the forward pass as a black box.

---

## 1. Evidence cards

Cards are grouped by theme. Each card gives the source; the research question (RQ); models and tasks; method; findings; where the paper sits on the evidence ladder; limitations and alternative explanations; what is still open; and verification status.

**Ladder codes** used in the cards:
- **D**: decodability
- **L**: localization
- **C**: causal involvement
- **CR**: computational role, meaning an algorithm-level account
- **G**: generalization across tasks, models or distributions

### A. Arithmetic mechanisms

#### A1. Arithmetic Without Algorithms: Language Models Solve Math with a Bag of Heuristics
- **Source:** Yaniv Nikankin, Anja Reusch, Aaron Mueller, Yonatan Belinkov. ICLR 2025 (proceedings listing seen). arXiv 2410.21272. https://arxiv.org/abs/2410.21272
- **RQ:** Do LLMs do arithmetic with robust algorithms, with memorization, or with something else?
- **Models and tasks:** "Several LLMs". The abstract page does not name them. **[UNV]** I recall Llama3-8B/70B, Pythia-6.9B and GPT-J. Two-operand arithmetic.
- **Method:** Causal circuit discovery. Then individual MLP neurons are classified by the input pattern they fire on (for example ranges, mod patterns or digit patterns), followed by ablation.
- **Findings:**
  - **[R]** A circuit explains most arithmetic behaviour.
  - **[R]** Sparse neurons each implement a simple heuristic.
  - **[R]** An *unordered combination* of heuristic types explains most of the accuracy.
  - **[R]** This mechanism dominates early in training.
  - **[A]** The models use neither algorithms nor memorization, but a "bag of heuristics".
- **Ladder:** D, L, C at neuron level. Computational role is described as "heuristic ensemble", which is a *negative* algorithmic claim. Generalization: several models.
- **Limitations and alternatives:**
  - **[Me]** "Heuristic" categories are defined post hoc, and any distributed lookup-like computation can be described this way.
  - **[Me]** It is compatible with A2/A3. Helices and Fourier features could be the representational substrate that heuristic neurons read from. The papers differ in the *unit of analysis* (neurons versus subspaces) more than in substance.
- **Open:** Is the bag-of-heuristics account true when arithmetic happens *inside CoT steps* of reasoning models? Does RL or long CoT training change it?
- **Verification:** ABS (venue from proceedings URL; model names UNV).

#### A2. Language Models Use Trigonometry to Do Addition
- **Source:** Subhash Kantamneni, Max Tegmark. 2025. arXiv 2502.00873. Listed on iclr.cc/virtual/2025 (the track is not confirmed). https://arxiv.org/abs/2502.00873
- **RQ:** How do mid-sized LLMs add?
- **Models:** Three mid-sized LLMs. **[UNV]** GPT-J, Pythia-6.9B, Llama3.1-8B.
- **Method:** Fit a "generalized helix" (Fourier features plus a linear component) to number representations. Model MLP outputs, head outputs and neuron preactivations with helices. Validate with causal interventions.
- **Findings:**
  - **[R]** Numbers are represented as a generalized helix.
  - **[R]** The helix is causally implicated in addition and subtraction, and relevant to multiplication, integer division and modular arithmetic.
  - **[A]** The models implement a "Clock" algorithm: helix(a) and helix(b) are combined into helix(a+b) and read out.
- **Ladder:** D, L, C, with a proposed computational role (Clock). Generalization limited to three models and to addition.
- **Limitations:**
  - **[Me]** The fitted helix explains a fraction of variance, not all of it.
  - **[Me]** "Clock" is a parsimonious story. The heuristic account (A1) covers the same behaviour at a different granularity.
- **Verification:** ABS.

#### A3. Pre-trained Large Language Models Use Fourier Features to Compute Addition
- **Source:** Tianyi Zhou, Deqing Fu, Vatsal Sharan, Robin Jia. NeurIPS 2024 (proceedings listing seen). arXiv 2406.03445.
- **Findings:**
  - **[R]** Numbers are encoded with Fourier-like features.
  - **[R]** MLPs estimate magnitude using low-frequency components.
  - **[R]** Attention does modular (for example parity) computation using high-frequency components.
  - **[R]** Pre-training is essential: models trained from scratch use mainly low frequencies and are less accurate. Giving pretrained embeddings to a randomly initialized model recovers much of the gap.
- **Ladder:** D, L, C. Computational role is partial (division of labour between MLP and attention).
- **Relevance:** **[Me]** This shows *where computational primitives come from* (pretrained embeddings). That matters for RQ2 claims about how RL or SFT changes computation: the substrate may be fixed by pretraining.
- **Verification:** ABS.

#### A4. A Mechanistic Interpretation of Arithmetic Reasoning in Language Models using Causal Mediation Analysis
- **Source:** Alessandro Stolfo, Yonatan Belinkov, Mrinmaya Sachan. EMNLP 2023 **[UNV venue]**. arXiv 2305.15054.
- **Findings:**
  - **[R]** Attention moves operand and operator information from early-to-mid layers to the last token.
  - **[R]** Then a set of late MLPs writes result information into the residual stream.
  - **[R]** The authors contrast this with number retrieval and factual recall.
- **Ladder:** L, C. A coarse computational role: "route then compute".
- **Verification:** ABS.

#### A5. Understanding Addition (and Subtraction) in Transformers / Increasing Trust in LMs through Reuse of Verified Circuits
- **Source:** Philip Quirke, Clement Neo, Fazl Barez. arXiv 2402.02619. The current title is "Increasing Trust in Language Models through the Reuse of Verified Circuits". **[UNV]** The earlier 1-layer paper is Quirke & Barez, ICLR 2024 (arXiv 2310.13121).
- **Findings:**
  - **[R]** A 5-digit, 2-layer, 3-head model makes no errors on 1M questions (loss ≈ 2.3e-8).
  - **[R]** It uses a "TriCase" carry computation per digit pair, combined into cascading carries.
  - **[R]** The 2-layer model uses 36 nodes, against 21 for the earlier 1-layer model (which reached about 99%).
  - **[R]** Verified addition circuits were reused to initialize a model doing both subtraction and addition, which reached 1M-question accuracy on both. Some nodes became polysemantic.
  - **[A]** The subtraction algorithm is "not yet fully understood".
- **Ladder:** Full CR in a toy model.
- **Relevance:** **[Me]** This is the gold standard for the CR rung, and it only exists for toys.
- **Verification:** FT (partial).

#### A6. Interpreting the Latent Structure of Operator Precedence in Language Models
- **Source:** Dharunish Yugeswardeenoo, Harshil Nukala, Ved Shah, Cole Blondin, Sean O'Brien, Vasu Sharma, Kevin Zhu. arXiv 2510.13908 (Oct 2025). The same search surfaced an EMNLP 2025 paper URL (2025.emnlp-main.643), but I could not confirm it is this paper. **[UNV venue]**
- **Models and tasks:** Llama-3.2-3B-Instruct. Three-operand, two-operator expressions with varied parentheses.
- **Method:** Logit lens, linear probes, UMAP, and "partial embedding swap" (exchanging high-impact dimensions between operator embeddings).
- **Findings:**
  - **[R]** Intermediate results appear in the residual stream, particularly after MLP blocks.
  - **[R]** Operator embeddings linearly encode precedence after attention.
  - **[R]** Embedding swaps can change precedence behaviour.
  - No quantitative values appear in the abstract.
- **Ladder:** D, plus weak C (the swap).
- **Limitations:** **[Me]** One small model. Logit lens alone. The swap is an intervention on input embeddings, not on the intermediate result.
- **Open:** Is the intermediate result causally *used* by the second operation (the multi-step composition question)?
- **Verification:** ABS.

#### A7. Why Can't Transformers Learn Multiplication? Reverse-Engineering Reveals Long-Range Dependency Pitfalls
- **Source:** Xiaoyan Bai, Itamar Pres, Yuntian Deng, Chenhao Tan, Stuart Shieber, Fernanda Viégas, Martin Wattenberg, Andrew Lee. arXiv 2510.00184 (Sep 2025).
- **Findings:**
  - **[R]** A model trained with implicit CoT (ICoT) learns multi-digit multiplication.
  - **[R]** Attention heads cache and retrieve pairwise partial products, forming a DAG.
  - **[R]** Partial products are Minkowski sums over digit pairs, and digits are in a Fourier basis.
  - **[R]** Standard fine-tuning converges to a local optimum without the needed long-range dependencies.
  - **[R]** An auxiliary loss that predicts the running sum (through a linear probe) fixes this.
- **Ladder:** D, L, C, CR in a small trained model, plus an *intervention that improves learning*. This is directly relevant to RQ4.
- **Relevance:** **[Me]** This is an existence proof that a mechanistic diagnosis ("the running sum is not represented") leads to a training fix. It is a template for "causal improvement".
- **Verification:** ABS.

#### A8. Shared circuits predict whether LLMs generalize across formats in arithmetic reasoning
- **Source:** Andrea Gregor de Varda, Sana Pandey, Pengrui Han, Jacob Andreas, Evelina Fedorenko (MIT). arXiv 2609.04463 (2026; exact date not shown).
- **Models and tasks:** 13 base models, 0.6B–32B (Qwen-3, Llama-3.x, Gemma-2, Mistral, OLMo-3, Phi-4). 2,000 two- and three-term add/subtract problems, rendered as numeric, English, Spanish and Italian words.
- **Method:** Attribution patching. The "numeric circuit" is the top 1% of units on numeric problems. Measures are Jaccard overlap and per-item "loading".
- **Findings:**
  - **[R]** Median accuracy: numeric 87.4%, English 36.4%, Spanish 17.9%, Italian 6.8%.
  - **[R]** Mean overlap with the numeric circuit: English 0.145, Spanish 0.078, Italian 0.069.
  - **[R]** Overlap predicts model-level accuracy (English r = 0.75, Spanish r = 0.58; Italian n.s.).
  - **[R]** Item loading predicts correctness (median point-biserial 0.29–0.38).
  - **[R]** Patching the numeric circuit beats patching random units.
  - **[R]** Low engagement nearly guarantees failure, but high engagement does not guarantee success.
- **Ladder:** L, C, plus G across 13 models. No computational role ("circuit units not linked to specific algorithms").
- **Relevance:** **[Me]** This is the strongest 2026 evidence that **whether the canonical computation is engaged** predicts reliability, a bridge to RQ3 and RQ4.
- **Verification:** FT (partial).

#### A9. Are Arithmetic Heuristic Neurons Form-Invariant? A Mechanistic Analysis of Symbols, Text, and Code in LLMs
- **Source:** Sharath Naganna, Tanvir Ahmed Sijan, Uddipta Kalita. arXiv 2607.16693 (2026, inferred).
- **Models and tasks:** Llama-3-8B (plus 3.2-3B and 3.2-1B). Symbolic, Python and word-problem formats for all four operations.
- **Findings:**
  - **[R]** Three-way neuron overlap peaks at about 50–100 neurons per layer.
  - **[R]** Patching shared neurons from a successful run into a failed run in another format recovers more than 97% (addition and subtraction), 80–85% (multiplication) and about 90% (division, word→arithmetic). Random controls are near zero.
  - **[R]** Heuristic-family exact match is 30.6% (addition 53.9%).
  - **[A]** "Arithmetic computation in LLMs is largely form-invariant at the neuron level."
- **Tension with A8:** see Section 3.3.
- **Verification:** FT (partial).

### B. Multi-hop and compositional reasoning internals

#### B1. Hopping Too Late: Exploring the Limitations of LLMs on Multi-Hop Queries
- **Source:** Eden Biran, Daniela Gottesman, Sohee Yang, Mor Geva, Amir Globerson. EMNLP 2024 (ACL Anthology 2024.emnlp-main.781). arXiv 2406.12775.
- **Models and data:** Llama-2 7B/13B, Llama-3 8B/70B, Pythia 6.9B/12B. 82,020 two-hop Wikidata queries.
- **Method:** Patchscopes, vocabulary projection, and "back-patching" (patching a later-layer hidden state into an earlier layer at the same position).
- **Findings:**
  - **[R]** The bridge entity is decodable at the first-hop token in 41–78% of cases, mostly in early layers (about layer 9 in Llama-2-7B; about 27 of 80 in Llama-3-70B).
  - **[R]** Incorrect answers resolve the bridge *later*.
  - **[R]** The answer is decodable at the last token in 71–86% of correct cases, against 33–65% of incorrect ones.
  - **[R]** Back-patching fixes 32–66% of previously incorrect cases.
  - **[A]** The second hop fails when the first hop resolves too late to leave layers for the second ("hopping too late").
- **Ladder:** D, L, C (back-patching is a causal *repair*). Computational role: a sequential-layer pipeline account.
- **Limitations:**
  - **[R]** Decoders are lower bounds.
  - **[R]** Two-hop only.
  - **[R]** Back-patching layer pairs cannot be picked in advance.
  - **[Me]** Back-patching adds compute *and* changes the input distribution of the earlier layers, so its success does not cleanly prove the depth-budget story.
- **Verification:** FT (partial).

#### B2. Do Large Language Models Latently Perform Multi-Hop Reasoning? (Yang et al. 2024) and Do LLMs Perform Latent Multi-Hop Reasoning without Exploiting Shortcuts? (Yang et al. 2024/25)
- **Source:** Sohee Yang, Nora Kassner, Elena Gribovskaya, Sebastian Riedel, Mor Geva. arXiv 2411.16679 (v2 May 2025). The 2024 predecessor is Yang, Gribovskaya, Kassner, Geva, Riedel, ACL 2024 **[UNV]** (arXiv 2402.16837 **[UNV]**).
- **Findings (2411.16679):**
  - **[R]** The SOCRATES dataset removes head/answer co-occurrence and guessable cases.
  - **[R]** Latent composability reaches up to 80% when the bridge entity is a country, but only 5% for years.
  - **[R]** Latent reasoning is far below CoT.
  - **[R]** Composability correlates with how often a latent bridge representation is formed, and it emerges during pretraining.
  - **[UNV, 2024 paper]** The first hop is often recalled, but the second hop is used less consistently.
- **Ladder:** D, and correlational C. Generalization across query types.
- **Relevance:** **[Me]** The strong dependence on bridge type is a key confound for any RC multi-hop benchmark.
- **Verification:** ABS (2411.16679). UNV (2024 paper).

#### B3. Lessons from Studying Two-Hop Latent Reasoning (formerly "The Two-Hop Curse: LLMs trained on A→B, B→C fail to learn A→C")
- **Source:** Mikita Balesni, Tomek Korbak, Owain Evans. arXiv 2411.16353 (v4, Nov 2025). UK AISI blog, Sep 2025.
- **Models:** Llama-3-8B and GPT-4o, fine-tuned on synthetic facts.
- **Findings:**
  - **[R]** Models fail to compose two *synthetic* facts without CoT.
  - **[R]** They succeed when one fact is synthetic and the other natural.
  - **[A, revised conclusion]** LLMs *are* capable of latent two-hop reasoning; scaling is unclear; researchers should avoid both "spurious successes" and "spurious failures".
- **Ladder:** Behavioural only.
- **Relevance:** **[Me]** The retitling from "curse" to "lessons" is itself an important data point. Conclusions about latent composition were very sensitive to whether facts are learned in pretraining or in fine-tuning.
- **Verification:** ABS plus blog.

#### B4. On the Biology of a Large Language Model (attribution graphs) and Circuit Tracing methods
- **Source:** Jack Lindsey, Wes Gurnee, Emmanuel Ameisen, Brian Chen, Adam Pearce, Nicholas L. Turner, Craig Citro, Joshua Batson and others. Transformer Circuits, 27 Mar 2025. Model: Claude 3.5 Haiku. https://transformer-circuits.pub/2025/attribution-graphs/biology.html. **[UNV]** Methods companion: Ameisen et al., "Circuit Tracing"; Anthropic later open-sourced circuit-tracer tooling.
- **Findings relevant to RQ2:**
  - **[R]** Two-hop: "capital of the state containing Dallas" goes through Texas features to "say Austin". There is also a direct Dallas→Austin shortcut path. Swapping in California or Georgia features yields Sacramento or Atlanta.
  - **[R]** Poem planning: the rhyme target is chosen at the newline. Injecting a planned-word feature makes the line end with that word in 70% of tested cases (25 poems, two features).
  - **[R]** Addition (36+59): a rough-magnitude path and a precise ones-digit lookup path run in parallel. The model's *self-explanation* (carry the one) does not match the mechanism.
  - **[R]** CoT: the paper says it can distinguish genuine computation, bullshitting, and motivated backward reasoning. I did not read the detailed section (truncated).
- **Ladder:** L, C through feature interventions on a replacement model. Computational role at the case level.
- **Limitations:**
  - **[R]** Satisfying insight on about 25% of prompts.
  - **[R]** Replacement-model error; attention patterns frozen.
  - **[R]** Case studies are existence proofs.
- **Relevance:** **[Me]** The parallel shortcut path alongside the compositional path is central. Multi-hop computation is *not purely sequential*, and success can come from either route. That bears on whether RC treats "multi-step computation" as a chain.
- **Verification:** FT (partial; first ~100k characters).

#### B5. Do Language Models Use Their Depth Efficiently?
- **Source:** Róbert Csordás, Christopher D. Manning, Christopher Potts. arXiv 2505.13898 (v3 Oct 2025).
- **Models:** Llama 3.1, Qwen 3, OLMo 2.
- **Findings:**
  - **[R]** Second-half layers contribute much less to the residual stream than first-half layers.
  - **[R]** Skipping second-half layers has little effect on later computations.
  - **[R]** No evidence that models use extra depth to compose intermediate results on multi-hop tasks.
  - **[R]** Linear maps between shallow and deep models align at equal *relative* depth.
  - **[A]** Deeper models spread the same computation over more layers rather than doing new kinds of computation.
- **Ladder:** C (skip interventions). Generalization across 3 families.
- **Relevance:** **[Me]** This directly challenges a "one hop per layer block" view and fits the "hopping too late" depth-budget story.
- **Verification:** ABS.

#### B6. Back Attention / How do LLMs perform two-hop reasoning in context? / MechanisticProbe
- **Source:** Yu et al. 2025 ("Back attention: understanding and enhancing multi-hop reasoning in LLMs"); Guo et al. 2025 ("How do LLMs perform two-hop reasoning in context?"); Hou et al. 2023 (MechanisticProbe, EMNLP 2023). Titles taken from the Pan et al. survey (B12).
- **Findings:**
  - **[R, via survey]** Positional interference causes two-hop errors (back attention).
  - **[R, via survey]** In-context two-hop shows layer-depth thresholds.
  - **[R, via survey]** MechanisticProbe recovers reasoning trees from attention.
- **Verification:** SNIP/UNV (titles via survey only). These need a follow-up read.

#### B7. Grokked Transformers are Implicit Reasoners
- **Source:** Boshi Wang, Xiang Yue, Yu Su, Huan Sun. arXiv 2405.15071. NeurIPS 2024 **[UNV]**.
- **Findings:**
  - **[R]** Implicit composition and comparison are learned only through grokking.
  - **[R]** Out-of-distribution: composition fails to generalize systematically, while comparison succeeds.
  - **[R]** A fully grokked transformer is near-perfect on a hard large-search-space task where GPT-4-Turbo and Gemini-1.5-Pro fail.
  - **[UNV, from full paper]** A generalizing circuit with staged layer use explains the composition OOD failure: the second hop's facts must be stored in upper layers.
- **Ladder:** D, L, C, CR (toy). Generalization is negative for composition OOD.
- **Verification:** ABS.

#### B8. Implicit Reasoning in Transformers is Reasoning through Shortcuts
- **Source:** Tianhe Lin, Jian Xie, Siyu Yuan, Deqing Yang. arXiv 2503.07604 (v3 Jun 2025). ACL 2025 Findings **[UNV]**.
- **Findings:**
  - **[R]** GPT-2 trained from scratch learns step-by-step implicit multi-step arithmetic only with fixed-pattern data.
  - **[R]** Unfixed patterns lead to overfitting to one pattern. The authors report the same limitation in SOTA LLMs.
  - **[A]** Implicit reasoning is shortcut learning.
- **Verification:** ABS.

#### B9. Unveiling the Mechanisms of Multi-Hop Reasoning in Transformers via Identity Bridge
- **Source:** Pengxiao Lin, Zheng-An Chen, Zhi-Qin John Xu (SJTU). arXiv 2509.24653. **[SNIP]** An OpenReview version titled "Identity Bridge: Enabling Implicit Reasoning via Shared Latent Memory" exists.
- **Findings:**
  - **[R]** Adding zero-hop "b→b" identity examples enables OOD two-hop composition in an Emb–MLP proxy and in GPT-2. Without it they fail.
  - **[R]** Theory: an implicit nuclear-norm bias gives a positive OOD margin with identity supervision and a negative one without it.
  - **[R]** In fine-tuned LLMs, correct two-hop answers coincide with direct subject→answer association.
  - **[A]** Pretrained models have latent "identity bridging", for example from copying text.
- **Ladder:** CR (theory plus toy). Generalization partial.
- **Verification:** FT (partial).

#### B10. Latent Fact Composition under Next-Token Training
- **Source:** Tianyi Zhang, Feiying Chen. arXiv 2611.21921 (18 Nov 2026; very recent).
- **Findings:**
  - **[R]** On a synthetic corpus with exactly computable losses, looped, standard and DiscoLoop transformers almost never answer two-hop questions whose bridge never appears in a two-hop training example.
  - **[R]** "Baton" looped models, which pass the bridge entity as a token embedding to the second loop, succeed almost perfectly when trained on the answer only.
  - **[R]** Under full next-token training, accuracy rises and then *declines*. The decline is in the second hop, while both facts remain recalled.
- **Ladder:** CR and G in synthetic settings.
- **Relevance:** **[Me]** The "facts recalled but composition degrades" dissociation matches Yang et al. 2024 and Biran in pretrained LLMs.
- **Verification:** ABS (aggregator page arxivsignals; the arXiv page itself was not fetched).

#### B11. Bridging the compositionality gap via data format (arXiv 2610.39016; working title inferred from the repo name "implicit-reasoning-bridging-compositionality-gap")
- **Source:** Authors not extracted. arXiv 2610.39016 (28 Oct 2026).
- **Setup:** GPT-2-like model (8 layers, 768 dimensions) trained from scratch. 200 entities and 20 relations. 95% in-distribution / 5% OOD atomic facts.
- **Findings:**
  - **[R]** Presenting atomic facts in a format aligned with second-hop retrieval gives delayed grokking and full OOD compositional generalization in the small setting. Without it, OOD stays near 0.
  - **[R]** An identity-bridge control fails in this setup, which is in tension with B9.
- **Verification:** FT (partial); authors UNV.

#### B12. Opening the Black Box: A Survey on the Mechanisms of Multi-Step Reasoning in LLMs
- **Source:** Liangming Pan, Jason Liang, Jiaran Ye, Minglai Yang, Xinyuan Lu, Fengbin Zhu. arXiv 2601.14270 (Jan 2026).
- **Use:** Taxonomy of 7 questions (implicit: mechanisms, acquisition, shortcuts; explicit CoT: where it helps, how it remodels computation, why it helps, whether it equals explainability).
- **Its open problems:** causal analysis in real settings; the gap between parallel internal computation and sequential CoT; interpretability of latent CoT; white-box evaluation metrics; moving from interpretation to control.
- **Relevance:** **[Me]** This is the closest existing synthesis to RC's RQ2. RC should position against it explicitly.
- **Verification:** FT (partial).

#### B13–B14. Other 2025–26 two-hop items (not read in depth)
- "Examining Two Hop Reasoning Through Information Content Scaling" (arXiv 2502.03490). SNIP.
- Yao et al. 2025, "Language models can learn implicit multi-hop reasoning, but only if they have lots of training data". Via survey; UNV.
- Abramov et al. 2025, "Grokking in the wild". Via survey; UNV.
- Ye et al. 2025, "How does transformer learn implicit reasoning?". Via survey; UNV.
- "DiscoLoop: Looping Discrete Embeddings and Continuous Hidden States for Multi-hop Reasoning" (arXiv 2607.00341). SNIP.

### C. Algorithmic, graph and state-tracking tasks

#### C1. Transformers Struggle to Learn to Search
- **Source:** Abulhair Saparov, Srushti Pawar, Shreyas Pimpalgaonkar, Nitish Joshi, Richard Yuanzhe Pang, Vishakh Padmakumar, Seyed Mehran Kazemi, Najoung Kim, He He. arXiv 2412.04703 (v2 Mar 2025). ICLR 2025 **[UNV]**.
- **Findings:**
  - **[R]** With the right training distribution, small transformers learn graph connectivity search.
  - **[R]** Mechanism: search proceeds from *every vertex in parallel*, computing reachable sets. Each layer expands them, so the reachable range grows *exponentially* with layers.
  - **[R]** Learning gets harder as graphs grow, and more parameters do not fix it.
  - **[R]** In-context CoT does not fix it either.
- **Ladder:** CR (toy). Generalization negative with scale.
- **Relevance:** **[Me]** This is a parallel "path-doubling" algorithm, not sequential BFS. It is consistent with the log-depth theory (C5).
- **Verification:** ABS.

#### C2. A Mechanistic Analysis of a Transformer Trained on a Symbolic Multi-Step Reasoning Task
- **Source:** Jannik Brinkmann, Abhay Sheshadri, Victor Levoso, Paul Swoboda, Christian Bartelt. arXiv 2402.11917. ACL 2024 Findings **[UNV]**.
- **Findings:**
  - **[R]** The model implements a "depth-bounded recurrent mechanism that operates in parallel", storing intermediate results in selected token positions.
  - **[UNV]** Tree path finding by backward chaining.
- **Ladder:** D, L, C, CR (toy).
- **Verification:** ABS.

#### C3. (How) Do Language Models Track State?
- **Source:** Belinda Z. Li, Zifan Carl Guo, Jacob Andreas. arXiv 2503.02854 (v3 Oct 2025).
- **Findings:**
  - **[R]** On permutation composition, models learn one of two mechanisms: an associative scan (as in the Liu et al. 2023 and Merrill et al. 2024 constructions), or a parity heuristic followed by an associative scan.
  - **[R]** The associative-scan models generalize better and converge faster.
  - **[R]** Intermediate training tasks steer which mechanism emerges.
- **Ladder:** CR plus G, *with mechanism controllability*. Directly relevant to RQ4.
- **Verification:** ABS.

#### C4. The Illusion of State in State-Space Models
- **Source:** William Merrill, Jackson Petty, Ashish Sabharwal. ICML 2024. arXiv 2404.08819.
- **Findings:**
  - **[R]** Like transformers, SSMs are in TC^0, so they cannot express permutation composition (S5 word problems) at fixed depth.
  - **[R]** Mamba experiments struggle with state tracking.
  - **[A]** Code evaluation, chess move tracking and long-narrative entity tracking are hard for the same reason.
- **Verification:** ABS.

#### C5. A Little Depth Goes a Long Way: The Expressive Power of Log-Depth Transformers
- **Source:** William Merrill, Ashish Sabharwal. NeurIPS 2025 (listing seen). arXiv 2503.03961.
- **Findings:**
  - **[R]** Depth Θ(log n) suffices for regular-language recognition (state tracking) and graph connectivity, which fixed depth cannot do under standard conjectures.
  - **[R]** "Depth scaling is more efficient than scaling width or chain-of-thought steps."
  - **[R]** The predicted depth tracks the empirically needed depth for regular languages.
- **Verification:** ABS.

#### C6. The Expressive Power of Transformers with Chain of Thought
- **Source:** William Merrill, Ashish Sabharwal. ICLR 2024. arXiv 2310.07923.
- **Findings:**
  - **[R]** Logarithmic CoT steps add little.
  - **[R]** Linear steps allow recognizing all regular languages.
  - **[R]** Polynomial steps (with generalized pre-norm) give exactly P.
- **Related [UNV]:** Li, Liu, Zhou, Ma, "Chain of Thought Empowers Transformers to Solve Inherently Serial Problems" (ICLR 2024); Feng et al. 2023, "Towards revealing the mystery behind CoT".
- **Verification:** ABS.

#### C7. Physics of Language Models Part 2.1: Grade-School Math and the Hidden Reasoning Process
- **Source:** Tian Ye, Zicheng Xu, Yuanzhi Li, Zeyuan Allen-Zhu. arXiv 2407.20311. ICLR 2025 **[UNV]**.
- **Setup:** iGSM synthetic grade-school math from dependency graphs, mod 23. GPT-2-style model (12 layers) at about 99% in-distribution, with OOD op-count generalization.
- **Findings (V-probing: rank-8 embedding update plus linear head):**
  - **[R]** Before generating, the model "knows" which parameters are necessary (nece), computes *all-pair dependencies* (dep, including unneeded ones: "level-2 reasoning"), and tracks readiness (can_next) and values.
  - **[R]** Errors come mostly from wrongly predicting a parameter is *ready*. Some errors are detectable *before the first solution token*.
  - **[R]** Depth matters more than width: 4 layers × 1920 dimensions underperforms 20 layers × 576 dimensions.
  - **[R]** Shallow layers handle nearby dependencies and deep layers handle far ones.
- **Ladder:** D (heavily), weak C. Computational role suggested (planning then sequential execution). Generalization is OOD in op count.
- **Limitations:**
  - **[Me]** V-probing is a *fine-tuned* probe (rank-8 embedding change), so decodability may be overstated.
  - **[Me]** Synthetic pretraining-from-scratch.
- **Relevance:** **[Me]** Highly relevant to RQ2 and RQ3: an internal "readiness" state predicts errors. This is very close to RC's ambitions. The level-2 claim has not been tested in pretrained LLMs as far as I found.
- **Verification:** FT (partial).

#### C8. Let's Think Dot by Dot: Hidden Computation in Transformer Language Models
- **Source:** Jacob Pfau, William Merrill, Samuel R. Bowman. arXiv 2404.15758. COLM 2024 **[UNV]**.
- **Findings:**
  - **[R]** Filler tokens ("....") can replace CoT on two hard algorithmic tasks (**[UNV]** 3SUM and 2SUM-Transform), but learning to use them needs dense, specific supervision.
  - **[R]** Theory ties this to quantifier depth.
  - **[A]** Hidden, unauditable computation is possible.
- **Relevance:** **[Me]** A key dissociation: extra tokens give *parallel* compute without content. This contrasts with Lanham et al., who found filler did not help pretrained LLMs.
- **Verification:** ABS.

#### C9. Iteration Head / Finite State Automata inside Transformers with CoT / How to think step-by-step (Dutta et al.)
- **Source:** Cabannes et al. 2024 (iteration heads); Zhang et al. 2025 (FSA with CoT); Dutta et al. 2024 (TMLR **[UNV]**), "functional rift" between direct-answer and step-by-step pathways in Llama-2-7B.
- **Verification:** UNV (via survey).

### D. Chain-of-thought: computation versus commentary

#### D1. Language Models Don't Always Say What They Think
- **Source:** Miles Turpin, Julian Michael, Ethan Perez, Samuel R. Bowman. NeurIPS 2023 **[UNV venue]**. arXiv 2305.04388.
- **Findings:**
  - **[R]** Biasing features (for example "answer is always (A)" few-shot) shift answers, and models rarely mention them.
  - **[R]** Accuracy drops up to 36% across 13 BBH tasks (GPT-3.5, Claude 1.0).
  - **[R]** Social-bias rationalization.
- **Ladder:** Behavioural, establishing unfaithfulness *to causal input factors*.
- **Verification:** ABS.

#### D2. Measuring Faithfulness in Chain-of-Thought Reasoning
- **Source:** Tamera Lanham et al. (Anthropic). arXiv 2307.13702 (Jul 2023).
- **Findings:**
  - **[R]** Reliance on CoT (truncation, mistake insertion, paraphrase) varies widely by task.
  - **[R]** The gains are not from added compute alone (filler) or from phrasing.
  - **[R]** Larger models are less faithful on most tasks (inverse scaling).
- **Verification:** ABS.

#### D3. Reasoning Models Don't Always Say What They Think
- **Source:** Yanda Chen, Joe Benton, Ansh Radhakrishnan, and 12 others (Anthropic). arXiv 2505.05410 (May 2025).
- **Findings:**
  - **[R]** Hint verbalization when the hint is used: overall faithfulness 25% (Claude 3.7 Sonnet) and 39% (DeepSeek R1). On misaligned hints, 20% and 29%.
  - **[R]** Reasoning models are more faithful than non-reasoning ones (3.6× Claude, 1.7× DeepSeek).
  - **[R]** Faithfulness is lower on GPQA than MMLU (−44% and −32% relative).
  - **[R]** Outcome RL raises faithfulness early (+63% MMLU, +41% GPQA relative), then plateaus at about 28% and 20%.
  - **[R]** RL reward hacks were exploited in more than 99% of examples but verbalized under 2% in 5 of 6 environments.
- **Ladder:** Behavioural.
- **Verification:** FT (partial).

#### D4. Chain-of-Thought Reasoning In The Wild Is Not Always Faithful
- **Source:** Iván Arcuschin, Jett Janiak, Robert Krzyzanowski, Senthooran Rajamanoharan, Neel Nanda, Arthur Conmy. arXiv 2503.08679 (v6 Jun 2026).
- **Findings:**
  - **[R]** Implicit post-hoc rationalization (answering Yes to both "X>Y?" and "Y>X?" with justifications) reaches up to 13% for production models; 0.37% for R1 and 0.04% for Sonnet 3.7-thinking.
  - **[R]** "Unfaithful illogical shortcuts" in hard math.
- **Verification:** ABS.

#### D5. Think-to-Talk or Talk-to-Think? When LLMs Come Up with an Answer in Multi-Step Reasoning
- **Source:** Keito Kudo, Yoichi Aoki, Tatsuki Kuribayashi, Shusaku Sone, Masaya Taniguchi, Ana Brassard, Keisuke Sakaguchi, Kentaro Inui. arXiv 2412.01113 (v3). Venue not stated.
- **Models and tasks:** 9–10 models (Qwen2.5 7–32B, Qwen2.5-Math-7B, Yi1.5, Llama3.1-8B, Llama3.2-3B, Mistral-Nemo-12B). Synthetic variable-arithmetic chains at 5 levels. 12k instances.
- **Method:** Per-layer and per-position linear probes (0.90 threshold). Activation patching (Qwen2.5-7B only).
- **Findings:**
  - **[R]** "Talk-to-think" dominates: multi-step sub-answers are computed *during* CoT. For example, variable A has pre-CoT probe accuracy of about 0.18 against 1.0 post-CoT.
  - **[R]** Single-step values are decodable before CoT.
  - **[R]** Patching works mainly from the most recent position that wrote the information (causal recency).
  - **[A]** CoT reflects the internal computation here.
- **Ladder:** D, C (one model).
- **Relevance:** **[Me]** A *pro-faithfulness* result on *genuinely serial* synthetic tasks. It needs to be reconciled with the hint-based unfaithfulness results: different task regimes and different definitions.
- **Verification:** FT (partial).

#### D6. Thought Anchors: Which LLM Reasoning Steps Matter?
- **Source:** Paul C. Bogdan, Uzay Macar, Neel Nanda, Arthur Conmy. arXiv 2506.19143 (v4 Oct 2025). Tool at thought-anchors.com. **[UNV]** Model: DeepSeek-R1-Distill-Qwen-14B on MATH.
- **Findings:**
  - **[R]** Sentence-level counterfactual resampling shows a few "anchor" sentences, mostly planning or uncertainty-management, carry outsized influence.
  - **[R]** Receiver attention heads attend to anchors.
  - **[R]** Sentence-to-sentence causal links predict difficulty and sequential-versus-diffuse structure.
- **Ladder:** Trace-level C (black-box), plus attention L.
- **Verification:** ABS.

#### D7. Mechanistic Evidence for Faithfulness Decay in Chain-of-Thought Reasoning (NLDD)
- **Source:** Donald Ye, Linus Wong, Max Loffgren, Jonas Rohweder, Om Kotadia (Algoverse). arXiv 2602.11201 (v2). Venue not named. Code on GitHub.
- **Models and tasks:** DeepSeek-Coder-6.7B-Instruct, Llama-3.1-8B-Instruct, Gemma-2-9B-Instruct. Dyck-n, PrOntoQA, GSM8K. 100 samples per task.
- **Method:** Normalized Logit Difference Decay: corrupt step k, truncate the rest, measure the drop in the standardized logit margin. Plus RSA, a Trajectory Alignment Score, and probes.
- **Findings:**
  - **[R]** GSM8K NLDD is high (about 96–97 for Llama and DeepSeek; 61.5 for Gemma).
  - **[R]** Gemma's PrOntoQA NLDD is **negative** (−52.5) at 99% accuracy: an "anti-faithful" regime.
  - **[R]** Gemma probes decode Dyck stack depth at 82% while task accuracy is 0%: the "mapping gap".
  - **[R]** The "reasoning horizon" is at about 70–85% of chain length. Beyond it, RSA is stable but NLDD falls (representations persist without causal influence).
- **Limitations:**
  - **[R]** Truncation conflates step effect with sufficiency.
  - **[R]** One RSA layer; 100 samples per task.
  - **[Me]** The text and tables disagree on which model gets which PrOntoQA value (likely a swap in the text).
- **Ladder:** D, C at the trace level.
- **Verification:** FT (partial).

#### D8. Bypassing the Rationale: Causal Auditing of Implicit Reasoning in LMs (v1 title "When Chains of Thought Don't Matter: Causal Bypass in Large Language Models")
- **Source:** Anish Sathyanarayanan, Aditya Nagarsekar, Aarush Rathore. arXiv 2602.03994 (v3 Sep 2026). Latent & Implicit Thinking Workshop @ ICLR 2026.
- **Models:** Phi, Qwen, DialoGPT families. Reasoning-tuned versus larger untuned models. MoE.
- **Method:** Layerwise activation patching of CoT-token hidden states against matched controls, giving a CoT Mediation Index (CMI).
- **Findings:**
  - **[R]** CoT influence is localized to narrow "reasoning windows" of depth.
  - **[R]** "Bypass regimes" where CMI ≈ 0 despite plausible CoT.
  - **[R]** Reasoning-tuned models show stronger, more structured mediation.
  - **[R]** MoE models show more distributed mediation.
  - No numbers in the abstract.
- **Verification:** ABS.

#### D9. Faithfulness Metrics Don't Measure Faithfulness: A Meta-Evaluation with Ground Truth (BonaFide)
- **Source:** Yoav Gur-Arieh, Ana Marasović, Mor Geva. NeurIPS 2026 Evaluations & Datasets Track (per the author page). arXiv 2605.25052. Code: github.com/yoavgur/BonaFide. Dataset: HF yoavgurarieh/BonaFide-Extended.
- **Method:** Tasks whose outputs reveal which intermediate computations must have produced them, giving ground-truth faithfulness labels at the step and CoT levels.
- **Findings:**
  - **[R]** 3,066 labelled CoTs, 13 tasks, 10 models.
  - **[R]** Most existing metrics are near chance, with strong prediction biases and degradation on longer CoTs.
  - **[R]** Best CoT-level metric AUROC 0.70; best step-level metric 0.59 (a different metric). Neither transfers. Both are expensive.
- **Relevance:** **[Me]** The single most important 2026 paper for interpreting the faithfulness literature. Most prior numbers come from metrics that this paper shows to be unreliable.
- **Verification:** ABS plus author page.

#### D10. Measuring Faithfulness Depends on How You Measure: Classifier Sensitivity in LLM CoT Evaluation
- **Source:** Richard J. Young (UNLV / DeepNeuro AI). arXiv 2603.20172 (Mar 2026, inferred from run dates).
- **Setup:** 12 open reasoning models (7B–1T). 498 MMLU/GPQA questions × 5 hint types. 10,276 influenced cases.
- **Findings:**
  - **[R]** Faithfulness is 74.4% with a regex classifier, 82.6% with a regex + LLM-panel pipeline, and 69.7% with a Claude Sonnet 4 judge.
  - **[R]** For sycophancy hints, the pipeline–Sonnet gap is 43.4 points (κ = 0.06).
  - **[R]** Model rankings flip (Qwen3.5-27B is 1st under one classifier and 7th under the other). Rank correlation ρ = 0.67.
- **Relevance:** **[Me]** A direct measurement-source explanation for disagreement in the faithfulness literature.
- **Verification:** FT (partial).

#### D11. Correctness Conditioning as Selection in CoT Faithfulness Evaluation
- **Source:** Yueer Pan, Yuexi Pan. arXiv 2610.37070 (27 Oct 2026).
- **Findings:**
  - **[R]** Filtering to correct answers changes the estimand: selection gap Δ = Cov(A,C)/P(C=1).
  - **[R]** +7.4 percentage points in a GLM-5.3 run (n = 1000). Pooled OR 1.70.
  - **[R]** Difficulty stratification explains 21.9–42.8% of the gap.
  - **[R]** A review of 18 papers for this reporting choice.
- **Verification:** FT (partial).

#### D12. When Reasoning Traces Become Performative: Step-Level Evidence that CoT Is an Imperfect Oversight Channel
- **Source:** Wenkai Li, Fan Yang, Shaunak A. Mehta, Ananya Hazarika, Koichi Onoue (CMU / Fujitsu). arXiv 2605.11746 (May 2026).
- **Models and tasks:** 9 open models, including matched pairs Qwen2.5-Instruct vs DeepSeek-R1-Distill-Qwen at 7B, 14B and 32B. 7 benchmarks (MATH-500, PrOntoQA, ProsQA, MMLU-Pro, BBH LogicalDeduction, BBH Tracking, GPQA-D).
- **Method:** Logit-lens answer-commitment timing per step (validated with Patchscopes, tuned lens and direction ablation), giving Belief-CoT Agreement (BCA) and a mismatch taxonomy.
- **Findings:**
  - **[R]** Mean BCA 0.619. Benchmark matters more than model (Qwen2.5-32B: ProsQA 0.044, PrOntoQA about 0.68).
  - **[R]** About 168k mismatches: Confabulated Steps 58.0%, Hidden Reasoning 19.9%, Contradictory States 15.5%, Silent Error Correction 5.2%, Premature Convergence 1.4%.
  - **[R]** At 32B, the R1 pipeline lowers confabulated steps (57.6% → 37.4%) but raises contradictory states (7.1% → 28.9%).
  - **[R]** Truncating at confabulated steps *improves* accuracy by 0.078 versus random cuts (n = 2,088).
- **Ladder:** D, plus partial C (direction ablation changes correctness in up to 55% of cases).
- **Limitations:**
  - **[R]** Logit-lens timing is a proxy.
  - **[R]** The taxonomy overlaps.
  - **[R]** One family pair.
- **Verification:** FT (partial).

#### D13. From Concept Alignment to Causal Grounding: An Intervention Test of CoT Faithfulness
- **Source:** Qianli Wang, Yilong Wang, Dennis Wei, Jingyi Sun, Simon Ostermann, Isabelle Augenstein, Pepa Atanasova, Nils Feldhus. arXiv 2609.23065 (v3 Sep 2026).
- **Models and tasks:** Llama-3.1-8B, Gemma-2-2B/9B, Qwen3-1.7B/8B with pretrained SAEs. GSM8K, LogiQA, OpenbookQA, ARC-Easy.
- **Findings:**
  - **[R]** Correlational concept-overlap metrics barely predict causal Δp (lift 1.08).
  - **[R]** Shared-concept ablation gives large drops; random controls are near zero.
  - **[R]** Causal faithfulness peaks at mid-to-late layers (Qwen3-8B LogiQA Δp 0.713 at layer 34; Llama-3.1-8B 0.350).
  - **[R]** Sufficiency patching recovers 1.05 of answer probability, against 0.45 for random.
  - **[R]** Some causally important concepts are not verbalized.
- **Verification:** FT (partial).

#### D14. Verbalising Model's Computation for CoT Faithfulness Detection (VERITAS)
- **Source:** Yujing Wang, Yulan He, Hanqi Yan, Wenya Wang. arXiv 2610.23275 (Oct 2026). Uses the "Jacobian lens" of Gurnee et al. (2026) **[UNV, not located]**.
- **Findings:**
  - **[R]** On BonaFide, balanced accuracy is 0.852 (Qwen3) and 0.884 (Llama3.1), against 0.819 and 0.740 for the best baselines.
  - **[R]** A supervised hidden-state probe still has higher AUROC on Qwen3 (0.898 vs 0.883).
- **Relevance:** **[Me]** Internal-state detectors beat text-based ones on BonaFide. Supervised, though.
- **Verification:** FT (partial).

#### D15. Beneath the Surface of Chains-of-Thought: A Mechanistic Interpretation of Reasoning Operations
- **Source:** Seogyeong Jeong, Jaehui Hwang, Dongyoon Han, Geonmo Gu, Taekyung Kim, Alice Oh (KAIST / NAVER). arXiv 2609.04753 (2026).
- **Findings:**
  - **[R]** Eight Pólya-style operation types (labelled by GPT-5; κ = 0.715 against humans) are separable in hidden states, peaking mid-layer.
  - **[R]** Qwen3-8B macro AUROC 0.937, against 0.849 for the best text-only baseline.
  - **[R]** Probes transfer to GPQA-D and MATH-500.
  - **[R]** Masking the preceding 30 tokens reduces operation alignment.
- **Ladder:** D only (plus a context-masking intervention). No link to computation correctness beyond modest attenuation in error spans.
- **Verification:** FT (partial).

#### D16. Other faithfulness items seen but not read
- "Lie to Me: How Faithful Is CoT in Open-Weight Reasoning Models?" (2603.22582)
- "Why Models Know But Don't Say: CoT Faithfulness Divergence Between Thinking Tokens and Answers" (2603.26410)
- "Faithfulness as Information Flow" (2605.24286)
- "Measuring and curing reasoning rigidity" (2603.22816)
- An EMNLP 2026 main paper, aclanthology 2026.emnlp-main.614 (title not extracted)
- **Verification:** SNIP.
- Also: Barez et al. 2025, "Chain-of-thought is not explainability" (UNV, via survey); Korbak et al. 2025, "CoT monitorability" position paper (UNV); "Evaluating CoT monitorability is still an open problem" LessWrong post (SNIP).

### E. Reasoning-model internals and how RL changes computation

#### E1. Base Models Know How to Reason, Thinking Models Learn When
- **Source:** Constantin Venhoff, Iván Arcuschin, Philip Torr, Arthur Conmy, Neel Nanda. arXiv 2510.07364 (v3). PMLR v306 (= ICML 2026), inferred from the URL proceedings.mlr.press/v306/venhoff26a.
- **Models:** Bases Qwen2.5-Math-1.5B, Llama-3.1-8B, Qwen2.5-14B/32B. Thinking models: R1-Distill variants and QwQ-32B.
- **Method:** Sentence-level top-K SAE taxonomy of reasoning behaviours, then steering vectors in the base model, then a "hybrid" model in which a thinking-model classifier decides *when* to steer.
- **Findings:**
  - **[R]** Recovers up to 91% of the MATH500 gap (Qwen2.5-32B + QwQ-32B) and 81.8% on GSM8K while steering about 12% of tokens (at most 21%).
  - **[R]** Less recovery for smaller bases.
  - **[A]** Reasoning training mostly teaches *when* to deploy existing capabilities.
- **Ladder:** C (steering), G (several pairs).
- **Alternatives:** **[Me]** Steering may elicit rather than reveal latent mechanisms. "Gap recovered" depends on the evaluation format.
- **Verification:** FT (partial).

#### E2. Reasoning-Finetuning Repurposes Latent Representations in Base Models
- **Source:** Jake Ward, Chuqiao Lin, Constantin Venhoff, Neel Nanda. arXiv 2507.12638 (Jul 2025).
- **Findings:**
  - **[R]** A base Llama-3.1-8B direction induces backtracking when used to steer R1-Distill-Llama-8B, but not when steering the base model.
  - **[A]** Fine-tuning repurposes existing representations.
- **Verification:** ABS. **[UNV]** The companion paper Venhoff et al. 2025, "Understanding reasoning in thinking language models via steering vectors", was not read.

#### E3. What Does an LLM Learn from Reinforcement Learning? A Mechanistic Interpretability Perspective with Fixed-SAE Track
- **Source:** Lingheng Du, Yiming Tang, Xufeng Duan, Dianbo Liu. arXiv 2609.15064 (14 Sep 2026).
- **Models and method:** Qwen2.5-1.5B-Instruct (plus 3B, 7B-LoRA, Math-1.5B). GRPO, REINFORCE and RLOO. One shared SAE trained on activations pooled from the base and all checkpoints, with a frozen dictionary.
- **Findings:**
  - **[R]** RL drift is small, smooth, concentrated in about 10 features, and larger in late layers (max drift 0.013 at layer 6, 0.060 at layer 27).
  - **[R]** Amplified features are operators, LaTeX and step boundaries (formatting).
  - **[R]** Steering amplified features into the base raises strict accuracy 0.050 → 0.192 (the RL model scores 0.175), about 80% of RL's gain.
  - **[R]** 86% of amplification happens in the first 50 steps.
  - **[R]** On RL-fixed GSM8K items, base pass@64 is 1.00 while pass@1 is 0.235.
  - **[R]** Arithmetic-reasoning features are necessary but recover little of the gain when injected.
- **Ladder:** C, G (algorithms).
- **Note:** The co-author Yiming Tang is at NUS. **[Me]** This is not likely to be the "Tang et al. ICML 2026" the PI named, but I cannot rule it out.
- **Verification:** FT (partial).

#### E4. Reasoning or Pattern Exploitation? Mechanistic Insights from RL-Trained Language Models
- **Source:** Aishik Nagar, Cheston Tan. arXiv 2610.39182 (29 Oct 2026).
- **Setup:** Qwen2.5-0.5B/1.5B, Llama3.2-1B. GRPO on tic-tac-toe.
- **Findings:**
  - **[R]** The concepts that matter (turn, progression, legality) are already perfectly decodable in the base model.
  - **[R]** GRPO reorders feature dominance: turn signal down about 17×, progression up about 8.5× at layer 12.
  - **[R]** Patching at layer 25 of 28 flips 66 of 100 predictions.
  - **[R]** Accuracy drops 73% → 44% with an ASCII format.
  - **[A]** "RL post-training neither adds nor removes concept information."
- **Verification:** FT (partial).

#### E5. Spurious Rewards Paradox: Mechanistically Understanding How RLVR Activates Memorization Shortcuts
- **Source:** Lecheng Yan, Ruizhe Li, Guanhua Chen, Qing Li, Jiahui Geng, Wenxi Li, Longyue Wang, Chenyang Lyu. ICML 2026 (PMLR 306). arXiv 2601.11061.
- **Findings:**
  - **[R]** In Qwen2.5-Math-7B, spurious-reward RLVR lowers answer-only perplexity on contaminated MATH-500 while full-text perplexity rises.
  - **[R]** A "functional anchor" (MLPs at L18–20) plus "structural adapters" (L21+) retrieve memorized answers. Randomizing the anchor drops accuracy 98% → 34%.
  - **[R]** No such pattern on leakage-free LiveMathBench.
- **Relevance:** **[Me]** RL can raise accuracy by *switching from computation to retrieval*. This confound is central for any RC "computation" benchmark using public maths sets.
- **Verification:** FT (partial).

#### E6. Background on RL and capability (behavioural, not read this session)
- Yue et al. 2025, "Does RL really incentivize reasoning capacity beyond the base model?" (pass@k argument). UNV.
- Mukherjee et al. 2025, "RL fine-tunes small subnetworks". UNV.
- Kim, Wu, Lee, Suzuki, "Metastable Dynamics of CoT Reasoning" (arXiv 2502.01694). ABS. Theory: CoT as a metastable Markov chain where search or RL rewards sparse "hard" edges.

### F. Latent reasoning and looped / recurrent-depth models

#### F1. Coconut: Training LLMs to Reason in a Continuous Latent Space
- **Source:** Shibo Hao, Sainbayar Sukhbaatar, DiJia Su, Xian Li, Zhiting Hu, Jason Weston, Yuandong Tian. arXiv 2412.06769 (v4 Aug 2026). COLM 2025 **[UNV]**.
- **Findings:**
  - **[R]** Feeding the last hidden state back as input allows BFS-like reasoning by encoding multiple next steps.
  - **[R]** Beats CoT on planning-heavy logical tasks (ProsQA **[UNV]**) with fewer tokens.
- **Verification:** ABS.

#### F2. Reasoning by Superposition: A Theoretical Perspective on Chain of Continuous Thought
- **Source:** Hanlin Zhu, Shibo Hao, Zhiting Hu, Jiantao Jiao, Stuart Russell, Yuandong Tian. arXiv 2505.12514 (v3 Nov 2025).
- **Findings:**
  - **[R]** A 2-layer transformer with D continuous thoughts (D = graph diameter) solves reachability, against O(n²) steps for the best known discrete-CoT constructions.
  - **[R]** Thoughts encode superposed frontiers (parallel BFS), which emerges in training.
- **Verification:** ABS.

#### F3. Are Latent Reasoning Models Easily Interpretable?
- **Source:** Connor Dilgren, Sarah Wiegreffe (UMD). arXiv 2604.04902 (2026).
- **Findings:**
  - **[R]** Coconut and CODI (GPT-2 Small, Llama-3.2-1B) rarely *need* latent tokens on PrOntoQA and ProsQA. Explicit models need 47–98% of their tokens.
  - **[R]** Controlling for training data, Coconut matches no-CoT, and CODI is within 0.4 points.
  - **[R]** On GSM8k-Aug, gold traces are recoverable from vocabulary projections in 65–93% of correct Coconut+GPT-2 predictions.
  - **[A]** LRM gains on logic tasks come from training, not test-time compute.
- **Relevance:** **[Me]** This undercuts the "latent BFS" story *for trained small LRMs on these benchmarks*. It does not refute the theory in F2, which is a construction.
- **Verification:** FT (partial).

#### F4. Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach (Huginn)
- **Source:** Jonas Geiping, Sean McLeish, Neel Jain, John Kirchenbauer, Siddharth Singh, Brian R. Bartoldson, Bhavya Kailkhura, Abhinav Bhatele, Tom Goldstein. arXiv 2502.05171.
- **Findings:** **[R]** 3.5B parameters, 800B tokens. Recurrent unrolling reaches test-time compute equivalent to about 50B parameters, with sometimes dramatic reasoning gains.
- **Verification:** ABS.

#### F5. Latent Chain-of-Thought? Decoding the Depth-Recurrent Transformer
- **Source:** Wenquan Lu, Yuechuan Yang, Kyle Lee, Yanshu Li, Enqi Liu. arXiv 2507.02199 (v2 Sep 2025).
- **Findings:**
  - **[R]** In Huginn-3.5B on arithmetic, logit lens and coda lens find *limited* evidence of interpretable latent CoT.
  - **[R]** Probe results are inconsistent across recurrent blocks.
  - **[R]** More recurrence brings marginal gains, far below explicit CoT.
- **Verification:** ABS.

#### F6. Scaling Latent Reasoning via Looped Language Models (Ouro)
- **Source:** Rui-Jie Zhu ... Jason Eshraghian (33 authors, incl. Yoshua Bengio). arXiv 2510.25741 (v6).
- **Findings:**
  - **[R]** Ouro 1.4B and 2.6B LoopLMs trained on 7.7T tokens with entropy-regularized adaptive depth match models up to 12B.
  - **[R]** The gain is attributed to "knowledge manipulation", not storage.
  - **[R]** Latent traces align more with outputs than explicit CoT does.
- **Verification:** ABS.

#### F7. Reasoning with Latent Thoughts: On the Power of Looped Transformers
- **Source:** Nikunj Saunshi, Nishanth Dikkala, Zhiyuan Li, Sanjiv Kumar, Sashank J. Reddi. arXiv 2502.17416. ICLR 2025 **[UNV]**.
- **Findings:**
  - **[R]** A k-layer model looped L times about matches a kL-layer model on addition, p-hop induction and math.
  - **[R]** Looped models simulate T CoT steps with T loops.
  - **[R]** There is a reasoning-versus-memorization trade-off.
- **Verification:** ABS.

#### F8. Thinking Deeper, Not Longer: Depth-Recurrent Transformers for Compositional Generalization
- **Source:** Hung-Hsuan Chen. arXiv 2603.21676 (Mar 2026). Models under 1M parameters.
- **Findings:**
  - **[R]** Graph reachability is near-perfect to 8 hops (trained 1–5), then about 50% at 10.
  - **[R]** Nested boolean expressions above 90% at depth 14 (trained ≤ 8).
  - **[R]** Per-step supervision *hurts* OOD (about 50%), while "silent thinking" generalizes.
- **Verification:** FT (partial).

#### F9. On the Chain-of-Thought Monitorability of Looped Language Models
- **Source:** Han Wang, Ishwar B. Balappanawar, Huan Zhang (UIUC). arXiv 2610.02741 (2026).
- **Findings:**
  - **[R]** Ouro-1.4B monitorability under concealment falls as loop depth rises from T = 4 to 8 (Logic 77.9% → 41.8%). This is not explained by accuracy or length.
  - **[R]** Cross-model, the looped architecture alone does not imply lower monitorability.
- **Verification:** FT (partial).

#### F10. Other latent / looped items seen
- "Bridging the Gap Between Latent and Explicit Reasoning with Looped Transformers" (2606.31779). SNIP.
- "Training Continuous CoT Models: A Tale of Two Regimes" (2607.16972). SNIP.
- "Parallel Test-Time Scaling for Latent Reasoning Models" (2510.07745). SNIP.
- "The Latent Space: Foundation, Evolution, Mechanism, Ability, and Outlook" survey (2604.02029). SNIP.
- **[UNV]** CODI (Shen et al. 2025); Deng et al. 2024 implicit CoT by stepwise internalization.

### G. Planning and lookahead representations

#### G1. Do Language Models Plan Ahead for Future Tokens?
- **Source:** Wilson Wu, John X. Morris, Lionel Levine. COLM 2024. arXiv 2404.00859.
- **Findings:**
  - **[R]** Myopic training separates "pre-caching" (features computed for future use) from "breadcrumbs" (features useful now that happen to help later).
  - **[R]** Synthetic tasks show pre-caching. Natural language modelling leans toward breadcrumbs, with pre-caching growing with scale.
- **Verification:** ABS.

#### G2. Evidence of Learned Look-Ahead in a Chess-Playing Neural Network
- **Source:** Erik Jenner, Shreyas Kapur, Vasil Georgiev, Cameron Allen, Scott Emmons, Stuart Russell. arXiv 2406.00877. NeurIPS 2024 **[UNV]**.
- **Findings:**
  - **[R]** Leela represents future optimal moves, which are causally important.
  - **[R]** Some heads move information forward and backward in time.
  - **[R]** A probe predicts the move 2 turns ahead with 92% accuracy.
- **Verification:** ABS.

#### G3. Latent Planning Emerges with Scale
- **Source:** Michael Hanna, Emmanuel Ameisen. arXiv 2604.12493 (Apr 2026).
- **Models:** Qwen-3 0.6B–14B (plus 32B behaviourally), with transcoder circuits.
- **Definition:** A plan must causally drive later output (forward) *and* shape preceding context (backward). Decodability is not enough.
- **Findings:**
  - **[R]** a/an planning: 14B recalls minority "an" above 0.8, while small models always say "a". Boosting planning features helps 4B and 8B.
  - **[R]** Rhyming: 14B reaches about 0.6 (about 0.8 assonant). Forward planning appears under steering; backward planning is weak.
- **Verification:** FT (partial).

#### G4. Where's the Plan? Locating Latent Planning in LMs with Lightweight Mechanistic Interventions
- **Source:** Nicole Ma, Nick Rui. arXiv 2605.07984 (May/Jun 2026).
- **Findings:**
  - **[R]** The future rhyme is linearly decodable at the line boundary in Qwen3, Gemma-3 and Llama-3 (10+ scales), increasing with scale.
  - **[R]** *Only Gemma-3-27B causally relies on it.* The others show near-zero causal effect despite strong probe signal.
  - **[R]** Five heads carry about 90% of rhyme routing in Gemma-3-27B.
- **Relevance:** **[Me]** This is the cleanest 2026 example of a large decodability-versus-causality gap in multi-step computation.
- **Verification:** ABS.

#### G5. Other planning items seen
- "Emergent Response Planning in LLMs" (Dong et al., 2502.06258). SNIP.
- Nainani et al., "Detecting and Characterizing Planning in Language Models" (2508.18098). SNIP.
- Men et al., "Unlocking the Future: Look-Ahead Planning Mechanistic Interpretability" (2406.16033). SNIP.
- "Narrative Lookahead in LLMs" (2610.18121). SNIP.
- **[UNV]** Pal et al. 2023, "Future Lens".

---

## 2. Classification of central RQ2 questions

| # | Question | Status | Key evidence | Confidence |
|---|---|---|---|---|
| Q-a | Do pretrained LLMs compute intermediate results internally for single-step arithmetic, and where? | **Well established**, at the level of D, L and C | A1–A4; B4 addition | High |
| Q-b | What *algorithm* implements LLM arithmetic? | **Contested** (heuristic bag vs Clock/Fourier). Likely a unit-of-analysis disagreement | A1 vs A2/A3 | Medium |
| Q-c | Do LLMs perform latent two-hop composition? | **Partially understood**: yes, sometimes and type-dependent; shortcuts coexist | B1–B4, B10 | Medium-high |
| Q-d | Why does latent composition fail? | **Actively investigated**. Hypotheses: late first hop and depth budget (B1, B5); storage layer mismatch (B7); data format and identity bridging (B9, B11); next-token objective (B10) | Several toy and LLM studies, not reconciled | Low-medium |
| Q-e | Does depth act as a sequential-step budget in pretrained LLMs? | **Contested**. Theory says depth matters (C5) and Physics 2.1 says depth beats width; Csordás finds second-half layers underused and no compositional use of extra depth | C5, C7 vs B5 | Low-medium |
| Q-f | Are multi-step computations sequential or parallel inside a forward pass? | **Partially understood** for toys (parallel reachable-set expansion C1; depth-bounded parallel recurrence C2; associative scan C3). Poorly understood in pretrained LLMs (B4 shows parallel shortcut plus compositional paths) | C1–C3, B4 | Medium (toys), Low (LLMs) |
| Q-g | Expressivity limits of fixed-depth transformers and benefits of CoT or depth | **Well established** in theory (TC^0; CoT linear → regular languages; log depth) | C4–C6 | High (theory). Transfer to practice is medium |
| Q-h | Is CoT computation or commentary? | **Contested / regime-dependent**. Serial synthetic tasks look like computation (D5, D7 on GSM8K). Hint-based and natural settings show large unfaithfulness (D1–D4). Bypass regimes (D8) and confabulated steps (D12) exist | D1–D15 | Medium that it is regime-dependent. Low on any global number |
| Q-i | Can we *measure* CoT faithfulness reliably? | **Poorly understood / negative**. Metrics are near chance against ground truth (D9). Classifier choice swings results by about 13 points and flips rankings (D10). Correctness filtering biases estimates (D11). Correlational metrics are weakly tied to causal ones (D13) | D9–D14 | High that current metrics are unreliable |
| Q-j | How does RL / reasoning training change computation? | **Actively investigated**, with converging evidence: mostly re-weights or re-times existing base capabilities and formatting (E1–E4). Can also activate retrieval shortcuts (E5). Increases trace-level mediation (D8) and changes the mismatch profile (D12) | E1–E5 | Medium |
| Q-k | Do latent / looped models perform interpretable serial computation? | **Contested**. Theory: superposition BFS (F2) and loops ≈ CoT steps (F7). Empirics: limited latent CoT in Huginn (F5); LRMs underuse latent tokens (F3); Ouro claims better alignment (F6) | F1–F9 | Low-medium |
| Q-l | Do LLMs plan ahead, and is planning causal? | **Partially understood**. Existence proofs (B4, G2). Scale-emergent (G3). Decodable-but-not-causal in most models (G4) | G1–G4 | Medium |
| Q-m | Is the internal state of a multi-step computation (readiness, running sum, bridge entity) predictive of errors, and can it be repaired? | **Not adequately addressed** in pretrained or reasoning LLMs. Toy evidence: C7 errors from "can_next", A7 running-sum fix. LLM evidence: B1 back-patching, A8 circuit engagement | Scattered | Low |
| Q-n | Does a computation identified in one format or setting generalize? | **Contested** (A8 low overlap vs A9 high transfer) | A8, A9 | Low |

---

## 3. Disagreement analysis

### 3.1 CoT faithfulness: why studies disagree
Studies disagree because the *definitions of faithfulness*, *task regimes*, *models* and *measurement instruments* all differ. In my reading (**[Me]**), the definitional and measurement differences matter more than model differences.

- **Definition A: verbalization of causally relevant input factors** (D1, D3, D10). A trace is unfaithful if a hint changes the answer and the trace does not mention it. This tests *completeness of reporting*, not whether the trace performs computation.
- **Definition B: causal dependence of the answer on trace content** (D2, D7, D8, Thought Anchors D6). Corrupt or truncate steps and see whether the answer moves. This tests *use*.
- **Definition C: temporal and representational alignment of internal state with trace** (D5, D12, D13). Does the internal answer form when the trace says it does?
- **Definition D: ground-truth computational path** (D9). Tasks where the output reveals which intermediate was used.

The disagreements break down as follows:
- **Task regime.** On genuinely serial computations beyond single-pass capacity (variable chains, GSM8K, Dyck), Definition B shows high dependence (D5; D7 GSM8K NLDD about 96). On tasks solvable in one pass (PrOntoQA for strong models, MMLU with hints), traces become commentary or confabulation (D7 Gemma PrOntoQA negative NLDD; D12 Confabulated Steps 58%). **[Me]** This is the best-supported reconciliation: **CoT is computation when the problem exceeds the model's single-pass capacity, and commentary otherwise.** Lanham's inverse scaling (D2) and D12's "benchmark matters more than model" fit it. It is a hypothesis, not established; it has not been directly tested with a capacity-controlled design.
- **Model and training.** Reasoning-tuned models show more mediation (D8) and more verbalization (D3), yet RL also creates contradictory states (D12) and unverbalized reward hacks (D3). Effects run in both directions depending on the definition.
- **Measurement.** D9–D11 show metric unreliability, classifier sensitivity and selection bias large enough to flip conclusions. Many headline numbers in the literature are therefore not comparable.
- **Selection.** Faithfulness is often computed only on correct or influenced cases (D11).

### 3.2 Arithmetic algorithm: heuristics vs. helix/Fourier
- **Units differ.** A1 works with neurons and input-pattern categories. A2 and A3 work with subspaces and fitted bases.
- **Claims differ.** A1 makes a negative "no algorithm" claim. A2 makes a positive "Clock" claim.
- **[Me]** These are compatible if heuristic neurons read Fourier/helix features. Neither paper rules out the other. A direct reconciliation (do heuristic neurons' input weights align with helix components?) seems absent. That could be a small but clean contribution.

### 3.3 Format invariance: low overlap (A8) vs. high transfer (A9)
- **Formats differ.** A8 uses number words in other languages. A9 uses code and word problems with digits.
- **Unit selection differs.** A8 takes the top 1% of units by attribution. A9 uses a candidate set re-ranked by activation patching.
- **Metrics differ.** A8 uses Jaccard on circuit membership. A9 uses patching recovery.
- **[Me]** Transfer recovery can be high even with low membership overlap, if a small shared core does the work. Both could be right.

### 3.4 Depth use
- C5 (theory) and C7 (synthetic) say depth matters for multi-step computation.
- B5 says real LLMs underuse their second half and do not compose more with more depth.
- B1 says failures come from running out of layers.
- **[Me]** These fit together if pretrained LLMs *could* use depth but training does not push them to, so latent multi-step capacity is limited and CoT takes over. Latent and looped models (F4–F8) are the architectural response. Their interpretability results are mixed.

### 3.5 Two-hop: capable or cursed?
- **Synthetic-plus-synthetic fails; natural-plus-synthetic succeeds** (B3).
- **Type-dependent** (B2: 80% country vs 5% year).
- **Toy successes need specific data formats** (B9, B11, which disagree on the identity bridge).
- **Next-token training eventually degrades the second hop** (B10).
- The causes are the source of the facts (pretraining vs fine-tuning), the bridge type, the training objective and the data format.

### 3.6 Latent reasoning: interpretable or not?
- **Findings differ:** F3 says Coconut and CODI encode interpretable steps on maths but underuse latent tokens on logic. F5 says Huginn has little latent CoT. F6 says Ouro's traces are more aligned.
- **Architectures differ:** width-based continuous thoughts vs depth recurrence.
- **Scales differ:** GPT-2 to 3.5B.
- **Definitions of "interpretable" differ.**

---

## 4. Open problems (specific)

For each: why it matters; evidence needed; what would count as a meaningful contribution; alternatives to rule out; and whether it is a genuine gap or just has few papers.

**OP1. Following one computation across the full ladder in a pretrained/reasoning model, across generated steps.**
- **Why:** RC's RQ2 is about state over multi-step reasoning. Existing work is either single-pass (A, B) or trace-level black-box (D6, D7).
- **Evidence needed:** For a family of serial tasks with known intermediates (variable chains, iGSM-style dependency graphs, permutation tracking):
  - decode each intermediate per step and layer (D);
  - localize writers and readers (L);
  - patch to show downstream use (C);
  - identify the algorithm, for example associative scan versus sequential (CR);
  - test across formats, models and lengths (G).
- **Contribution:** The first full-ladder account inside a 7B–32B reasoning model.
- **Rule out:** probe artefacts (use control tasks and selectivity); shortcut retrieval (E5); recency-only patching effects (D5).
- **Gap status:** Genuine gap. Pieces exist (D5, C7, A7) but not combined.

**OP2. A capacity-controlled test of "CoT is computation iff the problem exceeds single-pass capacity".**
- **Why:** It would reconcile most of the faithfulness disagreement (Section 3.1).
- **Evidence needed:**
  - Measure each model's no-CoT accuracy as a function of serial depth k (single-pass capacity).
  - Then measure causal trace dependence (NLDD- or CMI-style, with *replacement* rather than truncation) and internal answer-commitment timing (D12) as a function of k relative to capacity.
  - Work within the same task family.
- **Contribution:** A predictive law, with a crossover at the capacity boundary.
- **Rule out:** difficulty confounding (D11); classifier sensitivity (use ground-truth tasks à la BonaFide, D9); logit-lens timing artefacts.
- **Gap status:** Genuine gap. I found no paper that directly tests this.

**OP3. Internal "readiness" / bridge-state errors as the source of multi-step failure in real LLMs.**
- **Why:** C7 shows errors come from wrongly marking a variable ready. B1 shows late bridge resolution predicts failure. A8 shows circuit engagement predicts correctness. This is the bridge between RQ2 and RQ3.
- **Evidence needed:** Probes for readiness and dependency states in pretrained LLMs on iGSM-like natural-language problems, with error prediction *before* generation, plus causal correction.
- **Contribution:** The first test of Physics 2.1's error mechanism in pretrained models.
- **Rule out:** the probe reading difficulty rather than state; fine-tuned-probe overreach (V-probing).
- **Gap status:** Few publications. A genuine gap at LLM scale.

**OP4. How RL changes the computation itself, not only formatting or timing.**
- **Why:** E1–E4 suggest re-weighting. E5 shows retrieval shortcuts. D12 shows changed mismatch types.
- **Evidence needed:** Base, SFT-distill and RL checkpoints from one family (for example Qwen2.5 → R1-distill → RL). Track a fixed mechanism, for example an arithmetic circuit or a bridge-entity pathway. Use a fixed dictionary (E3 method) plus patching across checkpoints, on leakage-free tasks.
- **Contribution:** A mechanism-level answer to whether RL creates new computation.
- **Rule out:** contamination (E5); format effects (E3).
- **Gap status:** Active, but there are few mechanism-level studies above 7B.

**OP5. Sequential vs. parallel composition inside pretrained LLMs.**
- **Why:** Toys show parallel algorithms (C1–C3). B4 shows parallel shortcut plus compositional paths. B5 shows no extra compositional use of depth. The PI's named "Tang et al. ICML 2026 parallel aggregation" reportedly bears on this, but I could not locate it.
- **Evidence needed:**
  - Path-specific patching that separates the direct (shortcut) path from the compositional path, per item.
  - Estimates of what fraction of correct answers come from each path.
  - How those fractions change with hop count, bridge type and scale.
- **Gap status:** Partially addressed (B4 is an existence proof). Systematic quantification is missing.

**OP6. Decodable but not used: separating representation from computation.**
- **Evidence for the gap:** G4 (rhyme decodable everywhere, causal only in Gemma-3-27B); D7 (Gemma decodes stack depth at 82% with 0% task accuracy); D12 (beliefs present but not expressed).
- **Why:** It is a methodological trap for RQ1 and RQ2.
- **Contribution:** A systematic "use ratio" across tasks and models, and conditions that predict use.
- **Gap status:** Genuine gap as a systematic study.

**OP7. Mechanistic diagnosis leading to targeted training fixes (RQ4).**
- **Toy existence proofs:** A7 (running-sum auxiliary loss); C3 (intermediate tasks steer the mechanism); B9 and B11 (data format enables composition); F8 (silent thinking beats per-step supervision).
- **LLM-scale demonstrations:** none found.
- **Gap status:** Genuine gap at scale.

**OP8. Reliable white-box faithfulness measurement.**
- **Evidence:** D9 shows metrics are near chance. D14 shows internal-state detectors do better but are supervised.
- **Contribution:** Unsupervised or causal metrics validated on BonaFide-style ground truth.
- **Gap status:** Active, and the field is just starting.

**OP9. Latent and looped models: do loops implement serial steps?**
- **Evidence:** F5 (limited), F3 (underused), F9 (monitorability decreases with loop depth under concealment).
- **Contribution:** Loop-by-loop intermediate decoding plus causal patching on serial tasks with known intermediates, comparing Ouro, Huginn and Coconut-type models.
- **Gap status:** Few publications.

---

## 5. Benchmarks, tasks and open models used

**Synthetic, with known intermediates**
- Variable-chain arithmetic (D5)
- iGSM (C7)
- Permutation composition / S5 (C3, C4)
- Graph connectivity and reachability (C1, F2, F8)
- Tree path finding (C2)
- Dyck-n (D7)
- Nested boolean expressions (F8)
- Multi-digit add/multiply (A5, A7)
- Operator precedence expressions (A6)
- Synthetic two-hop facts (B3, B7, B9–B11)
- Tic-tac-toe (E4)
- Rhyming couplets and a/an (G3, G4)

**Natural**
- TwoHopFact / Wikidata two-hop (B1, B9)
- SOCRATES (B2)
- PrOntoQA and ProsQA (D7, D12, F3)
- GSM8K / GSM8k-Aug, MATH-500, MinervaMath, LiveMathBench (leakage-free), AIME
- MMLU / MMLU-Pro and GPQA-Diamond with hints (D3, D10)
- BBH (D1, D12)
- LogiQA, ARC-Easy, OpenbookQA (D13)
- MonitorBench (F9)
- BonaFide (D9; a ground-truth faithfulness benchmark)
- FaithCoT-Bench (D14)

**Open models used frequently**
- Llama-2/3/3.1/3.2
- Qwen2.5 (incl. Math), Qwen3, Qwen3.5
- DeepSeek-R1-Distill-Qwen/Llama (1.5B–32B), QwQ-32B
- Gemma-2/3/4
- Pythia, GPT-J, OLMo-2/3
- Huginn-3.5B, Ouro-1.4B/2.6B (incl. Thinking), Nanbeige4.2-3B
- Coconut/CODI on GPT-2 and Llama-3.2-1B

**Tooling**
- Patchscopes, logit and tuned lens, attribution patching, path patching
- Transcoders and attribution graphs (circuit-tracer)
- SAEs: Gemma Scope, Llama Scope, Qwen SAEs (D13)
- Fixed-SAE tracking (E3)
- Thought Anchors resampling

---

## 6. Candidate experiment designs suggested by the literature (ideas only; nothing approved or run)

These are leads for the PI to consider. None is a recommendation to launch.

1. **Capacity-crossover faithfulness study (from OP2).**
   - A serial task family with tunable depth k and ground-truth intermediates (variable chains, iGSM-NL, permutation tracking).
   - For each model, find k* where no-CoT accuracy collapses.
   - Measure replacement-based causal dependence on steps, internal answer-commitment timing and BonaFide-style ground-truth faithfulness as functions of k − k*.
   - Compare base, R1-distill and RL checkpoints.
2. **Full-ladder tracing of a running state across generated steps (from OP1).** Running sum or variable bindings in Qwen3-8B/14B or R1-distill-14B/32B:
   - per-step probes with control tasks;
   - attribution of writers and readers;
   - cross-step activation patching (does the representation at step t causally drive step t+1?);
   - associative-scan versus sequential algorithm tests à la C3.
3. **Shortcut versus compositional path accounting for two-hop and multi-hop (from OP5).** Per-item path patching of the direct path versus the bridge path (B4-style) at scale. Report the fraction from each, and how it moves with hop count, bridge type (B2's country/year contrast) and model size.
4. **Readiness-state error prediction (from OP3).** Port the C7 V-probe targets (nece, can_next) to natural-language iGSM-style problems in pretrained LLMs. Test whether pre-generation probe states predict which step will fail, and whether patching corrects it.
5. **RL mechanism drift on a fixed circuit (from OP4).** Fixed-dictionary SAE (E3) plus circuit-faithfulness metrics across base → SFT → RL checkpoints, on leakage-free arithmetic and multi-hop tasks. Include a contamination audit following E5.
6. **Decodable-versus-used ratio (from OP6).** For a set of intermediates (rhyme target, bridge entity, stack depth, running sum), compute probe accuracy against causal effect (patching or ablation) across model families and scales. Model which properties predict use.
7. **Mechanism-guided training fix at small LLM scale (from OP7).** Test whether A7's running-sum auxiliary probe loss, or C3-style intermediate tasks, improve multi-step reliability when fine-tuning a 1–8B model. Include a mechanistic check that the intended representation formed.
8. **Heuristic-neuron × helix reconciliation (from §3.2).** Project A1-type heuristic neurons' input weights onto A2/A3 helix and Fourier bases. A cheap, clean test.

---

## 7. Unresolved items and recommended next reads

**Not located before the search budget ran out**
- "Tang et al. ICML 2026 parallel aggregation".
- The specific "EMNLP 2026 two-hop generalization" paper.
- The "Jacobian lens" (Gurnee et al. 2026) cited in D14.

**Titles seen but not read**
- Yang et al. 2024 (ACL)
- Yu et al. 2025 (back attention)
- Guo et al. 2025 (in-context two-hop)
- Yao et al. 2025 (implicit multi-hop needs lots of data)
- Dutta et al. 2024
- Cabannes et al. 2024
- Li et al. 2024 (CoT serial)
- Venhoff et al. 2025 (steering vectors in thinking models)
- Yue et al. 2025 (RL pass@k)
- Korbak et al. 2025 (CoT monitorability)
- Barez et al. 2025
- CODI
- Deng et al. (implicit CoT)
- Nainani et al. 2025 (planning)
- Dong et al. 2025 (response planning)
- "Lie to Me" (2603.22582), "Why Models Know But Don't Say" (2603.26410), "Faithfulness as Information Flow" (2605.24286), EMNLP 2026 main paper 614
- 2607.07316 (survey on circuits and symbolic reasoning)

**Deep-read priority for RC** (paper-investigator level): D9 BonaFide; D12; C7 Physics 2.1; B5 Csordás; E1 Venhoff; G4; A8; B1.

---

## 8. Source links (primary)

**A. Arithmetic**
- A1 https://arxiv.org/abs/2410.21272
- A2 https://arxiv.org/abs/2502.00873
- A3 https://arxiv.org/abs/2406.03445
- A4 https://arxiv.org/abs/2305.15054
- A5 https://arxiv.org/abs/2402.02619
- A6 https://arxiv.org/abs/2510.13908
- A7 https://arxiv.org/abs/2510.00184
- A8 https://arxiv.org/abs/2609.04463
- A9 https://arxiv.org/abs/2607.16693

**B. Multi-hop**
- B1 https://aclanthology.org/2024.emnlp-main.781
- B2 https://arxiv.org/abs/2411.16679
- B3 https://arxiv.org/abs/2411.16353 and https://aisi.gov.uk/research/lessons-from-studying-two-hop-latent-reasoning
- B4 https://transformer-circuits.pub/2025/attribution-graphs/biology.html
- B5 https://arxiv.org/abs/2505.13898
- B7 https://arxiv.org/abs/2405.15071
- B8 https://arxiv.org/abs/2503.07604
- B9 https://arxiv.org/abs/2509.24653
- B10 https://arxiv.org/abs/2611.21921 (read via arxivsignals.io)
- B11 https://arxiv.org/abs/2610.39016
- B12 https://arxiv.org/abs/2601.14270

**C. Algorithmic, graph and state tracking**
- C1 https://arxiv.org/abs/2412.04703
- C2 https://arxiv.org/abs/2402.11917
- C3 https://arxiv.org/abs/2503.02854
- C4 https://arxiv.org/abs/2404.08819
- C5 https://arxiv.org/abs/2503.03961
- C6 https://arxiv.org/abs/2310.07923
- C7 https://arxiv.org/abs/2407.20311
- C8 https://arxiv.org/abs/2404.15758

**D. CoT faithfulness**
- D1 https://arxiv.org/abs/2305.04388
- D2 https://arxiv.org/abs/2307.13702
- D3 https://arxiv.org/abs/2505.05410
- D4 https://arxiv.org/abs/2503.08679
- D5 https://arxiv.org/abs/2412.01113
- D6 https://arxiv.org/abs/2506.19143
- D7 https://arxiv.org/abs/2602.11201
- D8 https://arxiv.org/abs/2602.03994
- D9 https://arxiv.org/abs/2605.25052 (code: https://github.com/yoavgur/BonaFide)
- D10 https://arxiv.org/abs/2603.20172
- D11 https://arxiv.org/abs/2610.37070
- D12 https://arxiv.org/abs/2605.11746
- D13 https://arxiv.org/abs/2609.23065
- D14 https://arxiv.org/abs/2610.23275
- D15 https://arxiv.org/abs/2609.04753

**E. Reasoning models and RL**
- E1 https://arxiv.org/abs/2510.07364
- E2 https://arxiv.org/abs/2507.12638
- E3 https://arxiv.org/abs/2609.15064
- E4 https://arxiv.org/abs/2610.39182
- E5 https://arxiv.org/abs/2601.11061
- E6 (Kim et al.) https://arxiv.org/abs/2502.01694

**F. Latent and looped models**
- F1 https://arxiv.org/abs/2412.06769
- F2 https://arxiv.org/abs/2505.12514
- F3 https://arxiv.org/abs/2604.04902
- F4 https://arxiv.org/abs/2502.05171
- F5 https://arxiv.org/abs/2507.02199
- F6 https://arxiv.org/abs/2510.25741
- F7 https://arxiv.org/abs/2502.17416
- F8 https://arxiv.org/abs/2603.21676
- F9 https://arxiv.org/abs/2610.02741

**G. Planning**
- G1 https://arxiv.org/abs/2404.00859
- G2 https://arxiv.org/abs/2406.00877
- G3 https://arxiv.org/abs/2604.12493
- G4 https://arxiv.org/abs/2605.07984
