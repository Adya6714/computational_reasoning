# RQ2-E3: Execution Order Under Premise Permutation

- **Status:** design for PI review. Nothing frozen.
- **Register (29 Nov, Proposed):** DEFER.
- **Novelty (27 Nov):** potentially novel. No causal-timing study found; Zhong et al. 2601.17593 shows DAG structure is decodable, not when nodes are computed.
- **Requires** RQ2-V1 (timing method validated).

## 1. Claim
If supported:
> "With values and dependency graph held fixed and only premise order permuted, the time (layer and token) at which each intermediate is causally computed follows [dependency order / text order / query-driven order]. Writing a chain of thought changes the order to the written order."

If null: "Causal timing tracks text order regardless of dependencies," which means no internal scheduling beyond reading order.

## 2. Research question and hypotheses
**Question:** Does internal computation follow the dependency DAG, the textual order of premises, or the query (lazy, backward)?

| ID | Hypothesis | Prediction |
|---|---|---|
| H3a | Without CoT, pretrained models compute lazily at the query | Most nodes become causally available only at the query position, in dependency-depth order across layers |
| H3b | With CoT, execution follows the written order regardless of premise order | Timing matches the order in which the model writes steps |
| H3c | Eager dependency-ordered computation (buffered until operands appear) | Node timing equals max(position of last operand) plus a fixed layer offset, regardless of query position |

**Competing explanations:**
- eager in text order;
- eager in dependency order;
- lazy query-driven (Hong et al.'s "lazy reasoning");
- a mixture that depends on depth.

## 3. How it serves RQ2
- **RQ2 part:** *maintain and use* plus *control*: what is computed when, and what decides it.
- **Taxonomy IDs:**
  - K2 layer-serial;
  - K4 token-serial;
  - C5 query-driven order.
- **RQ1 link:** RQ1-E4 asks whether dependency structure is represented. E3 asks whether it governs computation order.
- **RQ3 link:** the blast radius of an error depends on order.

## 4. Closest prior work
| Paper | Covers | Gap |
|---|---|---|
| Zhong et al. 2601.17593 (ABSTRACT) | Node depth, distance and adjacency probe-decodable; steering fixes some errors | When each node is computed; causal timing |
| Hong et al. 2411.04105 (FULL) | Query-driven 13-head circuit, length-2 chains | Longer DAGs; permutation |
| Ye et al. Physics 2.1 (FULL partial) | Necessary variables decodable before the question (toy) | Pretrained models; causal |
| Chen et al. 2402.08939 (SECONDARY) | Premise order affects accuracy | Mechanism |
| Jiang 2606.00926 (ABSTRACT) | Readability layer differs from necessity layer | Motivates causal, not probe, timing |

## 5. Benchmarks and ground truth
- **D-GEN DAG programs** (iGSM-style; Ye et al. format re-generated):
  - 4 to 10 nodes, depth 2 to 5;
  - single-token values (mod-23 arithmetic as in iGSM, or small integers);
  - one queried node.
- **Permutations:** for each DAG, k permutations of premise order, chosen so that:
  - (i) some keep topological order;
  - (ii) some reverse it (operands appear after their consumer's definition);
  - (iii) some interleave distractors.
  The query goes first or last.
- **Derived variants:** PrOntoQA / PrOntoQA-OOD proofs (fictional ontologies); ProofWriter depth splits.
- **F-EXEC arm (generality):** reorder independent statements in real programs.
- **Ground truth:** full DAG, node values, and all valid topological orders (derivation rule 5).

## 6. Models
- Qwen3-8B, thinking off (core) and thinking on (H3b).
- Second family.

## 7. Design

### 7.1 Interventions
1. **Per-node causal timing:** for each node n, interchange from a donor that differs only in n's value. Patch at each (layer, position) in a preregistered site family:
   - n's definition line;
   - n's operand lines;
   - the query position;
   - in CoT runs, the written step.

   **Timing(n)** = the earliest site where the final answer moves to f(donor n).
2. **Attention suppression:** query → each premise line (is the premise read at query time?).
3. **DAG probe baseline:** Zhong-style probes for node depth, for comparison only.

### 7.2 Measurements
- Timing(n) in (layer, token) coordinates.
- Rank correlation of timing with:
  - (a) text order;
  - (b) dependency depth;
  - (c) distance to the query.

### 7.3 Controls
- Random-direction patches.
- Random-site patches.
- Donor that differs in an irrelevant node.
- **Operand-availability constraint:** a node cannot be computed before its operands appear in the text. Permutations are designed so text order and dependency order disagree only where the operands are available.

## 8. Analysis plan
- **Estimand:** partial correlation of timing with dependency depth, controlling for text position (and the reverse).
- **Model:** mixed-effects with item and node random effects.
- **Falsification:**
  - "Dependency-ordered" fails if timing tracks text order with no dependency-depth effect beyond the margin.
  - "Lazy" fails if most nodes transfer at their definition lines.
- **V1 gate:** timing must recover known order in the testbed before interpretation.

## 9. Tooling
- D-GEN DAG and permutation module.
- nnsight.
- `analysis/timing_profiles.py`.
- Probes for the baseline.

## 10. Compute (INFERENCE)
- Many sites per item (nodes × positions × layers). A preregistered site family keeps this manageable.
- **Total:** about 10 to 16 A100-hours (₹850 to 1,350).

## 11. Risks and alternative explanations
- **Superposition of many nodes:** interchange of one node may move others. Use donors differing in exactly one node value along one path.
- **Unknown timing granularity:** a single forward pass may do everything at the query. In that case the layer axis carries all the information; report layer timing.
- **CoT order is chosen by the model.** In the CoT arm, the written order itself is the outcome. Analyse it as a dependent variable too.

## 12. PI decisions
1. DAG size range and value regime (mod-23 vs small integers).
2. Number of permutations per DAG.
3. Include PrOntoQA / ProofWriter arms in the first run?
4. Site family to preregister.
