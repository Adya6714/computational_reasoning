# RQ2-E2: Dependent Updates (Eager vs Lazy Computation of Running Values)

- **Status:** design for PI review. Nothing frozen.
- **Register (29 Nov, Proposed):** DEFER.
- **Novelty (27 Nov):** replacement updates are covered by Guo et al. 2609.38866 (near-full scoop). Dependent (computed) updates are potentially novel.
- **Cost:** one of the two cheapest RQ2 experiments (no CoT needed; short prompts).

## 1. Claim
If supported:
> "When a variable is updated by computing on its old value (x = x + 2; x = 3x), pretrained LMs compute each running value [eagerly at the update line / lazily when the query arrives / by associative composition of the update operations]. The choice depends on chain length and query position. This differs from replacement updates, where the old value persists and failures are selection errors."

If null (dependent updates behave exactly like replacement updates): "Guo et al.'s selection account extends to computed updates." This is a narrower but publishable confirmation.

## 2. Research question and hypotheses
**Question:** In a chain of dependent updates to one variable, when and where does each intermediate running value become causally available?

| ID | Hypothesis | Prediction |
|---|---|---|
| H2a | Lazy re-execution at the query for short chains, eager for long chains | Interchange at update lines transfers v_k only for long chains; for short chains, transfer happens only at the query position |
| H2b | Placing the query before the updates induces eager computation | Query-first items show transfer at update lines |
| H2c | Associative composition of operations (Li, Guo & Andreas) | Prefix-patching signature matches the associative pattern rather than the sequential one |

**Competing explanations:**
- **Eager:** each value is computed as its line is read; the old value persists (Guo's account, extended).
- **Lazy:** the chain is re-executed at the query (Tang's query-time aggregation, extended).
- **Associative composition** of the update operations.
- **Shortcut:** only the final operation is applied correctly.

## 3. How it serves RQ2
- **RQ2 part:** *update*. This is the only RQ2 experiment that directly tests how a value changes over steps.
- **Taxonomy IDs:**
  - S2 query-time aggregation;
  - S4 suppression;
  - S6 external memory (CoT arm);
  - K1 associative composition.
- **RQ1 link:** staleness (RQ1 O3/A2) and the format of the running value.
- **RQ3 link:** natural wrong running values are a clean source of propagation events.

## 4. Closest prior work
| Paper | What it covers | Gap |
|---|---|---|
| Guo et al. 2609.38866 (FULL partial) | Replacement updates; current value decodable; failure is selection; query placement varied (repair 93% vs 9%, App B.10 digest) | Updates that require computation |
| Tang et al. 2605.30233 (FULL) | Query-time aggregation; REMOVE suppression tag | Arithmetic updates |
| Oh & Demberg 2606.08644 (FULL) | Rebinding at readout for swaps | Chains of computed updates |
| Li, Guo & Andreas 2025 (FULL) | Associative composition for permutations | Pretrained models on arithmetic updates |
| Qiao et al. 2603.12271 (ABSTRACT) | Interference under many updates | Mechanism for computed updates |

## 5. Benchmarks and ground truth
- **D-GEN dependent-update chains:** `x = 3; ... x = x + 2; ... x = x * 3; ... print(x)`. Operations are drawn from {+k, -k, *k, mod m}, sized so all running values stay single-token on both tokenizers.
- **Replacement controls (Guo-style):** `x = 3; ... x = 5; ...`, length-matched.
- **Derived variants:**
  - DSR-Bench op sequences (counter and stack sizes as running values);
  - boxes with numeric attributes (Kim & Schuster / Tang format).
- **Dials:**
  - chain length k (2 to 8);
  - distractor count between updates;
  - query position (first or last);
  - number of variables (1 to 3);
  - operation mix.
- **Ground truth:** executor running value v_k after every update.

## 6. Models
- Qwen3-8B, thinking off for the core (no CoT, so the computation must happen inside forward passes).
- Thinking-on arm: is the running value written down, and does the read then follow E1's policy?
- Second family for replication.

## 7. Design

### 7.1 Conditions
Factorial over:
- update type (dependent vs replacement);
- chain length;
- query position.

Behavioural gate first: per-length accuracy. The mechanistic analysis uses lengths where accuracy is above a PI-set floor.

### 7.2 Interventions
1. **Line-level interchange:** at update line k, patch the residual stream (positions of the update tokens, layers L) from a donor item whose v_k differs. If the final answer follows f(patched v_k), the value was computed at line k (eager).
2. **Query-level interchange:** the same patch at the query position only. Transfer only here indicates lazy evaluation.
3. **Prefix patching signatures:** Li et al.'s method (patch prefixes of increasing length, measure restoration) to classify sequential vs associative vs parallel.
4. **Attention suppression:**
   - query → line k (does the query read the update line?);
   - query → earlier lines (is the old value read?).
5. **Old-value probe plus interchange:** is the superseded value still decodable (Guo) and still causally usable?

### 7.3 Measurements
- **Timing profile:** for each k, the earliest (layer, position) with transfer above the random-direction control.
- **Classification per item:** eager / lazy / associative / unclear. The rules are pre-declared.
- **Old-value persistence:** decodability and causal use.

### 7.4 Controls
- Random-direction patches.
- Random-position patches.
- Unrelated-donor patches.
- Single-token value check.
- Operation-balance check.
- Replacement-update arm as the known-result positive control (it should reproduce Guo's pattern).

## 8. Analysis plan
- **Estimand:** proportion of items with the eager signature, as a function of chain length × query position × update type.
- **Model:** mixed-effects logistic regression with item random effects.
- **Falsification:**
  - "Eager" fails if no interchange at update lines transfers v_k above the control, while query patches do.
  - "Lazy" fails if transfer at update lines is reliable.
  - "Different from replacement" fails if the classification distributions for dependent and replacement updates are equivalent within a PI-set margin.
- **Alternative check:** associative composition can look lazy under position patching. Use prefix-patching signatures to separate the two.

## 9. Tooling
- D-GEN dependent-update module.
- nnsight for interchange and suppression.
- `analysis/signatures.py` (Li et al. signature fitting).
- Probes (scikit-learn) only as localisers.

## 10. Compute (INFERENCE)
- Short prompts (under 300 tokens).
- Interchange over about 36 layers × a few positions per line × k lines.
- **Total:** about 6 to 10 A100-hours (₹500 to 850).

## 11. Risks and alternative explanations
- **Running values may not exist as discrete states.** The model may use heuristic magnitude codes (Lindsey; Nikankin), so interchange of an exact value fails. Mitigation: interchange donors that differ by one step; also measure graded transfer.
- **Tokenisation:** multiply chains grow quickly. Restrict values to single-token ranges.
- **Thinking-off accuracy may be too low** for long chains. Use the behavioural gate.

## 12. PI decisions
1. Range of chain lengths and the operation set.
2. Include boxes and DSR-Bench variants, or D-GEN only?
3. Rules for classifying an item as eager or lazy, and the equivalence margin.
