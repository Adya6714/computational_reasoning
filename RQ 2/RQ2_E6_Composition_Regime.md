# RQ2-E6: Composition Regime in Pretrained Reasoning Models (Associative, Serial or Shortcut)

- **Status:** design for PI review. Nothing frozen.
- **Register (29 Nov, Proposed):** DEFER.
- **Novelty (27 Nov):**
  - Factual multi-hop (D4) has substantial overlap: Liu 2601.03542; Biran 2406.12775; Shi 2611.01519.
  - Toy-to-pretrained transfer (D5) is unresolved after a light search.
  - **A second novelty pass is needed before freeze.**

## 1. Claim
If supported:
> "On procedural multi-step tasks (no memorised facts), pretrained reasoning models without CoT compose steps by [associative log-depth composition for state tracking / layer-serial chaining plus a parallel shortcut for arithmetic chains]. The per-instance mixture weights are measured with path interventions and matched-compute baselines."

**What it adds:** the first test of whether toy-model composition signatures (Li, Guo & Andreas; Saparov et al.) appear in pretrained reasoning models on procedural tasks, plus a corrected back-patching baseline.

## 2. Research question and hypotheses
**Question:** How do pretrained reasoning models chain repeated transformations inside forward passes?

| ID | Hypothesis | Prediction |
|---|---|---|
| H6a | State tracking (permutations) uses associative composition | Prefix-patching profile matches the associative (AA or PAA) signature, not the sequential one |
| H6b | Arithmetic chains use serial chaining plus a shortcut | Blocking the serial path leaves residual accuracy that blocking the shortcut path removes; both are needed for full accuracy |
| H6c | Back-patching gains are partly generic extra compute | Random-patch and matched-compute baselines recover part of the reported fix rate |

**Competing explanations:**
- K1 associative;
- K2 layer-serial;
- K3 parallel recall then extraction;
- shortcut only.

## 3. How it serves RQ2
- **RQ2 part:** *transform*, specifically repeated transformations (brief category A: repeated transformations; B: serial vs parallel).
- **Taxonomy IDs:** K1 to K3.
- **RQ1 link:** compressed formats (RQ1 M5: transition maps rather than states).
- **RQ3 link:** depth-exceeded failures.
- **RQ4 link:** curricula change which algorithm is learned (Li et al.: a parity curriculum converts AA to PAA).

## 4. Closest prior work
| Paper | Covers | Gap |
|---|---|---|
| Li, Guo & Andreas 2503.02854 (FULL) | AA / PAA signatures; Pythia-160M finetuned; natural-language variant unclear (App E) | Pretrained reasoning models |
| Saparov et al. 2412.04703 (FULL) | Path-merging in toys | Pretrained |
| Biran et al. 2406.12775 (FULL) | Back-patching fixes 32 to 66% with oracle layer choice; no random baseline seen | Matched baselines; procedural tasks |
| Liu et al. 2601.03542 (FULL) | Answer before bridge in 37 to 70% of instances | Procedural tasks without memorised shortcuts |
| Lindsey et al. 2025 (FULL sections) | Two-hop plus shortcut edge in parallel | Population estimates |
| Forner et al. 2606.18164 (FULL partial) | CoT state-tracking learning dynamics in a solvable toy model | Pretrained |

## 5. Benchmarks and ground truth
- **S-STATE:** permutation / S3 / S5 word problems (Li et al. format re-generated, natural-language realisation); boxes with moves; DSR-Bench queue and stack sequences.
- **D-GEN arithmetic chains:** k-step chains with shortcut-controlled items. An item is "shortcut-free" if the final answer cannot be produced by applying only the last operation, or by a memorised fact, to the first operand. This is checked by an executor-based collision test.
- **Ground truth:** prefix states after every step.

## 6. Models
- Qwen3-8B, thinking off.
- Second family.
- **Comparison point:** a Pythia-160M fine-tuned replication of Li et al., as the known-result positive control for the signature method.

## 7. Design

### 7.1 Interventions
1. **Prefix patching signatures** (Li et al. §2.3): patch the residual stream from corrupted to clean over prefixes of increasing length at each layer. Fit the profile to the sequential, parallel, associative and parity-associative templates.
2. **Two-path block** (arithmetic chains):
   - block the serial path (attention edges from step k's result position to step k+1's consumer);
   - separately block the shortcut path (direct edges from operands to the answer position);
   - and both together.
3. **Back-patching with baselines:**
   - Biran's back-patch (later-layer state into an earlier layer);
   - a random-patch baseline (a donor from an unrelated item);
   - a matched-compute baseline (repeat the same layer's computation without new information, for example by patching the same-layer state).
   - Report the fix rate under oracle and under preregistered layer choice.

### 7.2 Measurements
- Signature fit (likelihood of each template).
- Accuracy under each path-block cell.
- Back-patch fix rates relative to the baselines.

### 7.3 Controls
- Random-init model.
- Random-site patches.
- Pythia replication as the positive control.
- Item-level shortcut test.

## 8. Analysis plan
- **Estimands:**
  - signature classification per task family;
  - per-instance serial vs shortcut weights from the 2 × 2 block (interaction term);
  - back-patch gain over baselines.
- **Model:** item-clustered bootstrap; preregistered templates.
- **Falsification:**
  - H6a fails if the profile matches the sequential template.
  - H6b fails if the block interaction is null.
  - H6c fails if the baselines recover none of the gain.

## 9. Tooling
- S-STATE and D-GEN modules.
- nnsight.
- `analysis/signatures.py`.
- Pythia replication script.

## 10. Compute (INFERENCE)
- Prefix patching over length × layer for about 30 to 100 token sequences.
- **Total:** about 8 to 14 A100-hours (₹670 to 1,200).

## 11. Risks and alternative explanations
- **Signatures are necessary, not sufficient** (Li et al.'s own caveat): other log-depth schemes can produce the same profile.
- **Natural-language realisations blur the signatures** (Li App E). Include a symbolic realisation arm.
- **Thinking off may be too inaccurate for long chains.** Use the behavioural gate.

## 12. PI decisions
1. Approve a second novelty pass on D5 before freeze.
2. Which task families: permutations only, or also boxes, DSR-Bench and arithmetic?
3. Include the Pythia positive-control replication?
