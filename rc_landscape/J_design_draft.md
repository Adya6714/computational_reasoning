# RC Paper 1: candidate designs (DRAFT, recommendation only; PI approval required; nothing frozen)

Inputs: A_representation.md, B_computation.md, C_error_recovery.md, D_improvement_training.md, E_benchmarks.md, F_models_tooling.md, G_methods_community.md, H_vault_ideas.md, I_novelty_early.md (all in /home/claude/rc_landscape/). Date 2026-11-19.

## Three candidate Paper-1 framings considered

### Option A: The knowing-acting gap in error recovery (RQ3/RQ4)
Claim to test: internal error signals are decodable but off the causal path; separate "policy" (verify/backtrack) directions control behaviour; accuracy changes only if the model can recompute. Reconcile Yuan 2605.09502 / Varma & Singh / Jia & Mu 2609.25366 (inert) with Phan 2603.16331 / Yang & Jia 2505.16170 / LPSR 2604.18567 (effective) via a factorial over direction type x operation (add/remove) x timing (static/gated) x error origin (natural/injected) in R1-Distill-Llama-8B (the model where Varma null and Phan +2.5 both exist).
Strengths: live contradiction, top-venue appetite (GDM calls knowing-acting gap open), cheap at 8B.
Risks: very crowded in 2026 (4+ "inert" papers, Kumaran 2604.22271 on detection causality in factual QA); a reconciliation paper can read as incremental; outcomes hinge on small accuracy deltas (power).

### Option B: Where multi-step state fails: formation, maintenance, readout (RQ1/RQ2)
Claim to test: errors on state-tracking tasks decompose into (i) never formed, (ii) formed then decayed/overwritten, (iii) maintained but misread at readout; the mix depends on update count, thinking mode, and architecture. Threats: Tang ICML 2026 (lazy query-time aggregation), Oh & Demberg 2026 (rebinding circuit), Pereira & Zuidema 2608.07077 (Hanoi state decays during CoT, reinjection helps), Chen "Brewing to Resolution" 2026 (code: decodable 10.7 layers before usable; reinjection rescues 47.8%), Guo 2609.38866 (stale binding: current value decodable, attention drift, routing fix), StateBench 2611.03094 (behavioural, frontier fails).
Strengths: maps to clearest benchmark gap (no per-step state + error-event labels); unifies several 2026 single-phenomenon papers into one causal decomposition.
Risks: each piece has a close competitor; contribution must be the decomposition + causal attribution per error, not any one phenomenon.

### Option C: Mechanism of error propagation / self-conditioning (RQ3)
Claim to test: once a wrong intermediate value enters, later steps read it through the same pathway used for correct values (no detection), and thinking-mode models avoid propagation because they re-derive state rather than read it. Behavioural base: Sinha 2509.09677 (injected error histories lower accuracy; Qwen3 thinking immune; scale doesn't fix). No circuit-level account of propagation found (C agent: genuine gap).
Strengths: genuine gap; clean manipulation (inject at text vs residual level); connects RQ1-RQ3.
Risks: narrower; must show mechanism generalises beyond running-sum.

## Recommended framing (for PI decision): B + C integrated
Working title: "Formed, kept, read, or inherited? A causal decomposition of multi-step state failures in LLMs"
Why: B gives the measurement frame (each error assigned to a stage with causal tests); C adds the one stage with no mechanistic account (inherited/propagated errors). A's knowing-acting question is folded in as a secondary test (does an error signal at any stage cause recovery?) but not as the headline, because it is the most crowded.

### Scientific objective
- RQ1/RQ2 primary: For each wrong final answer on multi-step state-tracking tasks, which stage failed: formation, maintenance, readout, or inheritance (propagation of an earlier wrong value)?
- H1 (stage mix): a nontrivial share of errors are "maintained but misread" or "formed then decayed" rather than "never formed"; the mix shifts with update count.
- H2 (propagation): injected wrong values are consumed through the same readout pathway as correct values; recovery happens only when the model recomputes from source (re-derivation), which thinking mode does more.
- H3 (mode/architecture): thinking mode changes the stage mix (more re-derivation, less inheritance); explicit-state hybrid layers (Gated DeltaNet) shift failures from readout to maintenance (exploratory).
- H4 (repair, RQ4, secondary): interventions targeting the diagnosed stage (re-injecting the formed state; rerouting attention to the current value) fix more errors per unit of collateral damage than meta "error-direction" steering, prompting reminders or written-state scaffolds.
Competing explanations: (a) errors are just "never computed" (capacity); (b) decodability reflects surface tokens not computed values; (c) rescue effects are generic perturbation/logit bias; (d) task shortcuts (parallel aggregation) make stage labels ill-defined; (e) injected errors are off-policy and not representative.

### Instrument (E0): generator with per-step state and error-event labels
- Families (each with exact solver): (1) variable-update programs in natural-language and code surfaces (read mode: value written; computed mode: value must be computed and never appears), (2) entity/box state tracking with MOVE/REMOVE/SWAP, (3) running-sum / ledger long-horizon (Sinha-style), (4) code execution tracing (generated programs, gold via sys.settrace).
- Labels per item: full state after each step, token spans of each update, the queried variable, competitor values (stale / neighbour / prior), first divergence step for model traces, error-origin tag (natural / text-injected / residual-injected).
- Knobs: number of updates, distance between write and read, distractor density, dependency depth.
- Contamination: private seeds, generated after model release dates; renamed variables; number magnitudes matched.
- QA (from RvC/RR lessons): two independent solvers agree 100%; computed mode never leaks gold; identical instruction text across conditions; null/echo clients score as designed; token spans round-trip per tokenizer.

### Models
- Tier 1 behaviour (outcomes only; thinking cannot be disabled on Fable 5.2/Opus 5.5): Claude Opus 5.5 and Fable 5.2, GPT-6.2 Astra and Sol, Gemini 4 Argon; Sonnet 5.5 if thinking-off works.
- Tier 2 behaviour (+ reasoning_content where returned): GLM-5.3, Kimi K3, DeepSeek V4.1 Flash, Gemma 4 31B (think on/off), Qwen3.8-27B.
- Tier 3 internals: main = Qwen3-8B (thinking on/off same weights; SAEs, transcoders); replication = Gemma-3-12B (Gemma Scope 2) and Llama-3.1-8B (transcoders, NDIF 70B for scale check); training-origin = OLMo-3-7B checkpoints (exploratory); architecture contrast = OLMo Hybrid 7B or Qwen3.5-9B (exploratory, tooling risk). Scale check at Qwen3-14B/32B only if 8B shows the effect.

### Experiments
- E1 Behaviour across tiers: breaking-point curves vs update count; error attribution to competitor (stale/neighbour/prior/other); thinking on vs off where possible. Purpose: establish phenomenon matters at frontier and pick Tier-3 cells with 30-70% failure.
- E2 Readout map (Tier 3): per-layer/position probes for current value, stale values, and competitor at write positions, intermediate positions, and query/answer positions; controls: random-init model, control tasks, text-only baseline; threshold-free metrics (AUROC, rank). Gives candidate stage labels per item.
- E3 Causal stage attribution: (i) formation test: patch clean->corrupt at write positions; (ii) maintenance test: decay curves with causal readout (interchange intervention/DAS on the value subspace at later positions); (iii) readout test: attribution + path patching from value positions to answer; rescue by re-injecting the formed state vs shuffled/norm-matched controls. Each error gets a stage label only if causal tests agree with probes.
- E4 Propagation: inject wrong intermediate value (text-level vs residual-level vs model's own natural errors resampled on-policy); measure consumption pathway (path patching) and recovery; compare thinking vs non-thinking; Sinha task + family (1).
- E5 Repair head-to-head (secondary): stage-targeted re-injection, attention rerouting (Guo-style without oracle parser), meta error-direction steering, prompt reminder, written-state scaffold, best-of-N matched compute. Specificity: Cross-Rule-Transfer-style application to already-correct items (break rate), logit-bias equivalence, norm-matched random directions.
- E6 Generalisation: replicate stage decomposition on Gemma-3-12B and Llama-3.1-8B; transfer of signatures to natural code-tracing (CRUXEval-style with settrace) and GSM-Infinite graph nodes; optional OLMo-3 checkpoint emergence of maintenance.

### Analysis (proposal)
- Unit = item (structure); repeated samples nested in item; mixed-effects logistic models with item random effects; bootstrap CIs over items; Holm or FDR across layers/positions; pre-registered primary outcomes: stage-share estimates with CIs (H1), propagation consumption effect (H2), mode x stage interaction (H3), fix rate minus break rate at matched cost (H4).
- Power: simulate after pilot; RR's earlier power notes show 44 paired items give ~21% power for a 10-pt drop, so expect several hundred items per family.

### Falsification
- H1 falsified if >=90% of errors are "never formed" with causal confirmation across update counts.
- H2 falsified if injected values are consumed via a distinct pathway from correct ones, or recovery does not depend on re-derivation.
- H4 falsified if stage-targeted fixes do not beat best generic fix on fix-minus-break at matched cost.
(Thresholds are proposals.)

### Budget sketch (from F agent; estimates)
- Tier 3 internals at 8-14B: ~Rs 3.7k core, Rs 7.5-11k with debugging -> fits the Rs 10k JarvisLabs credit.
- Tier 1 behaviour 1,000 items x 1 sample: ~$624 ($312 batch); suggest 300-item subset x 3 samples with batch ~ $280 (assumes 6M tokens per 1k items; verify on pilot).
- Tier 2 behaviour: < Rs 2k.

### Open decisions for PI
- Accept B+C framing vs A or C alone.
- Family set; whether to include code tracing.
- Tier 1 budget.
- Whether H3 architecture contrast and OLMo checkpoints are in scope for Paper 1 or a follow-up.
