# RC Programme, RQ4: Experiment Design Index

- **Date:** 1 December 2026
- **PI:** Adya Srivastava
- **Status:** all 11 RQ4 experiments are in the RQ4 registry by PI instruction (RQ4-PI-01, 1 Dec 2026). Design documents only. Not approved to run; nothing frozen; no compute spent; no repository touched.
- **RQ4 (fixed wording):** "Can interventions on the underlying computational mechanisms improve reasoning reliability, and do these improvements generalize?"
- **Skills:** Experimental Designer skill protocol loaded and given to every writer. Literature Scout, Novelty Auditor and Adversarial Reviewer were not run on these designs.

## Documents (Project paths)

| Doc | Path |
|---|---|
| Common protocol (shared controls, baselines, benchmarks, tools, stats, compute accounting, budget) | claude/RC_RQ4_00_Common_Protocol_2026-12-01.md |
| RQ4-E0 Benchmark build and baseline sweep | claude/RC_RQ4_E0_Benchmark_Build_2026-12-01.md |
| RQ4-E1 Lever dissection | claude/RC_RQ4_E1_Lever_Dissection_2026-12-01.md |
| RQ4-E2 Oracle-free self-donor repair | claude/RC_RQ4_E2_Self_Donor_Repair_2026-12-01.md |
| RQ4-E3 Label-free read routing (W vs S vs P) | claude/RC_RQ4_E3_Label_Free_Read_Routing_2026-12-01.md |
| RQ4-E4 Component-restricted LoRA with re-localization | claude/RC_RQ4_E4_Component_Restricted_LoRA_2026-12-01.md |
| RQ4-E5 Use vs decodability auxiliary loss | claude/RC_RQ4_E5_Use_vs_Decodability_Loss_2026-12-01.md |
| RQ4-E6 Verification-head amplification | claude/RC_RQ4_E6_Verification_Head_Amplification_2026-12-01.md |
| RQ4-E7 Fix head-to-head vs compute-matched sampling (revised E5_fix) | claude/RC_RQ4_E7_Fix_Head_to_Head_2026-12-01.md |
| RQ4-E8 Stage-checkpoint circuit diff and grafting | claude/RC_RQ4_E8_Stage_Checkpoint_Grafting_2026-12-01.md |
| RQ4-E9 Interference relief and transfer | claude/RC_RQ4_E9_Interference_Relief_2026-12-01.md |
| RQ4-E10 Transfer matrix across tasks and families | claude/RC_RQ4_E10_Transfer_Matrix_2026-12-01.md |
| PI decision log | claude/RC_RQ4_PI_Decision_Log.md |

## One-line summary per experiment

L1 behaviour change; L2 mechanism-specific behaviour change; L3 mechanistic improvement (mediation); L4 generalized mechanistic improvement.

| ID | Claim if it succeeds | RQ4 half | Main benchmarks | Training? | Target level | Est. cost (dossier §14, before overhead) | Depends on |
|---|---|---|---|---|---|---|---|
| E0 | Judge-free propagation and recovery curves plus baseline curves for every later experiment | Infrastructure | D-GEN families, F-EXEC (phase 2), PI-LLM, entity tracking; anchors GSM-Symbolic, MATH-P-Hard | No | n/a | ₹250 to 670 | None; shares core with PROG-E0 |
| E1 | Identifies where an intermediate-value direction becomes a lever (write vs read vs error peak; additive vs on-manifold; single vs multi-site), and why levers fail | Improve (diagnostic) | D-GEN, PI-LLM, carry arithmetic, entity tracking | No | L2 to L3 (oracle upper bound) | ₹670 to 1,340 | RQ1 value format; E0 |
| E2 | A wrong intermediate value can be repaired at its read site using only the model's own computation, beating token-matched SC/BoN/probe resampling | Improve | D-GEN injected and natural errors, F-EXEC subset, GSM-Symbolic | No | L3 to L4 | ₹840 to 1,680 | RQ1, RQ3, E0, E1 |
| E3 | Label-free attention redirection away from the model's own wrong written value recovers a stated share of the oracle redirection gain | Improve | CICM-style staleness (Guo replication gate), D-GEN injected W, PI-LLM | No (optional small gate) | L3 | ₹500 to 1,010 | RQ2 read heads; E0 |
| E4 | Training only RQ2-identified components beats layer-matched random components out of distribution, and the trained components mediate the gain | Both | Localization task, GSM-Symbolic P1/P2, MATH-P-Hard, Reasoning Gym held-out | Yes (LoRA, 3 seeds) | L3 to L4 | ₹2,070 to 5,380 | RQ2 circuits validated |
| E5 | A counterfactual-use loss beats a decodability loss on OOD length and held-out operations without increasing error propagation | Both | D-GEN, CLRS-Text-style traces with length splits | Yes (small model first) | L4 | ₹500 to 2,100 (1.7B); ₹2,100 to 4,900 (8B) | RQ1 use tests |
| E6 | Amplifying verification heads raises corrective (wrong to right) flips and pass@1 at fixed tokens | Improve | D-GEN injected-error variants; ProcessBench side test | No | L2 to L3 | ₹500 to 1,010 | RQ3 recovery heads |
| E7 | A mechanism-matched fix beats the best generic fix, including compute-matched SC/BoN and probe-guided resampling, at the cost and break ceilings | Both (evaluation frame) | Held-out templates, PI-LLM, unrelated suite, second family | Partly (LoRA arm) | L2 to L4 | ₹840 to 2,100 (+₹1,000 to 2,100 if LoRA not reused) | E1 to E6 outcomes |
| E8 | RLVR's weight change concentrates on intermediate-value circuits; a circuit-restricted graft recovers more of the RLVR gain than a matched random graft | Improve (via post-training) | Carry arithmetic, D-GEN; contamination probes | No (grafting only) | L2 to L3 | ₹670 to 1,340 | Olmo 3 adopted; RQ2 circuits |
| E9 | Label-free suppression of overwritten values improves PI-LLM, scales with load, and transfers to distractor word problems | Both | PI-LLM, Xiong replication, GSM-NoOp-style items, entity tracking | No | L2 to L3 (L4 on transfer) | ₹500 to 1,010 | RQ1 capacity/staleness |
| E10 | A fix transfers unchanged between tasks sharing a value format (per RQ1), not between mismatched ones | Generalize | Reasoning Gym families, BBEH, CLRS-Text, D-GEN | No | L4 | ₹670 to 1,680 | At least one fix passing L2 |

## Budget
- All 11 together: about ₹8,000 to ₹19,300 before overhead; about ₹10,400 to ₹38,600 with 30 to 100% overhead (Common Protocol). This exceeds the ₹10,000 JarvisLabs credits. A selection, staging (small model first) or extra budget is needed before execution. All figures are estimates, not measurements.

## Conflicts with the 29 Nov decision register (for PI decision; not resolved here)
- DR-12 (Paper B arm chosen by the PROG-E2 outcome): E7 takes the DR-12 arm as its primary matched fix; E4 and E5 8B stages treated as conditional.
- DR-14 (rejected as contributions): E1's error-awareness arm is a negative control only; E3's Guo replication is a gate only; E6's optional Phan-style critique-vector arm is recommended for dropping.
- DR-15 (deferred): E6 (verification heads), E8 (stage checkpoints / Paper C), E9 (capacity grid reduced to one load axis).
- DR-05 (primary model): still open; all designs are model-agnostic with per-model notes.

## Corrections the documents need (found at index time)
- The writers could not open the 29 Nov register, so some sources are labelled UNVERIFIED in the designs although the register read them:
  - Nguyen, Pham & Nguyen, "Tracing Error Propagation in Reasoning Language Models", EMNLP 2026 (register: full read via extraction). Affects E2, E7 and the Common Protocol's description of probe-guided prefix resampling, which must be checked against the paper.
  - Shih, Winnicki & Darve 2606.29522 (register: full read via extraction). Corrected in E5.
  - CRUXEval, REval and LiveCodeBench-execution (register: abstract or search level, not full). Affects E0 and the Common Protocol.
  - The DR items are described from a summary; check each document's DR section against the register before approval.
- Documents run 4,500 to 6,900 words (above the 4,500-word guide), mostly tables. No em or en dashes.

## Highest-priority actions before any of these can be frozen
1. Choose which experiments to execute within budget (bundles in the Common Protocol).
2. Resolve DR-05 (model) and the DR-12/14/15 conflicts above.
3. Full reads: Guo 2609.38866 (code and CICM availability), Nguyen EMNLP 2026 resampling method, Shih 2606.29522, Bai 2510.00184, Lee 2504.14379, Phan 2603.16331, Dalton 2611.13552, Xiong 2604.09670.
4. Literature Scout and Novelty Auditor passes on interchange-intervention training and auxiliary-loss lines (E5) and circuit-targeted LoRA for reasoning (E4).
5. Adversarial Reviewer pass on the designs you shortlist.
