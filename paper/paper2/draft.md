# Paper 2 draft: which component carries a training-induced recovery gain?

Format: Markdown. Convert to LaTeX only when a venue is chosen.

Status: DRAFT (non-results sections). Sourced from [docs/design_v1.1.md](../../docs/design_v1.1.md). Results cells are labelled placeholders only. No competent-model result exists yet (design status, Dec 2026). E6 is a separate, smaller product claim; it is sketched only where the design places it.

## Placeholder legend

| Placeholder | Meaning |
|---|---|
| `[RESULT: …]` | Filled only after the matching gate is signed and the PI unseals the data. |
| `[CITE: author, year, arXiv ID]` | Citation taken from the design doc claims table or named sections. |
| `[VERIFY]` | Citation the design doc lists as unverified; do not treat as confirmed. |

Rules:

- Source claims from `docs/design_v1.1.md` (claims C1 to C7, novelty verdicts, "do not write" list).
- Never invent numbers or citations.
- Labels and grades come from program execution, never from an LLM.
- Obey the "Do not write, anywhere" list in Claims and novelty.
- Plain wording, no em dashes.

## Title options

1. Which component carries a cue-training recovery gain?
2. Routing, payload, gain or consumer: attributing recovery inside the trained model
3. A converging-methods test of where recovery is learned

## Abstract

When informative-cue training improves cue-free recovery from a competing wrong intermediate, the scientific question is which part of the read path carries that gain. Prior work shows behavioural recovery and related training effects, and published methods already split LoRA or attention effects by module; the novelty claim here is narrowed to the question and the instrument, not to inventing keep/omit or module-split methods [CITE: Shih, Winnicki and Darve, 2606.29522; Jia and Mu, 2609.25366; Prakash et al., 2402.14811; Zuo, Huang and Wang, 2610.34756; arXiv 2608.23338; Ward et al., 2511.06739]. Design novelty verdict for the headline claim C4: method not novel; question potentially novel (audit 6 Dec); re-run before freeze [DESIGN: Claims table C4].

This paper builds on Paper 1's interchange instrument. We train matched LoRA arms (BIND, SHUF, NEUTRAL and module-restricted twins), require per-arm format and clean-competence gates, then attribute any cue-free recovery gain to routing (QK), payload, gain (OV) or consumer (MLP) using three converging methods: restricted arms; removal and rescue inside the fully trained model; and parameter decomposition of the LoRA delta. A component is claimed only when at least two of three methods agree and a toy model with planted ground truth has shown that the pipeline recovers planted components.

We find that [RESULT: G2 recovery gain]. We further find that [RESULT: E5 credited component; toy track T]. Predicted signatures for H-ROUTE, H-GAIN, H-PAYLOAD, H-CONSUMER, H-BYPASS and H-SHORTCUT are pre-registered; readability need not rise for a routing or gain account to succeed [DESIGN: Predicted signatures].

## 1 Introduction

Root ability **R1** of the broader reliability programme is state tracking under misleading intermediates: keeping the current record value available for downstream computation when a stale note or cached intermediate competes for attention. Paper 1 asks what an activation patch carries at inference. Paper 2 asks what training changes when cue-informative supervision improves cue-free recovery. Retrieval-versus-computation (written versus computed value form) and compositional depth (held-out operator-by-consumer combinations and Tier 2 algorithm families) remain stated future work of the same programme; this paper does not claim them as resolved abilities.

The target sentence, winner left open until gates are signed: when informative-cue training improves cue-free recovery, the gain is carried by component X. Reverting X alone in the trained model removes most of the gain, adding X alone to the base model restores most of it, and the change transfers to operators never trained on [DESIGN: Claims and novelty, Paper 2]. Cue-arm training that improves recovery (C3) is the scientific frame; component decomposition (C4) is the headline. Readable-before-used (C1, C2) remains baseline only [DESIGN: Claims table].

The approach: E4 trains full-module and module-restricted LoRA arms with matched tokens, steps, learning rate and data order per seed; evaluation is always cue-free. E5A replays readability, triad signature and recovery at saved checkpoints. Attribution uses arms, removal/rescue with Shapley shares and stitching, and SPD on the LoRA delta. E5B tests composition on held-out combinations. Toy track T plants QK-only and MLP-only fixes and must pass before any Qwen component claim [DESIGN: E4, E5A, E5B, T].

**Contributions (claimed only after the matching gates).**

- Headline C4: causal attribution of a training-induced recovery gain to routing, payload, gain or consumer, using arm-level and in-model tests [DESIGN: C4].
- Three converging methods, with credit only when at least two agree and T has validated the pipeline [DESIGN: Mechanistic decomposition].
- Pre-registered falsifiable instances for Learning Mechanics Directions 4, 10 and 12 (feature definition and compositionality; functional versus geometric similarity; low-rank training steps). Correct phrasing: contributes a falsifiable instance, not resolves [DESIGN: Learning Mechanics; Simon, Kunin et al., arXiv 2604.21691].

This paper does not claim to be first to show readable-but-unused state, first to patch across checkpoints, or to resolve Directions 4 or 10. It does not attribute the programme to "Goodfire's Learning Mechanics"; the source is Simon, Kunin et al., arXiv 2604.21691, with open directions at learningmechanics.pub [DESIGN: Do not write, anywhere]. E5 becomes interpretable only after E4 shows a cue-free recovery gain that repeats across paired seeds with clean competence retained in every comparison arm; otherwise no mechanism claim is made about training [DESIGN: Scope of each claim].

## 2 Related work

Only papers cited in the design doc appear here. Unverified citations from the design check list are marked `[VERIFY]` and are not used as support until checked.

### 2.1 Cue training and recovery

Cue-arm training can improve recovery from a competing wrong intermediate; related behavioural and interchange evidence exists [CITE: Shih, Winnicki and Darve, 2606.29522; Jia and Mu, 2609.25366; Guo et al., 2609.38866]. Design novelty verdict for C3: uncertain to incremental. Paper 2's frame is cue-free recovery after informative-cue training, shown with interchange on held-out operators and with SHUF and NEUTRAL controls so that BIND minus SHUF is not mistaken for SHUF damage [DESIGN: C3; E4 per-arm gates].

### 2.2 Decomposing a training effect into components

Module-restricted fine-tuning, keep/omit LoRA ablations, CMAP-style circuit strengthening, lookbacks, VPD and related splits already exist [CITE: Prakash et al. CMAP, 2402.14811; lookbacks, 2505.14685; VPD, 2610.20748; Zuo, Huang and Wang, 2610.34756; arXiv 2608.23338; Ward et al., 2511.06739; Guo attention drift as named in the design]. Design novelty verdict for C4: method not novel; question potentially novel; novelty sits in the question, the triad instrument and the arm contrast; re-run the search before freeze and before submission [DESIGN: C4]. Paper 2's addition is the recovery-gain question under the StaleState-Py triad, with removal and rescue inside the fully trained model and a planted toy gate.

### 2.3 Similarity metrics and Learning Mechanics directions

Functional correspondence can diverge from CKA and probe transfer [CITE: Minder et al., 2504.02922; Anthropic crosscoder diffing as named in the design; CMAP]. Design novelty verdict for C6: uncertain, possibly novel in framing; used as a Direction 10 hook [DESIGN: C6]. Directions 4, 10 and 12 of Simon, Kunin et al. (arXiv 2604.21691) receive pre-registered instances; write-ups must not say the directions are resolved [DESIGN: Learning Mechanics].

## 3 Method

### 3.1 Shared instrument (from Paper 1)

StaleState-Py programs, interpreter oracle, distinct rival predictions and the donor triad are as in Paper 1. Labels come from execution. Held-out operators remain required so value transfer is not confused with copying a donor answer [DESIGN: Benchmark; Worked example].

### 3.2 Training arms (E4)

Base model: Qwen3-4B. LoRA with matched tokens, steps, learning rate and data order per seed. Full-module arms (5 paired seeds): BIND (cue names the update's target), SHUF (cue shuffled within matched groups), NEUTRAL (length-matched cue with no identity). Module-restricted arms (3 seeds): BIND and NEUTRAL crossed with QK, OV and MLP, trainable parameter count matched by rank. Data: training families and operators only; about 50% of notes correct; cue present only in training. Evaluation is cue-free. Per-arm gates before any comparison: at least 98% parseable outputs and clean accuracy within 2 points of base. Checkpoints at 0, 10, 25, 50 and 100% of steps, every file SHA-256 hashed; one BIND seed also evaluated every 2% of steps for Direction 12 [DESIGN: E4].

Proposed G2 (PENDING-PI): cue-free recovery gain BIND minus NEUTRAL at least 5 points on test families with a 95% interval above zero across paired seeds. BIND minus SHUF is the informativeness contrast. Two seeds count as debugging only [DESIGN: E4 G2].

### 3.3 Attribution (E5A)

Replay identical cue-free evaluation items at every saved checkpoint: E1 readability on PERSIST trials, E2A triad signature and interchange accuracy on held-out operators, recovery rate. Calibrate patch magnitudes per checkpoint [DESIGN: E5A].

Four components:

- **U1 Routing (QK).** Attention mass from the read token to the update-line position versus the note. Tests: pattern patching with values unchanged, and the reverse.
- **U2 Payload.** How well the value is represented at its source. Tests: probes at the source; V-vector-only patching into the base.
- **U3 Gain (OV).** How much of the attended value the head writes along the readout direction per unit attention. Test: scale head output by 0.5, 1 and 2 and compare slopes across checkpoints.
- **U4 Consumer (MLP).** How downstream layers compute with an unchanged input. Test: patch the base read-site state into the trained model; if recovery already holds, the gain sits downstream.

Non-mechanistic rows: H-BYPASS (late re-read that skips the state site) and H-SHORTCUT (gains need the cue or come from ignoring all notes) [DESIGN: The four components].

Three converging methods:

1. **Arms.** Share of the full BIND gain recovered by each module-restricted BIND arm minus its NEUTRAL twin.
2. **Removal and rescue** inside the fully trained BIND model: 8 LoRA-delta subsets; necessity by reverting one component; sufficiency by adding only that component to the base; Shapley shares; cross-checkpoint layer stitching; pattern patching.
3. **Parameter decomposition** of the delta with SPD; map surviving subcomponents to QK, OV or MLP. SPD on a 4B delta is a proposal, validated first on the toy [DESIGN: Three converging methods; SPD citation 2506.20790].

Supporting evidence only: circuit-tracer graphs at the base checkpoint with real-model edge checks; BatchTopK crosscoder between base and final on task data [CITE: Minder et al., 2504.02922]. Track mechanisms by function, not head index [CITE: Tigges et al., 2407.10827].

### 3.4 Composition (E5B)

Full factorial of observed value, binding, SNAPSHOT or FRESH, and operator. Hold out entire combinations from localization and training. Write the oracle prediction for each held-out combination before running it. Proposed criterion (PENDING-PI): held-out-combination interchange accuracy within 10 points of seen-combination accuracy per arm [DESIGN: E5B].

### 3.5 Toy validation (T)

Train a small transformer on StaleState-Py token streams following the scale of Wu, Geiger and Milliere (2505.20896). Stop pretraining while PERSIST errors remain. Fine-tune QK-only and MLP-only planted variants. Pass condition: the attribution pipeline names QK for the QK-planted model and MLP for the MLP-planted model. No component claim on Qwen before this passes [DESIGN: T].

### 3.6 Decision rule for a component claim

A component is credited only if at least two of three methods name it and T has passed. E5A classification of each arm-seed into a hypothesis row uses thresholds frozen before any E5 test read. Predicted signatures (hypotheses, not results) are in the design table for H-ROUTE, H-GAIN, H-PAYLOAD, H-CONSUMER, H-BYPASS and H-SHORTCUT. H-ROUTE is the a priori favourite and therefore a risky prediction, motivated by attention-redirection fixes and circuit-strengthening accounts in prior work named in the design [DESIGN: Predicted signatures; Why H-ROUTE is the a priori favourite].

### 3.7 Product claim (E6; separate)

E6 compares internal-disagreement-triggered recheck to the strongest visible-evidence policy at equal budget. Design novelty verdict for C7: incremental; product result only. The internal signal triggers a recheck; it never steers. Pass mark and generic-fix head-to-head are PENDING-PI. Confirm with the PI whether E6 appears in Paper 2 or only as a short separate note [DESIGN: E6; C7].

## 4 Benchmark

Paper 2 uses the same StaleState-Py generator, oracle, distinctness checks, family-level splits and sealed test store as Paper 1. Training uses training families and training operators only; about 50% of notes correct; cue present only in training. Evaluation items are cue-free and include held-out operators and, for E5B, held-out factor combinations [DESIGN: Benchmark; E4; E5B].

Ground truth remains interpreter execution. REval and the SWE-Bench Pro anchor are not used to choose components or thresholds [DESIGN: Anchors].

### 4.1 Data summary (shell)

| Split | Role in Paper 2 | Items |
|---|---|---|
| Train families | E4 arm data; DAS and localization stay off test | [RESULT: train pool counts] |
| Dev families | Arm gates, E5 thresholds, composition tuning | [RESULT: dev pool counts] |
| Sealed test families | G2 recovery; E5 confirmation after freeze | [RESULT: test pool counts] |

## 5 Experimental setup

### 5.1 Models and training

Qwen3-4B primary for E4 and E5. Olmo stage checkpoints may be replayed descriptively for comparison to the BIND signature; stages are not randomized [DESIGN: E3B natural training experiment; Models]. LoRA settings, seed counts and optional full fine-tuning pair from reserve follow PI sign-off S6 [DESIGN: E4; S6].

### 5.2 Prompting

Frozen prompt id as in Paper 1. Cue lines are training-only and absent at evaluation [DESIGN: E4].

### 5.3 Statistics

Family is the unit of analysis. E4 and E5 pair by training seed, keep every seed's result, report attrition and separate development choices from confirmation. Equivalence tests (TOST) cover flat-readability claims under H-ROUTE. Sample size starts from the design's assumption of 40 test families and is revised from dev variance [DESIGN: Estimands; Sample size].

### 5.4 Compute and reproducibility

Pin model, tokenizer, chat template, dtype and library versions. Manifests carry commit, config hash, ledger hash, lock-file hash, seeds and cost fields. Deterministic check before the full grid: one BIND and one SHUF unit twice in fresh processes [DESIGN: Reproducibility]. No GPU or paid API use in this writing lane; CPU smoke tests remain on Pythia-70M only.

## 6 Pre-registration

`prereg/` holds gates G2, E5 classification thresholds, E5B margins and Direction 4 tau as proposed until signed. Freeze `G2` before the cue-free test comparison. Freeze `E5` (signature thresholds) before classifying arm-seeds on test. Freeze `E6` before scoring test trajectories if the product claim is included. Toy track T has a signed packet before any Qwen component claim [DESIGN: Pre-registration ledger; T; S7, S9].

E5 becomes interpretable only after E4 shows a repeatable cue-free recovery gain with clean competence in every comparison arm [DESIGN: Scope of each claim].

## 7 Results

No competent-model results exist yet. This section holds labelled placeholders only.

### 7.1 Recovery after training (E4)

[RESULT: G2 BIND minus NEUTRAL recovery gain with paired-seed interval]

[RESULT: G2 BIND minus SHUF informativeness contrast]

[RESULT: G2 per-arm format and clean-accuracy gates]

### 7.2 Mechanism over checkpoints (E5A)

[RESULT: E5A readability on PERSIST trials over checkpoints]

[RESULT: E5A triad signature and interchange accuracy over checkpoints]

[RESULT: E5 credited component (methods 1 to 3)]

[RESULT: E5 Shapley shares and interaction terms]

### 7.3 Toy validation (T)

[RESULT: T planted QK recovery by pipeline]

[RESULT: T planted MLP recovery by pipeline]

### 7.4 Composition (E5B)

[RESULT: E5B held-out versus seen combination interchange]

### 7.5 Product layer (E6; if included)

[RESULT: E6 targeted versus best generic fix at equal budget]

## 8 Threats to validity

Taken from the design adversarial review and claim-scope notes.

- **Cue shortcuts.** SHUF and NEUTRAL arms; cue-free evaluation; about 50% correct notes; held-out families and operators; H-SHORTCUT row. Residual risk: low [DESIGN: Adversarial review].
- **BIND minus SHUF measures SHUF damage.** Per-arm format and clean-accuracy gates; NEUTRAL is the primary comparator. Residual risk: low. Motivated by the Pythia SHUF arm, which lost all output formatting [DESIGN: Pythia record; E4].
- **Restricted arms show learnability, not what full training used.** Method 2 tests the fully trained model; credit needs 2 of 3 methods. Residual risk: low.
- **LoRA delta interactions.** Removal and rescue must both agree; Shapley interaction terms; joint lesions. Residual risk: medium.
- **Readability at ceiling.** Held-out log-loss, MDL, PERSIST-only analysis, TOST for flatness. Residual risk: medium.
- **Head-level drift across checkpoints.** Track by function (attention to update line, OV slope); SPD subcomponents can span heads. Residual risk: low.
- **Transcoders after fine-tuning.** Graphs only at the base checkpoint; every edge confirmed in the real model. Residual risk: low.
- **Distinctness filter.** Rejection rates logged; re-run on low-rejection templates. Residual risk: medium.
- **Synthetic task transfer.** Anchors and scoped claims. Residual risk: medium.
- **LoRA versus full fine-tuning.** Optional robustness pair from reserve. Residual risk: medium.
- **No mechanism claim without G2 and T.** Explicit scope rule [DESIGN: Scope of each claim; S9].
- **Novelty of C4.** Method borrowed; question open; re-run search before freeze and submission [DESIGN: C4; S10].

## References

Entries use the design doc's author, year and arXiv ID strings. Unverified check-list items are listed at the end with `[VERIFY]`.

- Guo et al., arXiv 2609.38866
- Shih, Winnicki and Darve, arXiv 2606.29522
- Jia and Mu, arXiv 2609.25366
- Prakash et al., CMAP, arXiv 2402.14811
- lookbacks, arXiv 2505.14685
- VPD, arXiv 2610.20748
- Zuo, Huang and Wang, arXiv 2610.34756
- Keep and omit LoRA ablations, arXiv 2608.23338
- Ward et al., arXiv 2511.06739
- Wu, Geiger and Milliere, arXiv 2505.20896
- Minder et al., arXiv 2504.02922
- Bushnaq, Braun and Sharkey (SPD), arXiv 2506.20790
- Tigges et al., arXiv 2407.10827
- Simon, Kunin et al., arXiv 2604.21691; learningmechanics.pub
- Hidden Error Awareness, arXiv 2605.09502 (C7 / E6 context)
- Xun, arXiv 2609.01048 (C2 baseline)
- Ravulapalli and Chadha, arXiv 2609.31401 (C1 baseline)
- Nguyen, Pham and Nguyen (EMNLP 2026) `[VERIFY]`
- Heimersheim and Nanda (2024) `[VERIFY]`
- McGrath (2023) `[VERIFY]`
- Rushing and Nanda (2024) `[VERIFY]`
- Kurtulush, arXiv 2608.09942 (date) `[VERIFY]`
