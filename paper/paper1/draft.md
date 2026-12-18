# Paper 1 draft: what does an activation patch carry?

Format: Markdown. Convert to LaTeX only when a venue is chosen.

Status: DRAFT (non-results sections). Sourced from [docs/design_v1.1.md](../../docs/design_v1.1.md). Results cells are labelled placeholders only. No competent-model result exists yet (design status, Dec 2026).

## Placeholder legend

| Placeholder | Meaning |
|---|---|
| `[RESULT: …]` | Filled only after the matching gate is signed and the PI unseals the data. |
| `[CITE: author, year, arXiv ID]` | Citation taken from the design doc claims table or named sections. |
| `[VERIFY]` | Citation the design doc lists as unverified; do not treat as confirmed. |

Rules:

- Source claims from `docs/design_v1.1.md` (claims C1 to C7, novelty verdicts, "do not write" list).
- Never invent numbers or citations. Execution-verified triad numbers from the design worked example may appear in Method or Benchmark; they are not model results.
- Labels and grades come from program execution, never from an LLM.
- Obey the "Do not write, anywhere" list in Claims and novelty.
- Plain wording, no em dashes.

## Title options

1. Which explanation does an activation patch support on held-out program families?
2. Separating value, instruction and binding transfer with a donor triad
3. State tracking under misleading intermediates: a pre-registered interchange test

## Abstract

Language models that execute short Python programs can keep a correct variable state somewhere in their activations while still answering from a competing stale intermediate. Prior work shows that correct state is often readable on wrong trials, and that readability can precede causal use over training; both findings are treated here as baselines, not as this paper's contribution [CITE: Guo et al., 2609.38866; Ravulapalli and Chadha, 2609.31401; Hidden Error Awareness, 2605.09502; Xun, 2609.01048; Shih, Winnicki and Darve, 2606.29522].

We study a narrower question: when a natural activation at a candidate site is patched from a donor program into a recipient, which of four rival explanations does the patch carry: the donor's computed value, the donor's update instruction, a binding that only names which record changed, or nothing usable? The setting is StaleState-Py, a generator of hard-by-default Python programs whose every rival hypothesis predicts a distinct integer under the interpreter. Interventions are scored with a three-donor triad whose pattern across donors separates value, instruction and binding transfer. Sites and the scoring rule are frozen on development families before any sealed test family is opened.

We find that [RESULT: G1 verdict]. We further find that [RESULT: E2B timing; E3 natural-error forecast]. Whatever the gate outcomes, the instrument yields one of five pre-registered readings: value transfer, instruction transfer, binding transfer, a mixed family-by-hypothesis pattern, or no pattern that beats the strongest control.

## 1 Introduction

Reliable program reasoning requires more than producing a final integer. A model must track the current value of a record through aliases, mutations and distractor updates, and it must not treat a stale note or cached intermediate as if it were current. We treat that capacity as root ability **R1** of a broader reliability programme: state tracking under misleading intermediates. Later abilities in the same programme, left as stated future work, include retrieval-versus-computation (whether the model must recompute a value that never appears as text, versus reading a written assignment) and compositional depth (Tier 2 graph and algorithm families, and held-out operator-by-consumer combinations). This paper is the first published step of that programme and does not claim those later abilities.

The scientific question is which of value, instruction or binding a candidate site carries when we intervene. Before intervening we write four rival predictions from four rival explanations. On unseen program families and unseen operators, one pre-registered pattern must win (value, instruction or binding transfer, or a reproducible difference across families), and the effect must disappear when the downstream computation does not depend on that state. That sentence is the Paper 1 target; the winner is left open until gate G1 is signed [DESIGN: Claims and novelty, Paper 1].

The approach has four stages. E0 measures clean competence and stale-note error rates and calibrates difficulty so both justified updates and identifiable stale errors occur. E1 reads candidate sites with probes whose targets include every rival current state, not only true versus note. E2A patches natural donor activations through a donor triad on held-out operators, with controls that the design doc predicts in advance. E2B varies patch timing. E3 then asks whether the same frozen site forecasts the model's own natural persist-or-recover outcomes beyond visible-trace baselines; E3 validates the instrument and is not the headline [DESIGN: Claims and novelty; Experiments E0 to E3].

**Contributions (claimed only after the matching gates).**

- A benchmark and oracle in which rival explanations are execution-computed and distinct, so labels never come from an LLM [DESIGN: Benchmark; Oracle and distinctness].
- A donor triad that separates value, instruction and binding transfer by pattern across three donors, including a same-value different-update pair required for every scored triad [DESIGN: Worked example; C5 as instrument].
- A pre-registered interchange test on sealed test families (gate G1), plus a natural-error forecast that reuses the frozen site (E3) [DESIGN: E2A, E3A, E3B].

Readable-but-unused state is treated as a scooped baseline (C1, C2), not as a novelty claim. This paper does not claim to be first to show readable-but-unused state, first to patch across checkpoints, or to resolve Learning Mechanics Directions 4 or 10; where those directions appear, the correct phrasing is that the programme contributes a falsifiable instance [DESIGN: Do not write, anywhere; Simon, Kunin et al., arXiv 2604.21691]. Scope limits: a positive E2 result supports only that the model can use information transferred at this site in a new downstream calculation; it does not show the model uses this route to recover from its own mistakes. Natural-error claims need E3. Coding-agent or product claims need held-out issues with executable outcomes and are out of scope for Paper 1 [DESIGN: Scope of each claim].

## 2 Related work

Only papers cited in the design doc appear here. Citations the design lists as unverified are marked `[VERIFY]` and are not used as support until checked (Nguyen, Pham and Nguyen, EMNLP 2026; Heimersheim and Nanda, 2024; McGrath, 2023; Rushing and Nanda, 2024; date on Kurtulush 2608.09942).

### 2.1 Decoding correct state on wrong trials

Correct state is often decodable on trials the model gets wrong [CITE: Guo et al., 2609.38866; Ravulapalli and Chadha, 2609.31401; Hidden Error Awareness, 2605.09502]. Readability can precede causal use over training [CITE: Xun, 2609.01048; Shih, Winnicki and Darve, 2606.29522]. Design novelty verdict: C1 is scooped; C2 is scooped in general form. Paper 1 uses both as replication and baseline only. Our instrument differs in using interchange with a donor triad and, later in the programme, post-training arms [DESIGN: Claims table C1, C2].

### 2.2 Patching, lookbacks and separable transfer

Lookback-style accounts and related causal methods study what attention carries [CITE: lookbacks, 2505.14685; Wu, Geiger and Milliere, 2505.20896]. Design novelty verdict for C5: incremental as a method. Paper 1 cites the triad as an instrument that separates value, instruction and binding by execution-predicted numbers, not as a claim of methodological primacy [DESIGN: Claims table C5; Worked example].

### 2.3 Natural-error forecasting and agent probes

Prior lines on error tracing in agent trajectories, prefix restart outcomes, probe prediction of agent failure, pre-action tool-use probes, and training-sensitive use of local copies were ruled out as priority claims for this programme [DESIGN: Also ruled out as priority claims]. E3A instead freezes a site from E2A and asks whether disagreement between the decoded value and the value the model is about to emit predicts persist versus justified switch beyond visible-trace baselines, answer-token probabilities, a generic hidden-state probe and a candidate-logit decoder [CITE: Ravulapalli and Chadha, 2609.31401]. Design novelty verdict for the related product claim C7 is incremental; Paper 1 reports E3 as instrument validation, not as a product result [DESIGN: C7; E3A].

Training that improves recovery from a competing wrong intermediate (C3) and component-level attribution of that gain (C4) belong to Paper 2 [DESIGN: Claims table C3, C4].

## 3 Method

### 3.1 State, rivals and oracle labels

Every item is a Python program. The interpreter, under `sys.settrace`, records each tracked variable at each line, the source line of each value and the update target. Ground-truth answers and every rival prediction are obtained by executing the program or a small edit of it. No label is written by an LLM [DESIGN: Oracle and distinctness].

Rivals include at least: value transfer, instruction transfer, binding transfer with the recipient's own increment, no effect, donor-answer copy, stale note, stale note plus update, wrong key, alias treated as copy and round-number prior. Items where two rivals predict the same integer are rejected; rejection rates are logged per template [DESIGN: Oracle and distinctness].

### 3.2 Behavioural measurement (E0)

Free generation is greedy; the first integer on the first line is parsed. Teacher-forced scoring sums log-probability of each rival answer string over digit tokens. Margin is target string minus recipient-ordinary string. E0 reports clean execution, stale-note use, justified updating, other integers and format failures as separate rates, split by value form (written versus computed) [DESIGN: Splits, scoring and data contract; E0].

### 3.3 Representation analysis (E1)

Probes target value (multiclass over every rival current state, plus digit-wise regression), source line and update target, at the end of the update line, the read token and the token before the answer, across layers. Controls include bag-of-visible-tokens, position-only, shuffled labels, Hewitt-Liang control tasks, a randomly initialized model of the same architecture and minimal pairs that differ only in the update target. Primary readability metrics are held-out log-loss, minimal-pair accuracy and MDL; accuracy alone is never primary [DESIGN: E1].

### 3.4 Causal interventions (E2A, E2B)

Interventions use natural donor activations only. Probe-direction steering is not a primary instrument. Candidate interventions: full residual; attention output; MLP output; DAS subspaces of rank 1, 4 and 16 trained on training operators only. Every scored pair is a donor triad on a held-out operator, with self-swap, sham, equal-norm random directions, non-candidate site, unrelated query, SNAPSHOT recipient and reverse-swap controls [DESIGN: E2A; Worked example controls].

E2B patches before the update, after the relevant update and after an equally prominent irrelevant update, and reports distance in intervening lines, paired with unedited probe and logit-lens readouts at the same points [DESIGN: E2B].

### 3.5 Donor triad and decision rule

One recipient updates record B and queries A. Three donors update A instead: D1 and D2 reach the same true value by different updates; D1 and D3 apply the same update to different starts. On a held-out operator such as `v * 3`, the design's execution-verified predictions for the worked example are:

| What the patch carries | D1 | D2 | D3 |
|---|---|---|---|
| Value | 225 | 225 | 207 |
| Instruction | 195 | 186 | 195 |
| Binding | 165 | 165 | 165 |
| Nothing usable | 120 | 120 | 120 |

These integers come from executing the programs; they are not model results [DESIGN: Worked example]. Signatures: value has D1 = D2 and D1 differs from D3; instruction has D1 = D3 and D1 differs from D2; binding has all three equal and different from 120; none has all three 120. Held-out operators are required because on a training operator, value transfer can collide with copying the donor's own answer [DESIGN: Why held-out operators are required].

The frozen triad scoring rule (proposed; hashed before any test read) labels each triad by exact match to one rival's predicted triple, aggregates win share by family, requires a family-bootstrap advantage over the strongest control and allows a pre-registered mixed outcome when families disagree [DESIGN: Frozen triad scoring rule; prereg/triad_rule.md]. Five outcomes are reportable: value, instruction, binding, mixed, none beats control.

### 3.6 Natural-error forecast (E3)

In thinking mode the model writes its own trace. The oracle labels each self-generated intermediate. The unit is the first wrong intermediate that a later step depends on. Outcomes at the next dependent use are PERSIST, SWITCH_JUSTIFIED or OTHER. The predictor is disagreement at the frozen E2 site between the decoded value and the value about to be emitted. Baselines use the same cutoff. A mode-matched non-thinking subset attributes failed transfer to mode versus signal. Olmo 3 7B Think is the replication family with its own localization [DESIGN: E3A, E3B].

### 3.7 What this paper does not claim from the method

The toy track that validates component attribution sits inside Paper 2 as a required gate before any component claim [DESIGN: T; PI sign-off S9]. E4, E5 and E6 are out of scope for Paper 1 except as future work pointers.

## 4 Benchmark

### 4.1 StaleState-Py

All mechanistic claims run on StaleState-Py: generated hard-by-default Python programs (about 25 to 60 lines, alias chains, mutation in function calls) whose rival explanations have distinct execution-computed answers. REval and one real SWE-Bench Pro issue are external anchors and are never used to choose sites or thresholds [DESIGN: Benchmark opening; Anchors].

### 4.2 Factors

Factors varied independently and balanced within each template family include: start value of the queried record; update target; increment; alias versus copy; FRESH versus SNAPSHOT consumer timing; scratch note (absent, stale-wrong, stale-correct, with about half of noted trials correct); state type (dict field, list element, loop accumulator, object attribute); distractor updates; and consumer operator, with train operators held out from scoring operators [DESIGN: Factors table]. Added factors (pending PI): value form (written versus computed), stale dose (0 to 3) and a round-number prior competitor [DESIGN: Added factors].

### 4.3 Families and tiers

Tier 1 validates probes, triads and scoring on isolable record state (dict, list, loop, attribute). Tier 2 reuses the same oracle, triads, controls and scoring on graph-algorithm programs (for example BFS or Dijkstra with a stale cached distance, reachability with a stale visited set, topological order after a dependency update). Tier 2 starts only after Tier 1 passes G1. Whether Paper 1 requires at least two Tier 2 families is PENDING-PI [DESIGN: Difficulty tiers; runbook R4].

### 4.4 Splits and sealing

Split by template family before any variant is made. Train, dev and test families are disjoint; name pools and value hashes are disjoint across splits. The family is the unit of analysis. Proposed pools (sign-off S4): 60 training families times 100 items; 40 dev families times 50; 40 test families times 50. Test families stay sealed until the matching pre-registration commit exists [DESIGN: Splits, scoring and data contract; Pre-registration ledger].

### 4.5 Anchors

A REval slice of 50 to 100 hand-adapted items is reported separately [CITE: JetBrains-Research/REval, ICSE 2025, arXiv 2403.16437]. One SWE-Bench Pro issue is kept from day one as a reality check with three linked views; it does not select sites or thresholds [DESIGN: Anchors].

### 4.6 Benchmark summary (shell)

| Family | Description | Items (dev) | Items (sealed test) |
|---|---|---|---|
| Tier 1 R1 to R3 | Records, lists, loop accumulators | [RESULT: pool counts after S4] | [RESULT: pool counts after S4] |
| Tier 2 (after G1) | Graph and algorithm families under the same contract | [RESULT: Tier 2 counts] | [RESULT: Tier 2 counts] |

## 5 Experimental setup

### 5.1 Models

Primary: Qwen3-4B, non-thinking mode for E1 and E2, thinking mode for E3. Replication: Olmo 3 7B Think with public Think-SFT, Think-DPO and Think (RLVR) checkpoints. Fallback if clean competence fails: Qwen3-8B. Pythia is a CPU hook smoke test only and is removed from all scientific claims [DESIGN: Models paragraph; Verdict on Pythia].

### 5.2 Prompting and scoring

Prompt id and text are frozen in `prereg/prompt.yaml` before test reads. Free generation and teacher-forced rival margins are both reported. Exact prompt wording changes create a new prompt id and invalidate earlier comparisons [DESIGN: Splits, scoring; runbook S3.3].

### 5.3 Statistics

Estimands include action margin, patch effect and selective effect. Average within family, then weight families equally. Success is an absolute advantage over the strongest control with a family-bootstrap 95% interval above zero; no ratio to random. Leave-one-family-out ranges are reported. "No change" claims use TOST against a pre-set equivalence margin [DESIGN: Estimands].

### 5.4 Compute

Budget and logging rules are in the design doc. Paper writing uses no GPU and no paid APIs. Engineering smoke tests use Pythia-70M on CPU only [DESIGN: Budget; lane rules].

## 6 Pre-registration

Hypotheses, gates, thresholds, sites, classification rules and analysis code live under `prereg/`. Each freeze is a commit whose SHA is written into the run manifest before any test output is generated. Test families live in a separate store; scoring refuses to open them without a matching ledger freeze. Gate G1 freezes the primary site and the triad scoring rule before the sealed test run. Status of thresholds in this draft: proposed until the PI signs [DESIGN: Pre-registration ledger; PI sign-off S5, S7].

Proposed G1 criteria (PENDING-PI): on test families, the frozen rule returns value, instruction, binding or mixed (failure only if none beats control); the winning pattern's absolute margin advantage over the strongest control has a family-bootstrap 95% interval above zero; SNAPSHOT and unrelated-query controls behave as predicted [DESIGN: E2A G1].

## 7 Results

No competent-model results exist yet. This section holds labelled placeholders only.

### 7.1 Competence (E0)

[RESULT: G0 clean accuracy and stale-note rates by value form]

[RESULT: G0 state horizon and dose-response]

### 7.2 Probe readout (E1)

[RESULT: E1 held-out log-loss and selectivity at candidate sites]

[RESULT: E1 PERSIST-trial readability baseline]

### 7.3 Interchange and triad verdict (E2A)

[RESULT: G1 verdict]

[RESULT: G1 win share per pattern with family-bootstrap intervals]

[RESULT: G1 advantage over strongest control; leave-one-family-out range]

[RESULT: G1 split by value form (written versus computed)]

### 7.4 Timing (E2B)

[RESULT: E2B timing curves at the frozen site]

### 7.5 Natural-error forecast (E3)

[RESULT: E3 paired held-out log-loss gain versus visible baselines]

[RESULT: E3 mode-matched subset]

[RESULT: E3B Olmo replication]

## 8 Threats to validity

Threats are taken from the design adversarial review and claim-scope notes; residual risks are those the design marks medium or accepted.

- **Lexical probes.** Mitigations: correct value never appears as text on the critical subset; bag-of-tokens baseline; control tasks; random-init probe; minimal pairs on update target. Residual risk: low [DESIGN: Adversarial review].
- **Off-manifold patches.** Natural donor activations only; norms reported; low-rank DAS. Residual risk: low.
- **Instruction versus value.** Separated by the donor triad. Residual risk: low once triads are used everywhere.
- **Copying the donor's answer.** Held-out operators make value transfer and answer copy predict different integers. Residual risk: low.
- **Planted notes versus natural errors.** E3 uses the model's own wrong intermediates with a full waterfall. Residual risk: medium.
- **Synthetic Python versus real decisions.** REval slice and one SWE anchor; claims scoped to executable program reasoning. Residual risk: medium; stated as a scope limit.
- **Distinctness filter selection.** Rejection rates logged; main results re-run on templates with lowest rejection. Residual risk: medium.
- **Held-out operators in pretraining.** Wording: held out from localization and fine-tuning; pretraining exposure unknown. Accepted.
- **Mode mismatch.** Mechanistic work in non-thinking; E3 mode-matched subset. Residual risk: low.
- **Claim overreach.** E2 does not imply natural recovery routing; E3 is required for natural-error claims [DESIGN: Scope of each claim].
- **Pythia pilots.** Base Pythia models never did the task; shuffled-cue training broke format; one targeted shift failed selectivity. Pythia supports plumbing checks only [DESIGN: What the Pythia record actually says].

## References

Entries use the design doc's author, year and arXiv ID strings. Unverified items from the design's check list are listed at the end and marked `[VERIFY]`; they are not used as support in the draft above.

- Guo et al., arXiv 2609.38866
- Ravulapalli and Chadha, arXiv 2609.31401
- Hidden Error Awareness, arXiv 2605.09502
- Xun, arXiv 2609.01048 (Lagged Coupling)
- Shih, Winnicki and Darve, arXiv 2606.29522
- Jia and Mu, arXiv 2609.25366
- lookbacks, arXiv 2505.14685
- Wu, Geiger and Milliere, arXiv 2505.20896
- Simon, Kunin et al., "There Will Be a Scientific Theory of Deep Learning", arXiv 2604.21691; open directions at learningmechanics.pub
- Bhupatiraju and Nyaupane, arXiv 2609.27038
- JetBrains-Research/REval, ICSE 2025, arXiv 2403.16437
- ScaleAI/SWE-bench_Pro (revision named in the design doc)
- Decodable-at-initialization control context: arXiv 2605.22488
- Nguyen, Pham and Nguyen (EMNLP 2026) `[VERIFY]`
- Heimersheim and Nanda (2024) `[VERIFY]`
- McGrath (2023) `[VERIFY]`
- Rushing and Nanda (2024) `[VERIFY]`
- Kurtulush, arXiv 2608.09942 (date) `[VERIFY]`
