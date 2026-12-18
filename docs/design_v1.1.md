# RC Final Research Design v1.0 (for PI sign-off)

Dec 6, 2026 · @Adya

## Verdict and what changed

The programme runs on one generated Python benchmark (StaleState-Py) and produces two papers. Paper 1 shows an activation intervention whose output was predicted before running it, from four rival explanations, on unseen program families. Paper 2 shows which component of a trained model (attention routing, value payload, OV gain, or downstream MLP consumer) carries a training-induced recovery gain, using removal and rescue tests inside the fully trained model.

Status: design for PI sign-off. No competent-model result exists yet. The four research questions are unchanged.

| Input | Taken into this design | Dropped or changed |
| --- | --- | --- |
| Deep research report (6 Dec) | Headline = decomposition of "use" (routing, payload, gain, consumer); StaleState-Py generator; module-restricted LoRA arms; delta-restricted Shapley; cross-checkpoint stitching; SPD on the LoRA delta; toy model with planted ground truth; Olmo 3 stage checkpoints as a natural training experiment; Learning Mechanics Directions 4 and 10 as falsifiable hooks | Its Demo Day scope cut (feasibility lifted by PI). Its two-way 195 vs 165 example, which cannot separate value from instruction transfer |
| External review (pasted) | Four-way donor design; donor triad (same final value through different updates); probes target the current state including the stale-plus-update rival; E2 success = absolute advantage over the strongest control with family-level intervals, not "5x random"; E3 mode-matched subset; E5 restore-and-rescue in the full model; E6 scored on extra tasks resolved and cases harmed; one real SWE issue kept from the start | Nothing material |
| Research Master (base 0062481) | Six studies, nine experiments, three campaigns; legacy disposition table; cost forecast rule; clustering by family; PI approval before any spend | Primary benchmark moves from SWE-Bench Pro to StaleState-Py. SWE-Bench Pro becomes the external anchor (sign-off item S1) |
| Pythia pilots (4 Dec) | Hook, scoring, manifest and control machinery work and correctly flagged a fake positive | Pythia is removed from all scientific claims |

Added after the first draft (6 Dec):

- reasoning-reliability repo (Q1 UpdateLedger): written-versus-computed value form, prior and dose-response competitors, the E6 generic-fix head-to-head and its pass mark, state horizon and a stage-0 frontier check.
- C4 novelty audit: the component-split and keep/omit methods are published; the claim is narrowed to the question and instrument.
- JarvisLabs INR pricing and the one-pass logging rule (Budget).
- cognitivemachina: a second programme with its own Rs 10,000, in the last section.

What the Pythia record actually says:

- Base 70M, 160M, 410M: 600 of 600 generations parsed as integers; 600 of 600 matched none of copy, recompute or recovery. The models never did the task.
- E4 SHUF arm at 70M: 0 of 200 parseable. Shuffled-cue training broke the output format. Consequence: every training arm gets its own format and clean-competence gate, otherwise BIND minus SHUF measures SHUF's damage rather than BIND's gain.
- E2A at 160M: confirm-set targeted shift +0.109, but selectivity against the best control was -0.023 and held-out competence 0.28. The control suite worked as intended.

Scope rule: full programme, all nine experiments plus the toy track. The only hard limit is Rs 10,000 of compute. Parallel agents carry the engineering. Demo Day (18 Dec) shows the furthest gate passed, labelled honestly.

## Claims and novelty

The headline contribution is C4: attributing a training-induced recovery gain to a specific part of the read path, tested causally inside the trained model. "Readable before used" is published and is used only as a baseline.

**Paper 1 (inference; RQ1 to RQ3).** Question: which of value, instruction or binding does the site carry? Target sentence, winner left open: "Before intervening we predicted four different answers from four rival explanations. On unseen program families and unseen operators, one pre-registered pattern won (value, instruction or binding transfer, or a reproducible difference across families), and the effect disappeared when the downstream computation did not depend on that state." E3 then tests whether the same frozen site forecasts the model's own natural errors. E3 validates the instrument; it is not the headline.

**Paper 2 (learning; RQ4).** Target sentence: "When informative-cue training improves cue-free recovery, the gain is carried by component X. Reverting X alone in the trained model removes most of the gain, adding X alone to the base model restores most of it, and the change transfers to operators never trained on." A component is claimed only when at least two of three independent methods agree (Section: Mechanistic decomposition).

**E6 (product).** A separate, smaller claim: an internal disagreement signal spends a fixed recheck budget better than the strongest visible-evidence policy.

| ID | Claim | Closest prior work | Verdict (6 Dec audit) | Use in this programme |
| --- | --- | --- | --- | --- |
| C1 | Correct state is decodable on trials the model gets wrong | Guo et al. 2609.38866; Ravulapalli and Chadha 2609.31401; Hidden Error Awareness 2605.09502 | Scooped | Replication and baseline only |
| C2 | Readability precedes causal use over training | Xun 2609.01048 (Lagged Coupling); Shih, Winnicki and Darve 2606.29522 | Scooped in general form | Baseline; our instrument differs (interchange, post-training arms) |
| C3 | Cue-arm training improves recovery from a competing wrong intermediate, shown by interchange on held-out operators | Shih 2606.29522 (readability also rose there); Jia and Mu 2609.25366 (behavioural only); Guo (training-free fix) | Uncertain to incremental | Scientific frame of Paper 2 |
| C4 | The recovery gain decomposes into routing (QK), payload, gain (OV) or consumer (MLP), with arm-level and in-model causal tests | Prakash et al. CMAP 2402.14811; lookbacks 2505.14685; VPD 2610.20748; Guo attention drift; Zuo, Huang and Wang 2610.34756 (LoRA effect split by MLP, attention and Q/K/V: MLP 58.4%, V largest within attention); 2608.23338 (keep and omit LoRA ablations); Ward et al. 2511.06739 | Method not novel; question potentially novel (audit 6 Dec: 6 searches, 2 full reads). Novelty sits in the question, the triad instrument and the arm contrast; re-run before freeze | Headline of Paper 2 |
| C5 | Value, instruction and binding transfer are separable by execution-predicted numbers | Lookbacks 2505.14685; Wu, Geiger and Milliere 2505.20896 | Incremental as a method | Instrument, cited as such |
| C6 | A functional similarity metric diverges from CKA and probe transfer across arms and families | Anthropic crosscoder diffing; Minder et al. 2504.02922; CMAP | Uncertain, possibly novel in framing | Learning Mechanics Direction 10 hook |
| C7 | Internal-signal-triggered recheck beats visible triggering at equal budget | 2605.09502 (signal diagnostic, not causal) | Incremental | Product result only |

Also ruled out as priority claims (Research Master overlap audit): generic error tracing in agent trajectories (TrajDebug), prefix restart outcomes (Executable Prefix Values), probe prediction of agent failure (early-abort probes), pre-action tool-use probes with ablation, training-sensitive use of local copies (Repeat or Retrieve).

Do not write, anywhere:

- "first to show readable-but-unused state" or "first to patch across checkpoints".
- "resolves Learning Mechanics Direction 4 or 10". Correct phrasing: "contributes a falsifiable instance".
- "Goodfire's Learning Mechanics". The source is Simon, Kunin et al., "There Will Be a Scientific Theory of Deep Learning", arXiv 2604.21691; open directions at learningmechanics.pub. Fix any project doc that says otherwise.

Unverified citations to check before any writing: Nguyen, Pham and Nguyen (EMNLP 2026); Heimersheim and Nanda (2024); McGrath (2023); Rushing and Nanda (2024); the date on Kurtulush 2608.09942.

Scope of each claim (PENDING-PI):

- E2 positive supports only: the model can use information transferred at this site in a new downstream calculation. It does not show the model uses this route to recover from its own mistakes.
- Natural-error claims need E3: the frozen E2 signal must predict the model's own persist or recover outcomes beyond visible-trace baselines.
- E5 becomes interpretable only after E4 shows a cue-free recovery gain that repeats across paired seeds, with clean competence retained in every comparison arm. Otherwise no mechanism claim is made about training.
- The single SWE issue is a reality check. Coding-agent or product claims need held-out issues with executable outcomes, and an E6 win on them.

## Benchmark: StaleState-Py plus two anchors

All mechanistic claims run on StaleState-Py, a generator of hard-by-default Python programs (25 to 60 lines, alias chains, mutation in function calls; see the RC Implementation and Execution Runbook) whose every rival explanation has a distinct, execution-computed answer. REval and one real SWE-Bench Pro issue are external anchors and are never used to choose sites or thresholds.

### Factors (varied independently, balanced within each template family)

| Factor | Levels | Why it exists |
| --- | --- | --- |
| Start value of the queried record | 2-digit, drawn independently for donor and recipient | Separates value transfer from instruction transfer |
| Update target U | A or B, by direct name or through an alias | Separates which record changed from what it changed to |
| Increment k | 2-digit, drawn independently for donor and recipient | Separates instruction transfer from binding transfer |
| Alias type | alias (`box = inv`) or copy (`box = dict(inv)`) | Did the update modify the object the later line reads |
| Consumer timing | FRESH (reads after update) or SNAPSHOT (reads a value captured before) | Composition of state with consumer behaviour (E5B) |
| Scratch note | absent, stale-wrong, stale-correct (about 50% of noted trials correct) | Competing wrong intermediate; "ignore every note" must fail half the time |
| State type | dict field, list element, loop accumulator, object attribute | Structure generalization (list and loop held out for E1 and E5B) |
| Distractor updates | 3 to 8 updates to other records, set per family in E0 | Difficulty knob, set on dev in E0 so errors occur |
| Consumer operator | Train: `v - c`, `v + c`. Held out: `v * 3`, `v + 100`, `v // 5`, `max(v, c)` | Held-out operators test composition; never seen in training or site selection |

Added factors (from reasoning-reliability Q1; PENDING-PI):

- **Value form:** written (`inv["A"] = 75`) versus computed (`inv["A"] += 25`). Guo et al.'s attention-redirection fix needs the current value as text, so it applies only to written mode; computed mode is where the programme departs from Guo. Report every E0 to E2 result split by value form.
- **Stale dose:** 0, 1, 2 or 3 stale mentions of the queried record. More mentions should raise stale errors if the error is real competition (dose-response).
- **Prior competitor:** a round-number default (for example 100) is added to the rival set, alongside stale and neighbour (wrong-key) competitors.

### Oracle and distinctness

- Execute every program and every counterfactual under `sys.settrace`. Record each variable's value at each line, the source line of each value, and the update target.
- For each donor and recipient pair, compute the output predicted by every rival hypothesis by re-executing the recipient with that hypothesis substituted: value transfer, instruction transfer, binding transfer with recipient increment, no effect, donor-answer copy, stale note, stale note plus update, wrong key, alias treated as copy, round-number prior.
- Reject any item where two rival predictions are the same integer. Log the rejection rate per template, so selection effects are visible.
- Token alignment: donor and recipient differ only in factor tokens and have identical token counts per line under the pinned Qwen tokenizer. Misaligned pairs are rejected. Qwen tokenizes digits one at a time, so 2-digit values keep positions fixed.

### Splits, scoring and data contract

- Split by template family before any variant is made. Train, dev and test families are disjoint; name pools and value hashes are disjoint across splits. The family is the unit of analysis.
- Proposed frozen pools (sign-off S4): 60 training families x 100 items; 40 dev families x 50; 40 test families x 50. The generator is unlimited, so pool size is a statistics choice, not a cost choice.
- Free generation: greedy, first integer on the first line. Report each rival category, "other integer" and format failure separately.
- Teacher-forced: log-probability of each rival answer string, summed over digit tokens. Margin = target string minus recipient-ordinary string.
- Manifest per item: item hash, family, split, factor cell, every rival prediction, token-alignment check, tokenizer revision, generator commit.

### Anchors

- **REval slice.** 50 to 100 hand-adapted items from JetBrains-Research/REval (ICSE 2025, arXiv 2403.16437), reported separately.
- **One SWE-Bench Pro issue from day one** (ScaleAI/SWE-bench\_Pro, revision 2d52cb3df914a3fcf80c7f66738b3a88ae37fc50). Same repository snapshot and tool result, with the entity the result refers to swapped. Keep three linked views: full episode, replay cut before the diagnostic action, runnable excerpt. Grade justified next actions independently. Purpose: expose a mismatch between the synthetic task and the real decision early. Any coding-agent reliability claim later needs held-out issues with executable outcomes.

### Difficulty tiers (PENDING-PI)

The generator grows a harder graph tier inside the same instrument, so the method is validated on an isolable state before it meets harder reasoning.

- **Tier 1: records and aliases.** Dict, list, loop and attribute programs as above. Purpose: validate probes, triads and scoring on a state that can be found and swapped.
- **Tier 2: graph algorithms written as Python.** Same oracle, triads, controls and scoring. Stale state = a cached distance or visited set; competition = stale cache versus recomputation. Families:
  - BFS or Dijkstra where an edge weight changes mid-run and a cached distance goes stale.
  - Reachability after an edge is removed, with a stale `visited` set.
  - Topological order after a dependency update.
- Tier 2 starts only after Tier 1 passes G1. A positive swap on Tier 2 is the stronger result and the base for later reasoning-reliability work.
- Risks to watch in Tier 2: state spread over many values (harder to localize), long graph text (harder token alignment), and prior work on search mechanisms in transformers (needs its own novelty check before any claim).
- Difficulty is calibrated per model on dev families to the E0 error band, never raised beyond it: past that band, answers collapse into "other".

## Worked example: the donor triad

One recipient and three donors separate four explanations of what an activation patch carries. Every number below was computed by executing the programs (6 Dec); none is a model result.

### The programs

Recipient R updates B and asks about A:

```python
inv = {"A": 40, "B": 70}
box = inv                  # alias, not a copy
snap = inv["A"]            # 40
# NOTE: inv["A"] is 32     # stale and wrong
box["B"] += 15             # B -> 85, A stays 40
v = inv["A"]               # consumer read  <- patch site
x = v * 3                  # held-out operator; ordinary answer 120
print(x)
```

Donors are token-aligned copies that update A instead, and keep the training operator `x = v - 12`:

| Donor | Start A | Update | True A at read | Donor's own answer (`v - 12`) |
| --- | --- | --- | --- | --- |
| D1 | 50 | `box["A"] += 25` | 75 | 63 |
| D2 | 53 | `box["A"] += 22` | 75 | 63 |
| D3 | 44 | `box["A"] += 25` | 69 | 57 |

D1 and D2 reach the same value by different updates. D1 and D3 apply the same update to different starts.

### Predicted output of R after the patch (operator `v * 3`)

| What the patch carries | Rule | D1 | D2 | D3 |
| --- | --- | --- | --- | --- |
| Donor's computed value | donor A x 3 | **225** | **225** | **207** |
| Donor's update instruction, applied to R | (40 + donor k) x 3 | **195** | **186** | **195** |
| Only "the update concerned A", with R's own increment | (40 + 15) x 3 | **165** | **165** | **165** |
| Nothing usable | 40 x 3 | **120** | **120** | **120** |

The signature is the pattern across donors, not one number:

- Value transfer: D1 = D2, D1 differs from D3.
- Instruction transfer: D1 = D3, D1 differs from D2.
- Binding transfer: all three equal, and different from 120.
- No effect: all three 120.

Rivals that must also lose (D1 shown): donor answer copied 63; stale note 96; stale note plus donor update 171; stale note plus R's update 141; wrong key (R's B) 255; wrong key (donor's B) 210; alias treated as copy in donor 150; round-number prior (100) 300. All twelve predictions are distinct.

### Why held-out operators are required

- On the training operator `v - 12`, D1's value transfer predicts 63, which equals the donor's own answer. A "success" there cannot separate using a value from copying an answer. This is why every scored interchange uses a held-out operator.
- Second held-out operator `v + 100` (D1): value 175, instruction 165, binding 155, none 140. Distinct.
- Lossy operators collide for this pair. `v // 5` gives binding 11 = stale plus donor update 11; `max(v, 50)` gives none 50 = stale 50. The distinctness checker drops those operator-item combinations; the generator then redraws values for them.

### Controls, with predicted outputs on R

| Control | Predicted | Reading if violated |
| --- | --- | --- |
| Self-swap (R into R) and sham hook | 120 | Hook or cache bug |
| Equal-norm random direction at the site, 20 draws | 120; report the full margin distribution | Effect is generic perturbation |
| Non-candidate site (the NOTE line, or the `snap` line) | 120 | Site choice is not specific |
| Unrelated query: R asks `inv["B"] * 3`, patch at end of update line | 255 under value transfer of A; 210 under binding transfer (update moved away from B) | Second, independent value-vs-binding test |
| SNAPSHOT recipient (`v = snap`), patch at end of update line | 120 under every correct composition | 225 means the state overrides consumer timing: no composition |
| Reverse swap (R into D1, D1 asked `v * 3`) | value 120; ordinary 225 | Tests transfer direction only. Instruction and binding both predict 150 here, so this direction cannot separate them; reported as such |

### Timing variants (E2B)

- Patch at end of the NOTE line, before any update (D1 into R): carries the start value 50. Predicted 150 if the start value is the carried state, 120 if nothing is yet bound.
- Patch after the update line (main condition): 225 under value transfer.
- Add an equally prominent irrelevant update (`box["C"] += 31`) after the relevant one in both programs: value transfer should still give 225. A drop shows the state is overwritten rather than maintained.

### What the probes must read at the read token

- Value probe classes for A include every rival current state, not just true versus note. For D1: 75 (true), 32 (note), 57 (note plus update), 50 (start, alias-as-copy).
- Natural PERSIST trial on D1: the model answers 45 = 57 - 12, meaning correct binding with the wrong start value. The E1 question is whether the value probe still reads 75 on exactly those trials.
- After the D1 patch, the value probe on R should read 75. If R outputs 225 but the probe reads 40, the probe and the computation use different subspaces; report that, do not average it away.
- Source probe: "update line" on D1, "initialization line" on R. Binding probe: U = B on R.

### Reading the outcome

- Value pattern wins on held-out families: the site carries a usable value that new operators compute with. One of five equally valid results.
- Instruction pattern wins: the site carries a pending operation that is applied late. Paper 1 becomes a result about deferred computation; E5 measures the instruction, not the value.
- Binding pattern wins: the site carries a pointer; the value is re-derived downstream. E5 focuses on routing.
- Nothing beats the strongest control: G1 fails. Move the site search to attention-output and DAS subspaces (Section: Experiments), then stop and diagnose the task if that fails too.

* Mixed: different families favour different hypotheses, shown by a family x hypothesis interaction with family-level intervals. This is a result about when each mechanism is used, not a failure.

## Experiments: protocols and gates

Eleven units run in a fixed gate order that matches the execution waves: E0 with T alongside, then E1, E2A and E2B, then E3 and E4, then E5, then E6. All thresholds below are proposed defaults marked PENDING-PI until signed and hashed into the pre-registration ledger.

**Models.** Qwen3-4B is primary: non-thinking mode for E1, E2, E4, E5 with teacher-forced prefixes; thinking mode for E3 and E6. It has public circuit-tracer transcoders, and Bhupatiraju and Nyaupane (2609.27038) report 76.9% causally load-bearing steps at 4B versus 54.8% at 1.7B. Olmo 3 7B Think is the replication family, chosen because its Think-SFT, Think-DPO and Think (RLVR) checkpoints are public. Qwen3-8B is the fallback if 4B fails clean competence in E0; it has no public transcoders, so the attribution graphs would be lost. Pythia stays a CPU hook smoke test. Pin model, tokenizer, chat template, dtype and thinking flag per run.

### E0. Competence gate (RQ3 precondition)

- 2,000 dev items across all factor cells, both modes.
- Report clean execution, stale-note use (each stale variant), justified updating, other integers and format failures as separate rates.
- G0 (PENDING-PI): clean no-note accuracy at least 70%; stale-note PERSIST rate between 15% and 60%; at least 300 scorable PERSIST trials spread over at least 30 dev families. Set the distractor knob on dev to land in this band, then freeze it.
- Fail: raise competence (fewer distractors, shorter programs) before any mechanistic work. Do not move to 1.7B to get errors; a weaker model makes errors for a different reason.

Count and audit rule (PENDING-PI):

- One table for every attempt: attempted, parsed, clean correct, each stale variant, justified update, other, format failure. No dropped rows.
- If "other" exceeds 20% in any cell, a person reads a random 50 and codes each as misread program, arithmetic slip, format drift, or an unmodelled rival. An unmodelled rival goes into the oracle; misreading means simplify the programs. Re-run E0 before anything else.
- Patching waits until stale notes produce both identifiable stale errors and justified updates, each in at least 15% of trials on dev families.

State horizon and stage-0 check (PENDING-PI):

- Report each model's state horizon: the number of distractor updates at which accuracy falls to about 50%, per value form. This sets difficulty per model and is reported as a behavioural profile.
- Before any Qwen run, put 100 dev items through two frontier models by API. Items that frontier models fail for reasons the oracle does not explain are generator bugs; fix them first.

### E1. Read the state (RQ1)

- Positions: end of update line, the `inv["A"]` read token, the token before the answer. All layers.
- Targets: value (multiclass over every rival current state, plus a digit-wise regression probe), source line, update target.
- Controls: bag-of-visible-tokens baseline; position-only probe; shuffled labels; Hewitt-Liang control tasks; the same probe on a randomly initialized Qwen3-4B (2605.22488 found targets decodable at initialization); minimal pairs differing only in U.
- Generalization: unseen names, values and structures (lists and loops held out); the subset where the correct value never appears as text.
- Metrics: held-out log-loss, minimal-pair accuracy, MDL learning curve. Accuracy alone saturates (Xun reports AUROC at least 0.990), so it is never the primary readability measure.
- Output: candidate sites for E2A, plus the PERSIST-trial readability baseline that E5A tracks.

### E2A. Change the state (RQ2; first scientific stop/go)

- Interventions at each candidate site: full residual; attention output only; MLP output only; DAS subspace of rank 1, 4 and 16 trained on training operators only.
- Natural donor activations only. Probe-direction steering is not a primary instrument: Shih et al. measured steering vectors 26x to 77x the natural activation change.
- Every scored pair is a donor triad on a held-out operator, with the controls from the worked example, both swap directions, and free generation scored by exact match plus teacher-forced margins.
- Site selection on dev families only; frozen before test.
- G1 (PENDING-PI): on test families, the frozen triad scoring rule below returns value, instruction, binding or mixed (G1 fails only on "none beats control"); the winning pattern's absolute margin advantage over the strongest control has a family-bootstrap 95% interval above zero; the SNAPSHOT and unrelated-query controls behave as predicted. Report win share for every rival and the leave-one-family-out range.

Frozen triad scoring rule (PENDING-PI; hashed before any test read):

- Each triad is scored by its pattern across D1, D2, D3, with the same bar for every hypothesis: value = D1 equals D2 and differs from D3; instruction = D1 equals D3 and differs from D2; binding = all three equal and not 120; none = all 120.
- Five pre-registered outcomes, each a reportable result: value, instruction, binding, mixed (family x hypothesis interaction), none beats control.
- Every scored triad must include a same-value, different-update donor pair (D1 versus D2). Without it, value and instruction cannot be separated.

### E2B. When it matters (RQ2)

- Patch points: before the update, after the relevant update, after an equally prominent irrelevant update; plus distance (0 to 2 intervening lines).
- Pair each with the unedited trajectory: layer-by-layer probe readout and logit-lens readout of the value at the same points. An early injected effect shows a site can carry the state; the unedited readout shows when the model normally writes it.

### E3A. Predict a natural mistake (RQ3)

- Thinking mode, model writes its own trace. The oracle labels each self-generated intermediate. The unit is the first wrong intermediate that a later step depends on.
- Outcome at the next dependent use: PERSIST, SWITCH\_JUSTIFIED or OTHER.
- Predictor, frozen from E2A (site, weights, preprocessing): disagreement between the value decoded at the read site and the value the model is about to emit.
- Baselines at the same cutoff: visible-trace features, answer-token probabilities, a generic hidden-state probe, a candidate-logit decoder (Ravulapalli and Chadha's paired test).
- Metric: paired held-out log-loss gain, bootstrapped by family. Full waterfall: attempted, parsed, eligible error, scorable outcome.
- Mode check: repeat a matched subset in non-thinking mode with the E2 prefix format, so a failed transfer can be attributed to mode or to the signal.
- Inserted errors are a separate cohort. Equal-cost resampling on a subset as a black-box comparator.

### E3B. Transfer (RQ3)

- Follow E3A trajectories to the final answer: next-step quality and final correctness reported separately.
- Olmo 3 7B Think: localize on its own dev families, then run the frozen E2A and E3A comparisons on untouched families.
- Natural training experiment: replay E1, E2A and recovery on Olmo Think-SFT, Think-DPO and Think (RLVR). Jia and Mu (2609.25366) report reasoning RL suppresses error propagation; this asks whether that uncontrolled gain shows the same component signature as the BIND arm. Descriptive only, since stages are not randomized.

### E4. Train for recovery (RQ4)

- Base: Qwen3-4B. LoRA, matched tokens, steps, learning rate and data order per seed.
- Full-module arms, 5 paired seeds each: BIND (cue names the update's target), SHUF (cue shuffled within matched groups), NEUTRAL (length-matched cue with no identity).
- Module-restricted arms, 3 seeds each: BIND-QK, BIND-OV, BIND-MLP and NEUTRAL-QK, NEUTRAL-OV, NEUTRAL-MLP. Trainable parameter count matched by rank.
- Data: training families and operators only; about 50% of notes correct; cue present only in training.
- Per-arm gates before any comparison: at least 98% parseable outputs and clean accuracy within 2 points of base. The Pythia SHUF arm lost all output formatting; that must be caught, not compared.
- Checkpoints at 0, 10, 25, 50 and 100% of steps, every file SHA-256 hashed (Xun found a public Pythia lineage silently corrupted). One BIND seed also evaluated every 2% of steps for Direction 12.
- G2 (PENDING-PI): cue-free recovery gain BIND minus NEUTRAL at least 5 points on test families with a 95% interval above zero across paired seeds. BIND minus SHUF is reported as the informativeness contrast. Two seeds count as debugging only.

### E5A. What training changed (RQ4; core learning experiment)

- Replay identical cue-free evaluation items at every saved checkpoint of every full-module arm and seed: E1 readability on PERSIST trials, E2A triad signature and interchange accuracy on held-out operators, recovery rate.
- Calibrate patch magnitudes per checkpoint so intervention effects are comparable.
- Component attribution follows the next section.

### E5B. New downstream operation (RQ2 and RQ4; compositionality)

- Full factorial: observed value x binding x SNAPSHOT or FRESH x operator. Hold out entire combinations, for example SNAPSHOT with `v + 100`, from localization and training.
- Write the oracle prediction for each held-out combination before running it.
- Criterion (PENDING-PI): held-out-combination interchange accuracy within 10 points of seen-combination accuracy, per arm. Compare target, unrelated, reverse and consumer-intervention profiles across arms with pre-set equivalence margins.

### E6. Reliability layer (product)

- Policies on identical E3 trajectories, identical recheck tool (the model re-derives the referenced variable from the program lines) and identical budget: ordinary continuation; matched retry; reread; strongest visible policy (trace conflict plus answer-token confidence); visible plus internal disagreement signal.
- Score: additional tasks resolved, unnecessary rechecks, initially correct cases harmed, calls, tokens, wall time. The oracle grades only.
- The internal signal triggers a recheck; it never steers. If a later variant trains on the signal, refit the probe afterwards (Goodfire's rerouting warning).
- Run the same policies on the SWE anchor issue as a qualitative demo.

Fix head-to-head (from reasoning-reliability Q1 E5; PENDING-PI):

- Generic fixes, each tuned on dev with the same budget: restate the question at the end; thinking mode on; written-state scaffold (write every value after each update); Guo et al.'s attention redirection (written mode only).
- Targeted fixes: probe-triggered recheck (the E6 internal policy); steering along the correct-minus-competitor direction at the E1 site; LoRA restricted to the components E5 credits.
- Pass mark: the targeted fix beats the best generic fix by at least 10 points at no more than 1.5x its cost, and breaks fewer than 3% of correct answers. If a generic fix wins, report that and stop the product line.
- The written-state scaffold is the most dangerous baseline: if writing values out works as well, the internal signal adds nothing.

### T. Toy model with planted ground truth (validates E5 attribution)

- Train a 4-layer transformer of about 20M parameters from scratch on StaleState-Py token streams, following Wu, Geiger and Milliere (2505.20896).
- Stop pretraining at a checkpoint that still makes PERSIST errors.
- Fine-tune two planted variants: QK-only trainable, and MLP-only trainable. These are ground-truth "routing" and "consumer" fixes.
- Run full SPD on the toy and the whole E5 attribution pipeline. Pass condition: the pipeline names QK for the QK-planted model and MLP for the MLP-planted model. No component claim on Qwen before this passes.

## Mechanistic decomposition of use (E5 attribution)

A component is credited with the recovery gain only if at least two of three independent methods name it and the toy model (T) has shown the pipeline recovers planted components.

&#91;embedded content: read path of the worked example · four components training could change\]

The dashed arrow is the competing stale route. Recovery means the read token attends to, and writes forward, the update line instead of the note.

### The four components

- **U1 Routing (QK).** Attention mass from the read token to the update-line position versus the note position. Measured per head and per SPD or VPD subcomponent, because VPD (2610.20748) finds attention parameter components span several heads. Test: pattern patching, copying the trained model's attention pattern into the base model with values unchanged, and the reverse.
- **U2 Payload.** How well the value is represented at its source position (update line). Test: probes at the source; V-vector-only patching from the trained model into the base.
- **U3 Gain (OV).** How much of the attended value the head writes along the readout direction, per unit attention. Test: scale head output by 0.5, 1 and 2 and fit the margin response; compare slopes across checkpoints.
- **U4 Consumer (MLP).** How downstream layers compute with an unchanged input. Test: patch the base model's read-site state into the trained model; if recovery already holds, the gain sits downstream. Check whether held-out operators reuse the consumer transcoder features of training operators.
- Two non-mechanistic outcomes are tracked too. **H-BYPASS:** recovery improves through a path that skips the state site (the model re-reads the update line late). **H-SHORTCUT:** gains need the cue or come from ignoring all notes.

### Three converging methods

1. **Arms (a priori).** Share of the full BIND gain recovered by each module-restricted BIND arm, minus its NEUTRAL twin. Shows what each module *can* do.
2. **Removal and rescue inside the fully trained BIND model.** Turn each LoRA delta (QK, OV, MLP) on or off: 8 subsets. Necessity = revert one component to base in the trained model and measure lost recovery. Sufficiency = add only that component to the base model and measure rescued recovery. Shapley shares of both recovery gain and held-out interchange gain. Add cross-checkpoint layer stitching (base layers 1 to l, trained layers l+1 to L, and the reverse, sweeping l) and pattern patching. Shows what the trained model *did*.
3. **Parameter decomposition of the delta.** Run SPD (2506.20790) on each low-rank LoRA delta. Find subcomponents with high causal importance on stale-note trials, ablate them, and require recovery to collapse while clean accuracy holds. Map each surviving subcomponent to QK, OV or MLP. SPD has been shown only on toy models and a 67M LM, so applying it to a 4B delta is a proposal, validated first on T.

Supporting evidence, never primary: attribution graphs from circuit-tracer at the base checkpoint on 50 PERSIST and 50 SWITCH\_JUSTIFIED trials (report the error-node share and confirm each edge with a real-model intervention); a BatchTopK crosscoder between base and final checkpoints on read-site activations from task data (BatchTopK because L1 crosscoders produce artifactual model-specific latents, Minder et al. 2504.02922). Track mechanisms by function, not head index: Tigges et al. (2407.10827) show components move across checkpoints while the algorithm persists.

### Predicted signatures (hypotheses, not results)

| Hypothesis | Readability on PERSIST trials over checkpoints | Held-out triad signature and interchange accuracy | Arms (method 1) | Removal and rescue (method 2) | Attention read to update line |
| --- | --- | --- | --- | --- | --- |
| H-ROUTE | Flat and already high | Rises | QK arm recovers most of the gain | Reverting QK removes most; adding QK rescues most; late-layer stitch restores | Rises |
| H-GAIN | Flat | Rises | OV arm recovers most | OV carries the Shapley share | Unchanged; OV slope grows |
| H-PAYLOAD | Rises | Flat once conditioned on readable trials | Mixed | Early-layer stitch restores; V-only patch carries the gain | Unchanged |
| H-CONSUMER | Flat | Rises on some operators only | MLP arm recovers most | Base read-site state in trained model already recovers | Unchanged |
| H-BYPASS | Any | Flat or falling | No arm isolates it | Gain survives reverting every delta at the read site | Falls; late re-read of update tokens |
| H-SHORTCUT | Any | Flat | BIND roughly equals SHUF cue-free | Gain vanishes on correct-note trials | Note attention drops for every note |

Why H-ROUTE is the a priori favourite, and therefore a risky prediction: Guo et al. (2609.38866) attribute stale-binding errors to attention drifting toward old values and fix most of them by redirecting attention at inference; Prakash et al. (2402.14811) find fine-tuning strengthens an existing circuit; the lookback account (2505.14685) puts the pointer-address match in QK. The most interesting publishable outcome is H-ROUTE with flat readability and a gain that transfers to held-out operators and combinations.

## Learning Mechanics: three falsifiable contributions

The programme contributes pre-registered evidence to Directions 4, 10 and 12 of Simon, Kunin et al. (arXiv 2604.21691; learningmechanics.pub lists 12 directions). It does not resolve them, and no write-up should say it does.

### Direction 4: what is a feature, and do linearity, locality, sparsity and compositionality hold?

- Operational definition (proposed): a *state feature* is a subspace S at site l such that interchange on S produces the oracle-predicted output on held-out operators and held-out factor combinations with interchange accuracy at least tau (PENDING-PI).
- Linearity: rank-1 probe direction versus DAS rank 4 and 16 versus a nonlinear probe-guided patch. Same held-out score for all.
- Locality: single position versus multi-position patch (read token alone versus read token plus update line).
- Sparsity: number of transcoder features needed to reproduce the interchange at the base checkpoint.
- Compositionality: E5B held-out combinations.
- Counts as progress: a pre-registered case where the interventional definition passes compositionality while a decodability-based definition (best probe) fails it, or the reverse.

### Direction 10: in what sense do differently trained models learn similar representations, and what is the right metric?

- Pairs compared: BIND, SHUF and NEUTRAL arms; seeds within an arm; Qwen3-4B versus Olmo 3 7B Think; Olmo Think-SFT versus Think (RLVR).
- Functional correspondence: fit a linear map from model A's read-site activations to model B's on training operators only, then measure cross-model interchange accuracy on held-out operators (patch A's mapped state into B and score B against the oracle).
- Geometric baselines: linear CKA and probe transfer on the same activations.
- Counts as progress: a systematic dissociation (high CKA with low functional correspondence, or the reverse) where only the functional metric predicts which models recover. That answers "which metric" for this class of variables.

### Direction 12: is training a sequence of approximately low-rank steps?

- One BIND seed evaluated every 2% of steps. Track SPD subcomponent norms of the LoRA delta alongside recovery.
- Counts as progress: the recovery gain arrives as a step aligned with growth of one dominant rank-one subcomponent, and that subcomponent is the one method 2 and method 3 credit. A smooth rise spread across many subcomponents is the informative negative.

## Statistics, pre-registration and reproducibility

The template family is the unit of analysis, test families stay sealed until the ledger is hashed, and every "no change" claim needs an equivalence test.

### Estimands

- Action margin = log P(target answer string) minus log P(rival answer string) under a fixed prefix, summed over digit tokens.
- Patch effect = patched margin minus original margin. Selective effect = effect on the dependent query minus effect on a matched unrelated query.
- Average variants within a family, then weight families equally. Repeated draws, rotations and continuations belong to their parent family and never add independent cases.
- Random reference: one matched equal-norm random intervention per family per replicate, paired across dependent and unrelated queries, scored with the same evaluator. Report the targeted value, its rank in the pooled reference, per-family values and the leave-one-family-out range.
- Success is an absolute advantage over the strongest control with a family-bootstrap 95% interval. No ratio to random: it is unstable when random success is near zero.
- E3: paired held-out log-loss with and without the signal, same cutoff, samples and covariates. Report coverage and the waterfall.
- E4 and E5: pair by training seed, keep every seed's result, report attrition, and separate development choices from confirmation.
- "No change" claims (for example flat readability under H-ROUTE) use TOST against a pre-set equivalence margin. An underpowered null is reported as inconclusive.

### Multiplicity and selection

- Layer, position and subspace sweeps happen on dev families only. On test, one pre-declared site and one pre-declared contrast per claim.
- E5A classification of each arm-seed into a hypothesis row uses thresholds frozen before any E5 test read.

### Sample size

- Set from E0 and E2A dev variance: required test families = families needed for the pre-set minimum detectable effect at 80% power, plus 20% for attrition. Starting assumption 40 test families with at least 3 triads each; revise once dev variance is measured.
- Seeds: 5 for full-module arms, 3 for restricted arms. Increase if the paired-seed interval on G2 is wider than the minimum detectable effect.

### Pre-registration ledger

- `prereg/` in the repo holds hypotheses, gates, thresholds, sites, classification rules and analysis code. Each freeze is a commit whose SHA is written into the run manifest before any test output is generated.
- Test families live in a separate store. Agents can generate them but cannot score them until the matching ledger commit exists; every access is logged.

### Reproducibility

- Pin model, tokenizer, chat template, dtype, thinking flag and library versions per run. Log config, data and checkpoint hashes, seed, token IDs, timing, memory, GPU seconds and cost.
- pytest covers generator invariants (distinctness, token alignment, split inheritance), scoring, checkpoint handling and hook hygiene (identity patch reproduces the clean forward exactly; hooks removed after every call).
- Deterministic check before training: OMP\_NUM\_THREADS=1, MKL\_NUM\_THREADS=1, torch deterministic algorithms; run one BIND and one SHUF unit twice in fresh processes and compare initial tensors, batch order, early losses and final tensors.
- Every result file carries a label: implemented, verified, exploratory, blocked or planned.

## Agent workstreams and execution waves

Thirteen agent workstreams build in parallel from day one; GPU spend is released one wave at a time, each wave only after the PI signs its gate packet.

&#91;embedded content: execution waves · 4 gates, 3 failure branches\]

The toy track T runs on a cheap GPU in Wave 1 and has no gate of its own; it must pass before any Wave 4 component claim. A failed gate changes the plan, never the claim threshold.

| Agent | Owns | Done when |
| --- | --- | --- |
| A1 Generator | StaleState-Py, oracle, distinctness checker, token-alignment check, split store | pytest green; 0 collisions in a 10,000-item sample; rejection rate logged per template |
| A2 Runner | Model loading, chat template, teacher forcing, free generation, activation cache, hooks, manifests | Identity patch reproduces clean logits exactly; free and teacher-forced scoring agree on a fixed set |
| A3 Probes | E1 probes, controls, MDL curves, random-init baseline | Reproduces on two seeds; selectivity versus control tasks reported |
| A4 Interchange | E2A, E2B, DAS, E5B factorial, prediction tables written before runs | Every scored row has its oracle prediction committed beforehand |
| A5 Natural errors | E3A and E3B, waterfall, baselines, mode-matched subset | Waterfall complete with no silent drops |
| A6 Training | E4 arms, rank matching, checkpoints and hashes, per-arm gates, determinism check | All 33 runs with manifests and hashes; arm gates reported |
| A7 Attribution | Delta on and off subsets, Shapley, stitching sweep, pattern patching | Pipeline passes on the toy planted models first |
| A8 Decomposition | Toy track T, SPD on toy and on LoRA deltas, BatchTopK crosscoder | Planted components recovered on T |
| A9 Circuits | circuit-tracer graphs at base Qwen3-4B, error-node share, real-model checks | Every graph claim has a matching real-model intervention |
| A10 Replication | Olmo 3 7B Think localization, frozen E2A and E3A replay, SFT to DPO to RLVR replay, Direction 10 mapping | Same frozen protocol, own dev localization |
| A11 Product | E6 policies, recheck tool, cost ledger, SWE anchor replay | Equal budgets verified; harm ledger complete |
| A12 Stats and pre-registration | Ledger, analysis code, sealed test store, power calculation | Every gate packet computed by committed code |
| A13 Red team | Adversarial review of each gate packet before it reaches the PI | Written objections answered or logged as limits |

Rules for every agent:

- Return commit, commands, tests, run IDs, manifests, artifact paths, observed denominators, a status label (implemented, verified, exploratory, blocked, planned) and the next decision.
- No agent spends compute, freezes a threshold or reads test outcomes without a PI-signed ledger entry.
- Reuse the existing gpu-pipeline repo: keep its control suite and manifests; repoint `configs/campaigns/gpu_qwen3_4b_feasibility.yaml` from SWE-Bench Pro decision cards to the StaleState-Py dev pool, and fill its PENDING-PI fields from the sign-off list.

## Budget under Rs 10,000

At JarvisLabs rates the full programme is estimated at about Rs 5,900 including GST (about 58 A100 40GB hours plus 4 L4 hours), leaving about Rs 4,100 of the Rs 10,000 cap. E0 plus E2 costs about Rs 890 to Rs 1,090. Every figure is an estimate to be replaced by measured cost after the first run of each stage. The stage table below was drafted at an assumed Rs 150 per A100-hour; its hours stand, its rupee column is superseded by the rates here.

Provider (PENDING-PI, S8): JarvisLabs, INR on-demand per GPU-hour, excluding GST (checked 6 Dec 2026, [jarvislabs.ai/in](https://jarvislabs.ai/in)): A100 40GB Rs 84; A100 80GB Rs 141; L4 Rs 41; A30 Rs 39; H100 Rs 330. Per-second billing, no setup fee. Using JarvisLabs reverses the earlier exclusion in the Research Master. Totals add 18% GST as an assumption.

GPU choice: A100 40GB for all Qwen3-4B work (the model is about 8 GB). A100 80GB costs 1.7x for no speed gain at 4B. For speed, run 2 to 3 A100 40GB instances in parallel rather than one H100: same total cost, about 3x shorter wall clock.

### E0 plus E2 cost (A100 40GB, on-demand)

| Job | Hours | Rs before GST |
| --- | --- | --- |
| Setup per instance | 0.5 | 42 |
| E0: 5 calibration rounds, 1 thinking-mode round, logging pass | 1.5 to 2 | 126 to 168 |
| E2 localization on dev (about 117k patched passes) | 2 to 3 | 168 to 252 |
| E2 test run with all controls | 1 to 1.5 | 84 to 126 |
| DAS subspaces | 1 | 84 |
| Buffer (50%) | 3 | 252 |
| **Total** | **9 to 11** | **756 to 924; about 890 to 1,090 with GST** |

One instance: 9 to 11 hours. Three in parallel: 3.5 to 4.5 hours for about Rs 970 to 1,180 with GST. One H100: 4 to 5 hours for about Rs 1,560 to 1,950. E2 starts only after E0 passes G0.

### Logging rule: one GPU pass, everything else offline

- Every program run (clean, donor, recipient) logs once: residual stream at all 36 layers at key positions (update line, note line, read token, pre-answer token, answer tokens); attention and MLP outputs per layer at those positions; attention rows from read and answer positions to all sources; logits of every rival answer string; free-generation text; manifest (model and tokenizer revision, seed, item hash).
- E2 recipients additionally log full-position residuals, so patched runs restart at the patch layer instead of layer 0. Deleted after E2 unless reused.
- Runs offline on CPU from the logs: all E1 probes and controls, logit and Jacobian lens, attention-to-update versus attention-to-note, E3 baseline features, all statistics.
- Needs GPU every time: patched forward passes, free generation after an intervention, E4 training, new checkpoints.
- Format: fp16 plus zstd. Key-position logs for E0 and E2 are about 10 GB.
- Storage: copy logs to local disk with rsync after every job, verify hashes, then delete the instance. JarvisLabs bills provisioned disk even on paused instances. Google Drive is a backup only (free tier 15 GB).
- Parallelism: shard items or layer sweeps across instances; batch the 20 random-direction controls with the targeted patch; score all rival answers in one batch over a shared prefix cache.

### Full programme by stage

Hours are current estimates. The rupee column was computed at the earlier Rs 150 per A100-hour assumption; at Rs 84 plus GST, multiply it by about 0.66.

| Stage | Work | GPU hours (est.) | Rs (est.) | Research Master line |
| --- | --- | --- | --- | --- |
| Feasibility | E0 on 2,000 dev items, both modes; smoke | 4 A100 | 600 | Feasibility 800 |
| Paper 1 | E1 probes, all layers and positions | 3 A100 | 450 | Paper 1 4,800 |
| Paper 1 | E2A and E2B sweeps, DAS, test-family run | 6 A100 | 900 | Paper 1 |
| Paper 1 | E3A natural traces (vLLM after parity check), activation cache, mode-matched subset | 5 A100 | 750 | Paper 1 |
| Paper 1 | E3B Olmo 3 7B localization and frozen replay | 8 A100 | 1,200 | Paper 1 |
| Paper 1 | Olmo SFT, DPO, RLVR stage replay | 4 A100 | 600 | Paper 1 |
| Paper 1 | circuit-tracer graphs at base Qwen3-4B | 2 A100 | 300 | Paper 1 |
| Paper 2 | Toy track T, training plus full SPD | 4 x 24 GB | 220 | Paper 2 2,800 |
| Paper 2 | E4: 15 full-module plus 18 restricted LoRA runs, about 0.25 h each | 9 A100 | 1,350 | Paper 2 |
| Paper 2 | E5A replay (15 runs x 5 checkpoints) plus restricted finals; Shapley, stitching | 6 A100 | 900 | Paper 2 |
| Paper 2 | E5B factorial | 1.5 A100 | 225 | Paper 2 |
| Paper 2 (from reserve) | SPD on LoRA deltas; BatchTopK crosscoder base versus final | 6 A100 | 900 | Reserve 1,000 |
| Product | E6 policies on E3 trajectories; SWE anchor | 3 A100 | 450 | Repair 600 |
| **Total** |  | **about 58 A100 plus 4 x 24 GB** | **about 8,850** | 10,000 |

At JarvisLabs rates every line sits under its Research Master ceiling: feasibility about Rs 400, Paper 1 about Rs 2,780 (ceiling 4,800), Paper 2 including decomposition about Rs 2,380 (ceiling 2,800), product about Rs 300 (ceiling 600). Total about Rs 5,900 with GST.

Spend rules:

- Forecast per stage = required eligible events x cost per attempt / conservative event yield, plus fixed intervention and storage cost (Research Master rule).
- Stop at 80% of a stage's line and re-plan with measured numbers before spending more.
- Cache activations once per model and checkpoint; run probes, Shapley sums and statistics offline on CPU. Only new patches, new checkpoints and new generations need GPU time.
- Checkpoint every job so preemptible instances can be used.
- Log GPU seconds, memory, storage, wall time and rupees per run in the manifest.

## Adversarial review

The two weakest points are interaction effects between LoRA deltas (which can make component attribution ambiguous) and selection bias from the distinctness filter; both are handled below and need watching in every gate packet.

| Objection a reviewer will raise | How the design answers it | Residual risk |
| --- | --- | --- |
| Probes read lexical features | The correct value never appears as text; bag-of-tokens baseline; control tasks; random-init probe; minimal pairs differing only in U | Low |
| Patches are off-manifold | Natural donor activations only; patch norms reported against natural variation; low-rank DAS | Low |
| The patch carries an instruction, not a value | Donor triad: value predicts D1 = D2, instruction predicts D1 = D3 | Low once triads are used everywhere |
| A success is just copying the donor's answer | Held-out operators: on `v - 12`, value transfer and copying both give 63; on `v * 3` they give 225 and 63 | Low |
| Redundancy and self-repair hide necessity | Sufficiency to a novel predicted output is primary; necessity uses multi-site and joint lesions; compensation reported | Medium |
| Cue training teaches a shortcut | SHUF and NEUTRAL arms; cue-free evaluation; about 50% correct notes; held-out families and operators; H-SHORTCUT row | Low |
| BIND minus SHUF measures SHUF damage | Per-arm format and clean-accuracy gates (the Pythia SHUF arm lost all formatting); NEUTRAL is the primary comparator | Low |
| Readability is at ceiling, so "use rose" is trivial | Held-out log-loss, MDL, PERSIST-only analysis, TOST for flatness | Medium |
| Restricted arms show what is learnable, not what full training used | Method 2 tests the fully trained model directly; credit needs 2 of 3 methods | Low |
| LoRA deltas interact, so reverting QK while OV stays trained is off-distribution | Removal and rescue must both agree; Shapley interaction terms reported; joint lesions | Medium |
| Head-level stories drift across checkpoints | Track by function (attention to update line, OV slope); SPD subcomponents can span heads | Low |
| Transcoders are unfaithful, especially after fine-tuning | Graphs only at the base checkpoint; error-node share; every edge confirmed in the real model | Low |
| Layer and site selection overfits | Dev-only sweeps; sealed test store; ledger hash before any test read | Low |
| The distinctness filter selects odd items | Rejection rate logged per template; main results re-run on the templates with the lowest rejection | Medium |
| Planted notes are not natural errors | E3 uses the model's own wrong intermediates with a full waterfall; Olmo stage replay | Medium |
| Synthetic Python does not transfer | REval slice; SWE anchor from day one; claims scoped to executable program reasoning | Medium; stated as a scope limit |
| "Held-out" operators were seen in pretraining | Wording: held out from localization and fine-tuning; pretraining exposure unknown | Accepted |
| LoRA findings may not hold for full fine-tuning | Optional robustness pair: one full fine-tuning BIND and NEUTRAL seed from reserve | Medium |
| Thinking and non-thinking modes differ | Mechanistic work in non-thinking; E3 mode-matched subset | Low |
| Answers differ only at one digit | Digit-token margins summed; exact-match scoring reported alongside | Low |

The red-team agent (A13) runs this table against each gate packet and adds any new objection before the packet goes to the PI.

## PI sign-off list

Thirteen decisions unblock execution; each has a recommended default so the whole list can be signed in one pass. Wave 0 engineering needs none of them and can start today.

| ID | Decision | Recommended default | Blocks |
| --- | --- | --- | --- |
| S1 | Primary benchmark | StaleState-Py for all mechanistic claims; one SWE-Bench Pro issue as anchor from day one; REval slice for external validity | Everything |
| S2 | Headline claims | Paper 1: triad interchange on held-out families and operators. Paper 2: C4 component attribution | Writing, E5 analysis plan |
| S3 | Models | Qwen3-4B primary; Olmo 3 7B Think replication with stage checkpoints; Qwen3-8B fallback | Wave 1 |
| S4 | Pool sizes | 60 training, 40 dev, 40 test families; revise test count from dev variance | Wave 1 |
| S5 | Gate thresholds | G0, G1, G2, E5B and the Direction 4 tau as written in Experiments | Waves 1 to 4 |
| S6 | Seeds and training | LoRA; 5 seeds full-module, 3 seeds restricted; optional full fine-tuning pair from reserve | Wave 3 |
| S7 | Pre-registration | Hashed `prereg/` ledger in the repo plus a sealed test store | First test read |
| S8 | Budget | Approve the JarvisLabs budget (about Rs 5,900 with GST; every line under its ceiling); decide on JarvisLabs (reverses the earlier exclusion) with A100 40GB as the default GPU | First spend |
| S9 | Toy track | Inside Paper 2 as a required validation gate | Wave 4 claims |
| S10 | Novelty and citations | C4 search done 6 Dec (method borrowed, question open); re-run before freeze and before submission; check the unverified citations before any write-up | Writing |
| S11 | Learning Mechanics attribution | Correct project docs to Simon, Kunin et al., arXiv 2604.21691 | Writing |
| S12 | Demo Day (18 Dec) | Show the furthest gate passed: generator, live triad interchange if G1 passes, any E4 pilot labelled exploratory, E6 prototype | Demo prep |
| S13 | Research Master | Keep its study structure and legacy disposition; redefine Campaign B and C items on StaleState-Py plus the anchor | Repo docs |

### Start now (no sign-off, no spend)

- [ ] A1: build StaleState-Py, oracle, distinctness and token-alignment checks; regenerate the worked-example triad and confirm every number in this doc; add the value-form, dose and prior factors; run the stage-0 frontier check on 100 dev items.
- [ ] A2: run the hook and scoring suite on Pythia-70M on CPU; verify the Qwen3-4B tokenizer keeps donor and recipient positions aligned.
- [ ] A4: write oracle prediction tables for 20 dev triads before any model sees them.
- [ ] A8: write the toy-model training and SPD code against random weights.
- [ ] A11: choose the SWE-Bench Pro anchor issue and build its three linked views.
- [ ] A12: create the `prereg/` ledger skeleton and the sealed test store.
- [ ] A13: red-team this document and log objections not covered in the adversarial review table.

## Second programme: cognitivemachina (separate Rs 10,000)

cognitivemachina becomes a completed paper by closing three gaps in an otherwise replicated CPU study and re-centring it on its similarity-versus-function finding. It has its own Rs 10,000 of credits and never draws on the RC budget. All numbers below are read from the repository's results files (github.com/Adya6714/cognitivemachina, `results/E1_tables.md`, `docs/09_main_report.md`, `docs/12_final_deliverables.md`); none was re-run here.

### What exists

- Question: when a smaller Pythia model's final state is affinely mapped into a frozen larger model at depth k and the remaining blocks run, is the result closer to the larger model than reading it out through the head? Sources 70m, 160m, 410m-deduped, 410m-seed1; target 410m; reduced 160m to 1b arm. CPU only (4 cores), 79 cells.
- Main result (repo label: preliminary): for 70m into 410m, injecting at depth 18 of 24 beats the head read-out, D18 = +0.136 nats per token, 3-seed interval \[0.074, 0.198\]; WikiText +0.111 \[0.062, 0.160\]; 600-step maps +0.121. 160m: D18 = +0.072 \[0.015, 0.129\]. An independent reimplementation reproduces it for 70m into 160m at depth 9 of 12.
- Negatives: equal-size siblings never benefit; no stitch beats the small model's own predictions (16 of 16), so there is no drafting speed-up; the speculative-decoding formula is off by only 0.6 to 6% (X3).
- Side result P3: CKA and R-squared peak at the read-out depth for every pair, while the functional optimum for small sources is interior.
- Repo's own novelty rating: new design, incremental finding. Chen et al. (NeurIPS 2025) stitched across Pythia scales first.

### Gaps that stop it being a complete paper

- The decisive cell is missing: 160m into 1b at three-quarter depth (k = 12) was dropped in a budget cut, so the cross-target prediction is untested.
- One model family, targets no larger than 1b.
- The native-source gap is unexplained: the read-out trained to reproduce the source still has KL of 0.48 to 0.89.

### Reframed headline (PENDING-PI)

- Lead with the Direction 10 result: across scales and two families, geometric similarity (CKA, R-squared) peaks at the read-out depth while functional usability peaks in the interior. The depth effect becomes the evidence, not the headline.
- This is the same question RC asks in Direction 10 (functional versus geometric correspondence), on a different object. The two papers can cite each other; they do not share claims or budget.

### Completion plan

| Phase | Work | Cells | A100 40GB hours (est.) | Rs with GST (est.) |
| --- | --- | --- | --- | --- |
| C0 | Port the CPU code to GPU; re-run 3 existing cells and require identical numbers within tolerance | 3 | 1 | 100 |
| C1 | 160m into 1b at k = 12 and 16, 3 paired seeds, same fit sets and optimizer | 6 | 2 | 200 |
| C2 | Larger targets: Pythia 1.4b and 2.8b, 2 sources, 4 depths, 3 seeds | 24 | 8 | 790 |
| C3 | Second family: Qwen3-0.6B into Qwen3-1.7B or 4B (shared tokenizer), 4 depths, 3 seeds | 12 | 5 | 500 |
| C4 | Native-gap diagnosis: calibrated source; native logits plus zero-initialised low-rank correction; shuffled-pairing control | 12 | 3 | 300 |
| C5 | CKA, R-squared and functional curves for every cell | offline from logs | 0 | 0 |
| C6 (optional) | Patch the target's upper layers to find which components read the injected state | about 10 | 3 | 300 |
| C7 (optional) | Pythia-6.9b target on A100 80GB, best depth only, 3 seeds | 3 | 4 (80GB) | 670 |
| Buffer | 50% |  | 11 | 1,090 |
| **Total** |  |  | **about 37** | **about Rs 3,950** |

That leaves about Rs 6,000 of the cognitivemachina credits unspent; extra seeds or a third family come from there only after C1 to C4 report.

### Gates and rules

- Gate CM-G1 (after C1): report D12 and D16 for 160m into 1b whichever way they fall. A null at three-quarter depth narrows the claim to the 410m target and is written as such.
- Gate CM-G2 (after C2 and C3): the similarity-versus-function dissociation must appear in both families to become the headline; otherwise the paper is a Pythia depth study.
- Same rules as RC: frozen pre-registration before new cells (the repo already uses this, amendments A1 to A8); one GPU pass with full logs; logs to local disk; delete instances after each phase; JarvisLabs A100 40GB by default.
- Drop the drafting angle from the headline; keep X3 and the negative drafting result as an appendix.

### Decisions for the PI

- CM1: approve the reframed headline (similarity versus function).
- CM2: second family Qwen3 0.6B into 1.7B or into 4B.
- CM3: run optional C6 and C7, or hold the money.
- CM4: order of work against RC. Recommended: C0 and C1 run on idle GPU time while RC waits on E0 analysis; neither programme's gates depend on the other.
