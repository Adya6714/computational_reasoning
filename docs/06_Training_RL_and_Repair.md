# 06 · Training (Paper 2), Optional RL Environment, and Repair Levers (E6)

Status: **[OURS-P]**. The current design specifies supervised training arms for E4. The RL arm in §3 is an **option for PI decision**, not part of the approved design. Restricted LoRA, auxiliary objectives and checkpoint grafting from legacy RQ4 are **deferred** (docs/10).

---

## 1. Training data: BIND, SHUF and NEUTRAL corpora (E4)

Source: executable excerpts from `dev` families only. Each training example:

```
[issue summary] [code excerpt incl. consumer implementation]
[agent diagnosis: valid or stale] [tool observation: value, entity]
[CUE: "observation concerns <entity/component>"]    # BIND: correct; SHUF: shuffled; NEUTRAL: length-matched and uninformative
[target: justified next action class + canonical action string]
```

Generation rules:

- Programmatic generator over templates derived from real excerpts: entity names, values, components, consumer read behaviour (`SNAPSHOT`/`FRESH`), diagnosis validity.
- Targets computed **by executing the excerpt** (oracle), never by an LLM.
- Code alone is sufficient to derive the target; the cue is auxiliary.
- Matched across arms: example count, token count, label distribution, cue frequency, corruption rate, valid/stale diagnosis mix.
- Shortcut audit before training: train a bag-of-tokens classifier on cue tokens alone; it must be at chance for the action class.
- Cue-free held-out evaluation set: other families, renamed identifiers, unseen operator/binding combinations, balanced answers.

## 2. Supervised training protocol

| Setting | Proposal |
|---|---|
| Base | Pinned Qwen3-4B, conditional on measured cost and seed-level precision |
| Method | Paired-seed LoRA with rank and schedule selected on development data |
| Seeds | ≥ 3 paired seeds per arm; seed controls init of LoRA weights and data order |
| Data | 3 scales (e.g. 2k, 8k, 32k examples) on pilot; one frozen for confirm |
| Loss | next-token CE on target action tokens only |
| Compute match | identical steps, batch, LR schedule across arms |
| Checkpoints | save end of training + 3 intermediate points for E5 |
| Eval | identical cue-free held-out prefixes across arms; E4 behaviour, then E5A/E5B mechanism |

Seed-level precision rule: before Paper 2 confirm, estimate seed-to-seed variance on the pilot; require a projected CI on `BIND − SHUF` that can exclude the minimum meaningful effect within the ₹2,800 allocation. If not, report as pilot only.

## 3. Optional RL environment [OPEN]

Purpose: test whether *outcome-rewarded* training produces selective updating differently from supervised cue training. This is a separate arm and a separate claim.

Environment (`rc/train/rl_env.py`), built on `excerpt_env`:

| Element | Definition |
|---|---|
| Observation | issue summary, code excerpt, history of tool calls and results |
| Actions | tool calls: `read_file`, `query_record(entity)`, `inspect_queue(msg_id)`, `run_test`, `edit(file, patch)`, `submit` |
| Transition | deterministic excerpt execution |
| Reward (diagnostic) | +1 if action class ∈ justified set computed from env state (rubric as code over oracle), 0 otherwise |
| Reward (outcome) | +1 if final edit passes excerpt tests |
| Episode cap | fixed steps; cost penalty per tool call (optional) |

Arms if adopted:

- `RL_OUTCOME`: outcome reward only.
- `RL_DIAG`: diagnostic + outcome reward.
- Compare with `BIND`/`SHUF` on identical held-out items and the same E5 interventions.

Advance RL only after supervised training produces a measurable E5 mechanism. Start both reward arms from the same checkpoint, pair seeds and match rollout budgets. Reuse E2A and E5B on held-out bindings and log clean-case harm. The PI reviews cost and whether to start this extension.

Rules: rewards are computed by code from the executable oracle; no LLM judge. Reward hacking audit: check that high-reward policies do not exploit tool-call formatting.

## 4. Repair comparison for E6

Freeze a state-triggered targeted recheck using the E3A measurement. Compare with a strong visible-only trigger that gets the same targeted recheck. Match token, forward-pass and tool-call budgets against retry, reread, and an available verifier. Use any later activation steering, self-donor repair or persistent weight masking as separate follow-up work.

Outcomes, all with executable checks:

- Repairs: wrong → justified next action.
- Harm: justified → unjustified (clean-case harm), especially in `IRR` and clean episodes.
- Net improvement = repairs − harms; cost per net repair.
- Full-issue resolution change.

Decision: E6 earns a practical claim only if net improvement beats the best matched comparison and harm stays within the pre-declared tolerance.

## 5. Ways of fixing, summarized (for the PI)

| Approach | Where in design | Status |
|---|---|---|
| State-triggered scaffold recheck | E6 | Conditional |
| Activation steering and self-donor patching | Follow-up to E6 | Conditional |
| Supervised cue training | E4 | Paper 2 core |
| Outcome-rewarded RL | §3 | optional, PI decision |
| Component-restricted LoRA, auxiliary objectives, grafting | legacy RQ4-E4/E5/E8 | deferred |
