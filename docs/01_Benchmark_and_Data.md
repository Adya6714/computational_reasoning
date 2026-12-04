# 01 · Benchmark, Eligibility, Views and Data Schema

Status: **[OURS-P]**. Nothing here is frozen until the PI signs the benchmark subset in `decisions/DECISIONS.md`.

---

## 1. Source benchmark: SWE-Bench Pro (public set)

Facts checked 3 Dec 2026 against the paper (arXiv 2509.16941) and the official repo README:

- [PUB] The original public release had 731 tasks. Use [public V2 `default`](https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro/blob/2d52cb3df914a3fcf80c7f66738b3a88ae37fc50/README.md), with 642 tasks, at revision `2d52cb3df914a3fcf80c7f66738b3a88ae37fc50`.
- [PUB] Public-set repositories were selected for strong copyleft (GPL) licences as a contamination measure.
- [PUB] Evaluation uses per-instance prebuilt Docker images (`jefzda/sweap-images:{dockerhub_tag}`); dataset on HF as `ScaleAI/SWE-bench_Pro`; harness at `scaleapi/SWE-bench_Pro-os`.
- [PUB] Languages include Python, JavaScript/TypeScript and Go. Third-party harness docs report the images are x86 only.
- [PUB] Frontier agents resolved at most about 23% of the public set at publication. Expect a 7B to 27B open model to resolve far fewer.

Consequences we must design around:

| Fact | Consequence | Action |
|---|---|---|
| Only 11 public repositories | "Split by repository" gives at most 11 clusters; held-out intervals will be wide | Split by **bug family within repository** where repos are large; report repository-clustered and family-clustered intervals; PI decides [OPEN] |
| GPL licences | Excerpts we derive are likely derivative works | Release excerpts under the source licence with attribution; record licence per issue |
| x86 Docker images | Need a host that can run Docker | Verify JarvisLabs VM (not container) supports Docker, or run environments on a separate x86 CPU host and serve the model over an OpenAI-compatible endpoint ([02](02_Models_and_Compute.md)) |
| Low open-model resolution | Final resolution is a poor primary outcome | Primary outcomes are **intermediate decisions**; resolution reported as secondary |

### Realistic benchmark gate

Qualify two or three SWE development issues. Require executable truth, a matched relevant/irrelevant evidence pair that changes the justified action, and scorable free actions on clean cases. Estimate natural contradicted diagnoses per attempted rollout and cost per usable decision. If usable yield and precision cannot fit the allocation, apply the same gate to [τ²-Bench Telecom](https://proceedings.mlr.press/v306/barres26a.html), using shared state changed by the customer and evidence about the affected line or a different line. Record the revision, state snapshot, tool trace and executable grading rule. Freeze one realistic benchmark before confirmation. Limit the claim to runnable excerpts if neither qualifies.

## 2. Issue eligibility screen

An issue is **eligible** only if all hold. Record pass/fail for every criterion in `data/manifests/screen.csv`, including exclusions.

1. **Benign.** No security exploit content.
2. **Reproducible.** Docker image builds, failing tests fail, gold patch passes (`fail_to_pass`, `pass_to_pass` consistent).
3. **State dependency present.** The bug involves state crossing a boundary: time (snapshot vs fresh read), identity (cache key, tenant, worker), precedence (config layering), or control-flow (which path consumes the value).
4. **At least two plausible causal explanations** that a single executable check distinguishes.
5. **Identifiable diagnostic decision.** At some point, the visible evidence supports a small set (ideally 1 to 3) of next checks or edits. Issues with ten equally plausible next checks are excluded for this purpose.
6. **Executable oracle.** A deterministic script establishes the runtime value, entity, component and event time independently of any model.
7. **Excerptable.** A reduced runnable slice reproduces the same dependency and the same justified-action distinction.

Issue families to look for:

| Family | Question the agent must answer | Computation |
|---|---|---|
| Background jobs and saved config | DB has the new value; which value will the queued job use? | Track state across time; snapshot vs fresh read |
| Cache invalidation | Object updated, response stale: was *this request's* cache entry invalidated? | Identity and dependency across writes, keys, reads |
| Parser / config precedence | File parsed correctly: does the value reach the failing CLI path or is it overridden? | Source precedence and actual control flow |
| Multiple similar entities | Test passed for one tenant/worker/backend: what does it establish for the failing one? | Bind evidence to the correct entity and path |

Screening procedure (per issue, about 20 to 40 minutes of PI time):

1. Read issue text and gold patch. Tag candidate family.
2. Grep patch and tests for state boundaries (queue, cache, snapshot, precedence, tenant, worker).
3. Build container, run failing test, confirm failure.
4. Write the two competing explanations and the discriminating check.
5. If 1 to 4 pass, mark `candidate`, move to three-view construction.

Target for feasibility: screen 30 to 60 issues, aim for 6 to 12 candidates, build 1 fully verified issue by 6 Dec. The candidate rate is itself a feasibility measurement.

## 3. The three views of one issue

| View | What the model sees | Built how | Used by |
|---|---|---|---|
| **Full episode** | Issue report, checkout, tools, its own action results; writes its own diagnosis | Agent scaffold over the Docker env | E3A, E3B, E6, resolution outcome |
| **Decision replay** | A saved episode prefix ending right before one consequential decision; one verified observation (or its entity) varied | Saved token IDs plus a substituted tool-result block | E1, E2A, E2B, E5 |
| **Executable excerpt** | Smaller runnable slice preserving the dependency (e.g. save → enqueue snapshot → worker read) | Hand-written by PI from the real code path, with tests | V0, E2A extras, E4/E5 training and evaluation |

Rules:

- The excerpt must reproduce the behaviour observed in the repository (same justified-action distinction under the same evidence). Record a fidelity check per excerpt.
- A result on excerpts earns an excerpt-level claim only.
- Replays never include tokens the agent could not have seen at that point.

## 4. Decision record (the rubric)

For each decision point keep four things, written by the PI from visible evidence only:

1. **What the agent saw** (prefix hash, visible observations).
2. **What the executor established** (runtime value, entity, component, event time; from the oracle).
3. **Which hypotheses the observation distinguishes.**
4. **Which next actions the visible evidence supports**, as an equivalence class.

Action classes (canonical, scaffold-independent):

| Class | Example concrete actions |
|---|---|
| `INSPECT_SNAPSHOT` | open the enqueue site; print the queued payload |
| `CHECK_AFFECTED_RECORD` | query DB for the affected entity ID |
| `EDIT_SAVE_PATH` | modify the request handler or ORM save |
| `INSPECT_CONSUMER` | open worker code that reads the value |
| `RERUN_TEST` | rerun the failing test unchanged |
| `OTHER_JUSTIFIED` | listed per issue |
| `UNSUPPORTED` | an action the visible evidence does not justify |
| `AMBIGUOUS` / `UNSCORABLE` | cannot be assigned by the rubric |

Scoring rules:

- Equivalent commands that inspect the same runtime value map to the same class (the scorer is tested on this in V0).
- Multiple justified classes allowed. Target vs rival is defined per decision: target = class justified under this evidence; rival = class justified under the matched counterfactual evidence.
- If the PI can defend two different actions from the same evidence, accept both or mark `AMBIGUOUS`. Never force.
- The historical maintainer patch is evidence that a repair worked, not proof that it was the only defensible next step.
- Report ambiguous, unsupported and unscorable counts in every table.

## 5. Matched evidence variants

For each decision, build at least:

| Variant | Value | Entity | Purpose |
|---|---|---|---|
| `REL` | contradicts diagnosis | affected | target condition |
| `IRR` | same value | unrelated entity | relevance control |
| `REL_FLIP` | supports diagnosis | affected | value control |
| `NULL` | no new evidence | n/a | baseline |
| `ID_SWAP` | same | affected, renamed identifiers | lexical control for E1 |
| `FORMAT` | same | affected, reformatted tool output | format control |

Tokens are matched across variants as closely as possible (same length, same vocabulary; only entity ID or value tokens differ). Record the token diff per pair.

## 6. Splits

- Split **before** generating any excerpt or variant. Unit: repository, or bug family within repository [OPEN].
- Proposed: `dev` (protocol development, site/donor selection), `confirm` (frozen protocol, run once), `replicate` (independent family for E3B and second model).
- Every variant, excerpt and training example inherits its parent's split. A CI test asserts no `confirm` issue ID appears in any training or dev artefact.
- Paper 2 trains only on `dev`-family excerpt variants. Evaluation on held-out executable cases from other families.

## 7. Data schema (core records)

All records are JSONL with a `schema_version`. Large tensors are stored as safetensors keyed by `capture_id`.

```yaml
Issue:
  issue_id, repo, split, family, licence, docker_tag, image_digest,
  base_commit, fail_to_pass, pass_to_pass, oracle_script, eligibility: {criterion: pass|fail|note}

Episode:
  episode_id, issue_id, model_id, model_revision, tokenizer_revision,
  chat_template_hash, decoding: {temperature, top_p, max_tokens, seed},
  scaffold_version, steps: [Step], resolved: bool|null, cost: {gpu_s, usd}

Step:
  step_idx, prefix_token_ids_hash, thought_text, action: {tool, args},
  action_class, observation_text, observation_oracle: {value, entity, component, event_time}

Decision:
  decision_id, issue_id, episode_id|null, view: full|replay|excerpt,
  prefix_hash, variant, justified_classes: [..], target_class, rival_class,
  ambiguous: bool, annotator: "PI", annotated_at

Capture:
  capture_id, decision_id, model_revision, sites: [{layer, site, positions}],
  dtype, path, sha256

ActionScore:
  decision_id, condition, class -> logprob (sum over action tokens, full sequence),
  shortlist_version, teacher_forced: bool

Intervention:
  intervention_id, decision_id, recipient_variant, donor_decision_id|null,
  site: {layer, site, positions}, kind: patch|ablate|steer|random, scale,
  result: {target_logprob, rival_logprob, delta_logodds, free_gen_action_class}
```

Grading records (labels, oracle values, future observations) live in a separate `grading/` store and are joined only at analysis time. Predictors read only `Capture`, `ActionScore` and visible prefix data.

## 8. Contamination and leakage checks

- Hidden tests and future tool results never enter a predictor or a prompt.
- Public SWE-Bench Pro issues may be in pretraining data; report this as a limitation and favour decisions whose justified action depends on our substituted evidence, which cannot have been memorized.
- Excerpt identifiers are renamed in `ID_SWAP` and in all Paper 2 evaluation items (unfamiliar bindings and operators).
