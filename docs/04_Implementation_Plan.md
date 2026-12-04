# 04 · Implementation Plan

Status: **[OURS-P]**. Nothing here is implemented yet unless marked [INFRA]. Code is written in Cursor; each step ends with tests that must pass before the next step starts. Review happens in the separate Claude project.

---

## 1. Principles

- **Plain PyTorch hooks are ground truth.** nnsight / TransformerLens only as cross-checks.
- **Capture once, analyse offline.** Fresh compute only for interventions, new continuations, uncached action scores, new checkpoints, new repair policies.
- **Labels are separate.** Predictors import nothing from `rc/grading/`. A test enforces it.
- **Everything is keyed and hashed.** Prefix hash, model revision, config hash, run ID.
- **No LLM ever writes a label.**

## 2. Package layout

```
rc/
  config.py              # pydantic configs, hashing
  schema.py              # dataclasses from docs/01 §7 + JSONL io
  data/
    swebp.py             # load SWE-Bench Pro rows, docker tags, screen manifest
    splits.py            # repo/family split, leakage checks
    variants.py          # build REL/IRR/REL_FLIP/NULL/ID_SWAP/FORMAT observations
  env/
    docker_env.py        # start container, exec, reset, snapshot
    excerpt_env.py       # pure-python env for executable excerpts (no docker)
    oracle.py            # run oracle scripts -> {value, entity, component, event_time}
  agent/
    scaffold.py          # minimal tool loop (bash, view, edit, run_tests)
    client.py            # OpenAI-compatible client to vLLM
    trajectory.py        # Episode/Step logging, token-id capture
  model/
    load.py              # HF load, revision pinning, kernel-path logging
    hooks.py             # capture + patch hooks (residual, attn_out, mlp_out)
    replay.py            # teacher-forced full-sequence replay
    score.py             # action shortlist log-prob scoring
  interp/
    readouts.py          # linear probes, minimal-pair probes, control tasks
    patching.py          # interchange, resample/mean ablation, random controls
    steering.py          # direction steering (E6)
  grading/
    rubric.py            # action class mapping, justified classes (PI-authored tables)
    contradiction.py     # oracle-based contradiction of diagnoses
  train/
    corpus.py            # Paper 2 BIND/SHUF/NEUTRAL corpora
    sft.py               # LoRA/full FT runner
    rl_env.py            # optional RL environment (docs/06)
  analysis/
    stats.py             # clustered bootstrap, paired log-loss, seed-level CIs
    waterfall.py         # denominator waterfall
    figures.py
  cli.py                 # rc screen | episode | capture | patch | probe | analyse
configs/
  models/pythia_70m.yaml, qwen3_4b.yaml, llama31_8b_instruct.yaml
  campaigns/A_replay.yaml, B_natural.yaml, C_training.yaml
tests/
  test_schema.py, test_splits_leakage.py, test_hooks_identity.py, test_replay_fidelity.py,
  test_score_equivalence.py, test_no_label_import.py, test_v0_known_routes.py
```

## 3. Build order (each step: deliverable + acceptance test)

| Step | Build | Acceptance test | Compute |
|---|---|---|---|
| 1 | `schema.py`, `config.py`, JSONL io, hashing | round-trip tests; config hash stable | none |
| 2 | `data/swebp.py`, `splits.py`, screen manifest | split assigned before variants; leakage test fails on injected leak | none |
| 3 | `env/excerpt_env.py` + first hand-built excerpt (toy export bug) | excerpt tests pass; oracle returns correct value/entity for both worker variants | CPU |
| 4 | `grading/rubric.py` with action classes | equivalent commands map to same class (≥ 10 paraphrase cases) | none |
| 5 | `agent/scaffold.py`, `client.py`, `trajectory.py` against excerpt env with a tiny model | full episode logged with token IDs; resumable from any step | CPU/Colab |
| 6 | `model/load.py`, `hooks.py` | G2, G5, G6 on Pythia-70M | CPU |
| 7 | `model/replay.py`, `score.py` | G7, G9 on Pythia-70M | CPU |
| 8 | `interp/patching.py`, `readouts.py` | G10; V0 known routes and joint redundancy recovered blind | CPU |
| 9 | `env/docker_env.py` on one SWE-Bench Pro issue | container runs failing test; oracle script reproduces runtime value | x86 CPU host |
| 10 | End-to-end smoke ([05](05_Smoke_and_Pilot_Runs.md) S1) | all artefacts present; report generated | GPU, ≈ ₹150 |
| 11 | `analysis/stats.py`, `waterfall.py`, figures | stats on simulated data recover planted effect; null gives nominal coverage | none |
| 12 | Campaign A pipeline config | dry run on dev issues | GPU (pilot) |
| 13 | Campaign B, C, E6 code | only after E2A GO | later |

## 4. Code skeletons

### 4.1 Hooks: capture and patch (ground truth)

```python
# rc/model/hooks.py
import torch
from contextlib import contextmanager

def get_layer(model, i):
    return model.model.layers[i]          # verify path per architecture in load.py

@contextmanager
def capture_residual(model, layers, positions, store):
    """Capture decoder-layer output (residual after block) at given positions."""
    handles = []
    for L in layers:
        def hook(mod, inp, out, L=L):
            h = out[0] if isinstance(out, tuple) else out
            store[L] = h[:, positions, :].detach().to("cpu", torch.float32)
        handles.append(get_layer(model, L).register_forward_hook(hook))
    try:
        yield store
    finally:
        for h in handles: h.remove()

@contextmanager
def patch_residual(model, layer, positions, new_values, scale=1.0):
    """Replace residual at positions with (1-scale)*orig + scale*new."""
    def hook(mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        h = h.clone()
        orig = h[:, positions, :]
        h[:, positions, :] = (1 - scale) * orig + scale * new_values.to(h.dtype).to(h.device)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    handle = get_layer(model, layer).register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()
```

Identity test (G6):

```python
def test_identity_patch(model, ids, layer, positions):
    store = {}
    with torch.no_grad(), capture_residual(model, [layer], positions, store):
        base = model(ids).logits
    with torch.no_grad(), patch_residual(model, layer, positions, store[layer]):
        patched = model(ids).logits
    assert (base - patched).abs().max() < 1e-2
```

### 4.2 Action scoring (full-sequence, shortlist)

```python
# rc/model/score.py
@torch.no_grad()
def action_logprob(model, tok, prefix_ids, action_text):
    """Sum log p(action tokens | prefix), teacher forced, one forward."""
    a_ids = tok(action_text, add_special_tokens=False, return_tensors="pt").input_ids
    ids = torch.cat([prefix_ids, a_ids], dim=1).to(model.device)
    logits = model(ids).logits[:, :-1].float()
    lp = torch.log_softmax(logits, -1)
    tgt = ids[:, 1:]
    tok_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    return tok_lp[:, -a_ids.shape[1]:].sum().item()

def class_logprob(model, tok, prefix_ids, shortlist):
    """shortlist: {class: [canonical action strings]} -> logsumexp per class."""
    out = {}
    for c, actions in shortlist.items():
        vals = torch.tensor([action_logprob(model, tok, prefix_ids, a) for a in actions])
        out[c] = torch.logsumexp(vals, 0).item()
    return out

def delta_logodds(cls_lp, target, rival):
    return cls_lp[target] - cls_lp[rival]
```

Note: shortlist strings must be in the exact tool-call format the chat template produces; generate them through the same template code the scaffold uses. Free generation is scored separately by mapping the generated action to a class with `grading/rubric.py`.

### 4.3 Interchange patch with controls (E2A core)

```python
# rc/interp/patching.py
def run_e2a_pair(model, tok, recipient, donor, site, shortlist, target, rival, rng):
    base = delta_logodds(class_logprob(model, tok, recipient.ids, shortlist), target, rival)

    donor_store = {}
    with capture_residual(model, [site.layer], donor.positions, donor_store):
        model(donor.ids)
    d = donor_store[site.layer]

    def effect(values):
        with patch_residual(model, site.layer, recipient.positions, values):
            lp = class_logprob(model, tok, recipient.ids, shortlist)
        return delta_logodds(lp, target, rival) - base

    rec_store = {}
    with capture_residual(model, [site.layer], recipient.positions, rec_store):
        model(recipient.ids)
    r = rec_store[site.layer]

    diff = d - r
    rand = torch.randn_like(diff, generator=rng)
    rand = rand / rand.norm() * diff.norm()            # norm-matched random

    return {
        "targeted": effect(d),
        "self": effect(r),
        "random": effect(r + rand),
        # irrelevant-entity donor and reverse direction are separate calls
    }
```

Requirement: recipient and donor positions must align token-for-token (matched variants, docs/01 §5). Cross-issue donors use aligned semantic positions (value token, entity token, end of tool block), recorded explicitly.

### 4.4 Readouts

```python
# rc/interp/readouts.py
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

def fit_probe(X, y, groups, C=1.0):
    """Group-wise CV by issue_id; returns held-out accuracy per fold + fitted probe."""
    accs = []
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        clf = LogisticRegression(C=C, max_iter=2000).fit(X[tr], y[tr])
        accs.append(clf.score(X[te], y[te]))
    return LogisticRegression(C=C, max_iter=2000).fit(X, y), accs

def control_task(y, groups, rng):
    """Shuffle labels within issue -> selectivity baseline."""
    ...
```

### 4.5 Clustered bootstrap

```python
# rc/analysis/stats.py
import numpy as np
def cluster_bootstrap(values, clusters, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    uniq = np.unique(clusters)
    by = {c: values[clusters == c] for c in uniq}
    stats = []
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        stats.append(np.concatenate([by[c] for c in pick]).mean())
    return np.mean(values), np.percentile(stats, [2.5, 97.5])
```

### 4.6 Agent loop (minimal)

```python
# rc/agent/scaffold.py
def run_episode(client, env, issue, max_steps, logger):
    msgs = [system_prompt(), user_prompt(issue)]
    for t in range(max_steps):
        resp = client.chat(msgs, tools=TOOLS)          # records token ids + logprobs
        action = parse_tool_call(resp)
        obs = env.execute(action)                      # docker or excerpt env
        logger.step(t, msgs, resp, action, obs, oracle=env.oracle_snapshot())
        msgs += [resp.as_message(), tool_message(obs)]
        if action.tool == "submit": break
    return logger.finish(resolved=env.run_hidden_tests_for_grading_only())
```

`env.oracle_snapshot()` and hidden test results go to the grading store only.

## 5. Reuse contract (what every capture saves)

- Issue ID and split; state hash; tool history and results; timestamp.
- Model and tokenizer revision; exact token IDs; chat template hash; generation settings; seed.
- Decision boundary index; action shortlist scores; selected residual/head tensors.
- Environment reconstruction instructions (image digest, commit, applied edits) for branching.
- Labels and future observations in separate grading records.
- Deduplicate unchanged prefixes per checkpoint and hash.

Offline vs fresh compute:

| Offline from cache | Needs fresh compute |
|---|---|
| scoring cached shortlists, annotation, readout fitting, baselines, calibration, clustered intervals, joining to outcomes | changed prefix, substituted activation, ablation, new continuation, uncached action sequence, new checkpoint, new repair policy, env replay after a changed edit |

## 6. Testing rules

- CI runs all CPU tests on every push. GPU tests (G-series) run manually and their logs are committed under `runs/gate/`.
- `test_no_label_import.py`: static check that `rc/interp`, `rc/model`, predictors never import `rc/grading`.
- `test_splits_leakage.py`: no `confirm` issue ID in any dev/training artefact.
- `test_v0_known_routes.py`: V0 blind recovery must pass before any Campaign A run.

## 7. Cursor working protocol

1. One step from §3 per branch (`feat/step-06-hooks`).
2. Cursor writes code and tests; PI runs tests; paste failing output back.
3. Review diff in the Claude review project before merge.
4. PI merges. Record decisions in `decisions/DECISIONS.md`.

For a Cursor or review-chat handoff, share the commit and links to [00](00_Research_Master.md), [03](03_Experiments.md), this build plan and [05](05_Smoke_and_Pilot_Runs.md). Start with CPU V0/S0. Report the checklist item, commands, changed files, and artifact paths. For later attribution work, store replacement fidelity, graph revision, and original-model intervention outcomes with the run.
