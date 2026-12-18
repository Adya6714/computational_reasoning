# Phase 2 · Computational Reasoning — Master Plan

Status: **PROPOSED** (not frozen). No freeze events appended.
Branch: `work/phase1` tracking `origin/rc-v1.1`. Tip at implementation commit (see HANDOFF).

Cognitive Machina remains a complementary implementation repository in this programme.
Olmo behavioural findings and Qwen mechanistic findings stay scientifically distinct.

---

## Central question

When post-training corrects a computational error, does the model change its
internal representation, change which representation is causally used, or learn
a compensating mechanism that leaves older computations available?

We also investigate the distinction between geometric similarity, decodability,
and functional usability.

---

## Original research questions (unchanged)

| ID | Question |
|---|---|
| **RQ1 Representation** | What computational state is represented in residual/attention/MLP activations at audited program sites? |
| **RQ2 Computation** | Which represented quantities are causally used for the generated answer versus merely available? |
| **RQ3 Failure & recovery** | How do computational failures form, temporarily correct, relapse, or stably recover across post-training? |
| **RQ4 Causal improvement** | Can mechanism-informed interventions improve reliability without merely suppressing symptoms? |

---

## Phase 1 evidence retained (do not re-freeze)

| Finding | Estimate | Claim boundary |
|---|---|---|
| Historical relapse association | 31/34 vs 6/64 | Retrospective DEV cohort; not fresh confirmation |
| Panel A behavioural | 73/105 vs 25/209 | Independent family-disjoint replication; matched design |
| Panel B behavioural | 80/107 vs 17/155 | Harder distractor shift; never pooled with A |
| Panel A prospective M3−M4 | 0.0553 [0.0249, 0.0859] | Primary confirmatory endpoint |
| Panel B prospective M3−M4 | 0.0795 [0.0432, 0.1147] | Separate confirmatory endpoint |
| Generic copying selected-head degradation | 1.5178 vs random mean 0.0180 | Qwen mechanistic; not Olmo behavioural |
| Negative steering | Failed aggregate LIVE preservation; DEAD margins adverse | Qwen mechanistic; not Olmo behavioural |

Archives (external; do not modify):

- `/Users/adya/Projects/rc_notes/results/p1_production_3b47527/results.tgz`
- `/Users/adya/Projects/rc_notes/results/p1_panel_b_531a0bb/results.tgz`
- `/Users/adya/Projects/rc_notes/results/l1_609998_8843cd8/results.tgz`
- `store/runs/generic_copying_fetch/generic_copying_results.tar.gz`
- `store/runs/negative_steer_fetch/negative_steer_results.tar.gz`

**Claim boundary:** Panel A/B outcomes have already been seen. They must not be
cited as fresh confirmation for new Phase 2 mechanistic hypotheses. Use them
only for retrospective trajectory grouping, capacity planning, and as
*previously confirmed behavioural anchors*.

---

## Unresolved questions entering Phase 2

1. Is assigned-value relapse accompanied by intact stale-state representations at
   assignment / guard / read sites, or by degraded / overwritten representations?
2. When DPO corrects an SFT assignment-follow error, does causal use of the
   representation change while the representation remains decodable?
3. Do RLVR intermediates suppress incorrect computation, repair representations,
   or route around them?
4. Can correct-state representations be decoded conditional on incorrect
   generated outputs (availability without use)?
5. Are geometric similarity (CKA / displacement) and probe decodability predictive
   of causal interchange success?
6. What family-disjoint validation population can support new mechanistic claims
   without recycling Panel A/B outcomes?

---

## Experiment map and dependencies

```
Historical trajectories + Panel A/B labels (retrospective only)
        │
        ▼
   S1 Representation extraction & probes  (budget ≤ ₹350)
        │  activations + probe reports
        ├──────────────► S3 Developmental model diffing (≤ ₹400)
        │                      │
        ▼                      ▼
   S2 Causal interchange (≤ ₹400) ── targeted causal validation of S3 candidates
        │
        ▼
   S4 Model organism (design only) → S5 reliability intervention (design only)
   S6 Independent lineage behavioural replication (design only)
```

| Study | Depends on | Produces | GPU? |
|---|---|---|---|
| S1 | Pinned Olmo Think revisions; audited spans; trajectory labels | Activation cache; probe tables; selectivity | Yes (not started here) |
| S2 | S1 sites + discovery/eval family split; hooks/patch API | Interchange accuracy; LIVE/DEAD margins | Yes (not started here) |
| S3 | S1 activations (reuse); S2 for causal validation | Diff metrics; hypothesis adjudication | Mostly CPU + limited GPU |
| S4–S6 | Design review | Specs only until approved (S4 CPU now) | No |
| S7 | S1–S2 methods | Functional transfer design only | No |

---

## Claim boundaries (hard)

1. **Olmo ≠ Qwen.** Behavioural relapse claims are Olmo Think. Mechanistic
   copying/steering claims are Qwen. Do not merge into one circuit story.
2. **Availability ≠ causal use.** Probe success alone never implies causation.
3. **Decodability ≠ geometric identity.** CKA/alignment alone never implies
   functional usability.
4. **Neuron index ≠ function.** Cross-checkpoint neuron identity requires
   alignment / permutation / stability controls.
5. **No unique-circuit claims** without specificity and sham/random controls.
6. **No freeze** of Phase 2 preregistrations without explicit PI approval.
7. **No experimental results** claimed from CPU fixtures or dry runs.
8. Frozen Phase 1 experiments, preregistrations, datasets, and results are
   **immutable**.

---

## Checkpoint pins (recovered from configs)

| Role | Config name | HF revision |
|---|---|---|
| SFT | `olmo3-7b-think-sft` | `6ff857587e040d6d523a3d5f3a56e918f5401d66` |
| DPO | `olmo3-7b-think-dpo` | `7b18bf927b430ff06376fdfa5610eb3b1b6a5c38` |
| RLVR intermediate (pinned campaign) | `olmo3-7b-think-rlvr-step_0825` | `ebeabbcaab2b4a49ef13a60dd354bb6b0725bd28` |
| Final | `olmo3-7b-think` | `d97e442d7cc678210054dbcc9b440894d62c89a4` |

Campaign reference: `configs/campaigns/phase1_olmo.yaml` stages list.
Additional RLVR steps remain available for exploratory timing analyses only.

---

## Historical trajectory inventory (retrospective)

From `research/p1/outputs/persistence/dead_labels.csv` (n=320 DEAD; multiclass
labels retained before grouping):

| Group | Definition (SFT→DPO→final) | n (all) | n (DPO-correct) |
|---|---|---:|---:|
| Persistent assigned error | assigned→assigned→assigned | 177 | — |
| Temporary correction then relapse | *→correct→assigned | 37 | 37 |
| · of which SFT-assigned (classic) | assigned→correct→assigned | 31 | 31 |
| Stable recovery | assigned→correct→correct | 3 | 3 |
| Stable correctness | correct→correct→correct | 57 | 57 |
| Other/error | involves other/invalid | 42 | 1 |
| Other pattern | residual transitions | 4 | 0 |

Relapse timing (strict DPO-correct first relapse, n=34): S300=17, S575=8,
S825=5, S1100=2, never=2.

These counts are **retrospective**. They inform sampling strata and power, not
new confirmatory claims.

---

## Fresh validation population (proposed)

**Name:** Phase-2 Val-C (family-disjoint mechanistic validation).

Requirements:

1. Family-cluster disjoint from historical 320, Panel A, Panel B, and sealed E2 test.
2. Distractor / template / consumer factors not identical to Panel A (avoid
   silent redistribution of the same design).
3. Prefer unused DEV d0–1 families reserved in P1 as sensitivity (optional),
   plus new generated families under a Phase-2 namespace.
4. Outcomes for Val-C must not be inspected before locking mechanistic
   predictions derived from discovery families.
5. Discovery vs evaluation split is immutable (SHA256 manifest).

Panel A/B generations remain usable only as *retrospective* behavioural anchors
and for estimating base rates — never as held-out confirmation of S1–S3
hypotheses formed after seeing those outcomes.

---

## Budget ceilings

| Study | Ceiling (₹, GST-incl. rates) |
|---|---:|
| S1 | 350 |
| S2 | 400 |
| S3 | 400 |
| S4–S6 | design only (₹0 GPU) |

JarvisLabs ops (from Phase 1): project venv `/home/cr_a/.venv/bin/python`;
repo `/home/cr_a`; prefer `/tmp` for computation; verify persistent storage
before retaining activations; never bare `python3`; never delete valuable
outputs during recovery; never pause before verifying scientific downloads.
**Do not start GPUs from this implementation pass.**

---

## Deliverable index

| Artifact | Path |
|---|---|
| This master | `research/phase2/MASTER_PLAN.md` |
| S1–S3 specs | `research/phase2/S{1,2,3}_SPEC.md` |
| S4–S6 designs | `research/phase2/S{4,5,6}_DESIGN.md` |
| Code | `rc/exp/phase2/` |
| Config | `configs/campaigns/phase2_olmo.yaml` |
| Tests | `tests/test_phase2_*.py` |
| Handoff | `research/phase2/HANDOFF.md` |
