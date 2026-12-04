# 05 · Smoke Runs and Signal Pilot (before any scaling)

Status: **[OURS-P]**. Two different purposes, never mixed:

- **Smoke runs** answer: *does the pipeline work end to end?* They produce no scientific evidence and are never reported as results.
- **Signal pilot** answers: *what kind of results are we getting, at what precision and cost?* It informs whether to scale, narrow or stop. It is not confirmatory.

---

## Stage S0 · Pythia CPU smoke (₹0)

**Model:** `EleutherAI/pythia-70m-deduped`, revision to pin. **Env:** executable excerpts.

1. Build three runnable cases: wrong stored intermediate versus recomputation, update for the wrong entity, and a changed downstream reader. Verify outcomes with the executable oracle.
2. Run blind known-route checks for copy, recompute, recency and entity-bound use. Include a redundant route. Use rule-based agents for scorer tests and a hookable known computation for causal instrument tests.
3. Run matched Pythia replays with rotated labels and evidence positions. Log exact tokens, clean free outputs and complete action scores.
4. Check replay parity, self and null patches, both donor directions, unrelated queries and several equal-norm random interventions. Run a small logit/Jacobian lens diagnostic after hooks pass.
5. Record harness pass/fail separately from Pythia competence and any exploratory effect.

Artefacts checklist:

- [ ] `episodes/*.jsonl` with token IDs
- [ ] `decisions/*.jsonl` with PI justified classes
- [ ] `captures/*.safetensors` + manifest with sha256
- [ ] `scores/*.jsonl` (shortlist class log-probs)
- [ ] `interventions/*.jsonl` (targeted, reverse, self, irrelevant, random)
- [ ] `runs/<run_id>/report.md` with config hash and versions

## Stage S1 · GPU smoke on one real issue (≈ ₹100 to ₹200)

**Model:** pinned Qwen3-4B. **Env:** one verified SWE-Bench Pro V2 issue after qualifying two or three development candidates.

Steps:

1. Launch env host; build the issue image; run oracle.
2. Serve model with vLLM; log kernel path.
3. Run capped episodes with one documented rendering and thinking configuration.
4. Teacher-force both episodes in HF; check G7 on real agent traces.
5. Build one `REL`/`IRR` pair and run E2A controls. Check Qwen transcoder replacement fidelity and trace the first matched attribution graphs.
6. Copy artefacts off the instance; release instance.

**Pass:** env works, episodes complete, replay fidelity holds on real traces, full pipeline produces a report. Record GPU seconds, memory, storage, ₹ per episode.

**Stop rules:** if install/load takes > 1 hour, stop and debug locally. If G7 fails, establish parity with native HF generation or stop causal capture until replay is fixed.

---

## Stage P · Signal pilot (within the ₹800 feasibility ceiling)

Two parts. Both on `dev` issues only.

### P1 · Feasibility measurements (7 to 10 Dec)

| Measurement | How | Why |
|---|---|---|
| Clean action competence | On clean excerpts with unambiguous evidence, % of decisions where the model picks a justified class | If near chance, the model cannot be studied on this task |
| Natural wrong-diagnosis rate | Full episodes on 5 to 10 dev issues; count oracle-contradicted self-generated diagnoses | Sets E3A yield |
| Scorable next-decision rate | Of those, % with a visible diagnostic observation followed by a scorable action | Sets E3A yield |
| Cost per attempt | GPU s, env s, ₹ | Cost model |
| Storage per event | bytes per capture | Storage plan |
| Exclusions | every excluded episode/decision with reason | Denominator waterfall |

Output: projected cost of the required event count (docs/02 §6) using the conservative yield. Compare with the Paper 1 allocation and apply the [realistic benchmark gate](01_Benchmark_and_Data.md#realistic-benchmark-gate). Freeze one realistic benchmark before confirmation.

### P2 · Controlled E1/E2A pilot (11 to 15 Dec)

- 4 to 8 dev issues (or excerpts), each with matched `REL`/`IRR`/`REL_FLIP`/`NULL` variants.
- Freeze candidate sites and donors on half; evaluate on the other half (still dev).
- Run all E2A conditions.

**Figure to produce (demo figure):** per-condition Effect (targeted, reverse, self, irrelevant-entity, random) with issue-clustered CIs and denominators.

### What results to look for (pre-declared reading guide)

| Pattern | Reading | Action |
|---|---|---|
| Targeted ≫ controls, reverse flips sign, free generation agrees | Encouraging signal | Freeze τ, proceed to confirm E2A |
| Targeted ≈ random | Generic push; instrument or site wrong | Debug with V0; try other sites once; else stop mechanism claim |
| Effect only in forced-choice scoring, not free generation | Scoring artefact risk | Narrow; investigate shortlist |
| Effect only on excerpts | Boundary | Narrow to excerpt-level claim |
| CIs too wide to tell | Underpowered | Report inconclusive; compute required N from pilot variance |
| Clean competence or natural yield falls short | Benchmark/model pairing fails feasibility | Apply the realistic benchmark gate and narrow to excerpts if needed |

### Precision planning from the pilot

1. Estimate between-issue variance of Selectivity from P2.
2. Simulate the clustered bootstrap at candidate N (issues) to find N giving CI half-width ≤ `τ_E2A / 2`.
3. Convert N to ₹ using P1 cost per event.
4. PI freezes `τ_E2A`, `τ_rev`, `τ_E3A`, N and harm tolerance in `decisions/DECISIONS.md` **before** any confirm run.

---

## Scaling ladder (each rung needs the previous gate)

| Rung | Gate to enter | Scope |
|---|---|---|
| S0 local smoke | none | toy excerpt, tiny model |
| S1 GPU smoke | S0 pass + spend approval | 1 real issue, primary candidate |
| P1 feasibility | S1 pass | 5 to 10 dev issues |
| P2 E1/E2A pilot | P1 shows competence and plausible yield | 4 to 8 dev issues |
| Confirm E2A | τ and N frozen | confirm issues, run once |
| Campaign B | E2A GO | natural corpus on held-out issues |
| Replication | E3A result | Llama-3.1-8B-Instruct or Olmo 3 7B Think as substitute |
| E6 | E3 identifies a usable trigger | Same recheck for state and visible-only triggers |
| Campaign C | seed-level precision fits ₹2,800 | Paired LoRA and E5 analysis |

Never skip a rung. Never run `confirm` issues during smoke or pilot.
