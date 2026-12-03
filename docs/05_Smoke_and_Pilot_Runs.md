# 05 · Smoke Runs and Signal Pilot (before any scaling)

Status: **[OURS-P]**. Two different purposes, never mixed:

- **Smoke runs** answer: *does the pipeline work end to end?* They produce no scientific evidence and are never reported as results.
- **Signal pilot** answers: *what kind of results are we getting, at what precision and cost?* It informs whether to scale, narrow or stop. It is not confirmatory.

---

## Stage S0 · Local smoke (₹0, CPU / Colab T4)

**Model:** Qwen3.5-0.8B or 2B. **Env:** excerpt env only (no Docker).

Steps:

1. Build the toy export excerpt (save → enqueue snapshot → worker read; two worker variants).
2. Run oracle: confirm executable outputs match the truth table (docs/00 §3).
3. Run 3 episodes with the tiny model through the scaffold. Log token IDs.
4. Construct `REL`/`IRR` replays from one episode.
5. Run G2, G3, G5, G6, G7, G9, G10.
6. Run one E2A pair with all controls. Effects will be noise; check only that every number is produced and that self patch ≈ 0, null patch = 0.
7. Run V0 rule-based agents through the scorer.
8. Generate the run report (markdown) automatically.

**Pass:** every artefact listed below exists, every G-test listed passes, report renders.

Artefacts checklist:

- [ ] `episodes/*.jsonl` with token IDs
- [ ] `decisions/*.jsonl` with PI justified classes
- [ ] `captures/*.safetensors` + manifest with sha256
- [ ] `scores/*.jsonl` (shortlist class log-probs)
- [ ] `interventions/*.jsonl` (targeted, reverse, self, irrelevant, random)
- [ ] `runs/<run_id>/report.md` with config hash and versions

## Stage S1 · GPU smoke on one real issue (≈ ₹100 to ₹200)

**Model:** primary candidate (Qwen3.5-9B on A100-40GB). **Env:** one verified SWE-Bench Pro issue in Docker.

Steps:

1. Launch env host; build the issue image; run oracle.
2. Serve model with vLLM; log kernel path.
3. Run 2 full episodes (thinking on), capped at N steps and M tokens.
4. Teacher-force both episodes in HF; check G7 on real agent traces.
5. Build one `REL`/`IRR` pair from the verified decision point; capture; run E2A controls.
6. Copy artefacts off the instance; release instance.

**Pass:** env works, episodes complete, replay fidelity holds on real traces, full pipeline produces a report. Record GPU seconds, memory, storage, ₹ per episode.

**Stop rules:** if install/load takes > 1 hour, stop and debug locally. If G7 fails, fix once, else fallback model.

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

Output: projected cost of the required event count (docs/02 §6) using the conservative yield. Compare with the Paper 1 allocation.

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
| Clean competence near chance | Model too weak | Move to stronger candidate or narrow to excerpts |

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
| Replication / frontier | E3A result | independent family, API |
| Campaign C | seed-level precision fits ₹2,800 | Paper 2 pilot |
| E6 | Paper 1 identifies a lever | repair evaluation |

Never skip a rung. Never run `confirm` issues during smoke or pilot.
