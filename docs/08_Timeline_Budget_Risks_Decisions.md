# 08 · Timeline, Budget, Risks and Open Decisions

Status: **[OURS-P]**. Dates through 18 Dec are proposed IST milestones for the Lossfunk residency demo. Later phases depend on measured feasibility.

---

## 1. Timeline

| Dates (IST) | Milestone | Deliverable | Spend |
|---|---|---|---|
| **3 to 6 Dec** | Build the instrument | Screen 30 to 60 public SWE-Bench Pro issues; record issue, checkout, image digest, licence, tests, oracle. One verified issue in three views plus `REL`/`IRR` pair. S0 local smoke passes. V0 known-route, sham and redundancy controls run blind. | ₹0 |
| **7 to 10 Dec** | Test feasibility | S1 GPU smoke. P1: clean competence, natural wrong-diagnosis yield, scorable decisions, GPU time, memory, storage, ₹ per usable decision, all exclusions logged. Choose model, action cutoff, minimum meaningful contrast and prediction gain. | ≤ ₹800 total for feasibility, subject to spend approval |
| **11 to 15 Dec** | Controlled pilot | Common baseline capture for E1/E2A/E2B on dev. Freeze sites/donors on dev half. Verify signs under donor reversal, relevance switch, random controls. Report inconclusive if precision inadequate. Demo figure. | inside ₹800 |
| **16 to 18 Dec** | Demo | One executable case; what was visible at each decision; competing explanations; measured intervention controls; cost; CIs where estimable; continue / narrow / stop decision. If clean controls fail, show why and report stop. | none |
| After demo | Paper 1 | Conditional on E2A GO: natural trajectories once for E3A/B; baselines; resampling comparison on cost-matched subset; replication; frontier behaviour if affordable | ₹4,800 |
| After training calibration | Paper 2 | E4 paired arms and seeds once; reuse checkpoints and prefixes for E5A/B | ₹2,800 |
| Conditional | E6 | One frozen lever vs best matched comparison | ₹600 |
| Submission | Venue chosen against results and actual deadline | Permitted cases, frozen protocol, waterfall, uncertainty, nulls, scope | none |

## 2. Budget

| Bucket | Ceiling | Gate to spend |
|---|---|---|
| Feasibility | ₹800 | PI spend approval |
| Paper 1 incl. replication | ₹4,800 | E2A GO |
| Paper 2 pilot | ₹2,800 | seed-level precision fits |
| Repair | ₹600 | Paper 1 identifies lever |
| Reserve | ₹1,000 | PI decision |
| **Total** | **₹10,000** | |

Live checks: re-check JarvisLabs INR price on launch day; GST treatment of credits unknown; keep wallet floor.

## 3. Risk register

| # | Risk | Likelihood | Impact | Mitigation / early signal |
|---|---|---|---|---|
| 1 | Too few eligible issues with clean diagnostic decisions | Medium | High | Candidate rate measured 3 to 6 Dec; widen families or narrow claim |
| 2 | Only 11 public repos → few clusters, wide intervals | High | High | Family-level split; honest intervals; replication family |
| 3 | Open model too weak as agent; low natural-event yield | Medium-high | High | Apply the SWE/τ² feasibility gate; excerpt-only fallback |
| 4 | Docker not runnable on JarvisLabs instance | Medium | Medium | Verify day 1; separate x86 env host |
| 5 | Hook or replay mismatch | Medium | High | G1 to G10; resolve backend parity before interpretation |
| 6 | Generic push masquerades as mechanism (Pythia precedent) | Medium | High | V0; random and unrelated-entity controls; donor reversal |
| 7 | Forced-choice effect without free-generation effect | Medium | Medium | Always run free generation; report separately |
| 8 | Generic probe matches readout in E3A | Medium | High | Narrow Paper 1 to controlled causal finding |
| 9 | GPL licence constraints on releasing excerpts | High | Low | Release under source licence with attribution |
| 10 | Pretraining contamination of public issues | Medium | Medium | Rely on substituted evidence that cannot be memorized; report |
| 11 | Paper 2 seed variance too high for ₹2,800 | Medium | Medium | Pilot variance first; report as pilot |
| 12 | Novelty erosion (fast-moving area) | High | High | Rerun literature check against the exact supported claim before submission |
| 13 | Single annotator bias | Medium | Medium | Visible-evidence-only rule; ambiguity class; optional second annotator on a sample |
| 14 | Budget overrun (idle, failed runs, price change) | Medium | Medium | Reserve; stop rules; release instances |

## 4. Open decisions for the PI

| ID | Decision | Default proposal | Needed by |
|---|---|---|---|
| D1 | Sign off design for feasibility | Approve | 3 Dec |
| D2 | Approve ₹800 feasibility spend | Approve, staged (S1 first ≤ ₹200) | 7 Dec |
| D3 | Split unit: repository vs family-within-repository | Family within repo, repo-clustered CIs reported | before variants (5 Dec) |
| D4 | Primary model | Smallest candidate passing gate + yield | 10 Dec |
| D5 | Scaffold and whether to add structured diagnosis turns | Minimal scaffold, no forced diagnosis turns | 7 Dec |
| D6 | τ values, N, harm tolerance | From pilot | before confirm |
| D7 | Independent family for E3B | Llama-3.1-8B-Instruct, substitute Olmo 3 7B Think if required | after E2A |
| D8 | Frontier API model and budget | One model, behavioural only | after E3A |
| D9 | RL arm in Paper 2 | Defer; SFT arms first | after E4 pilot |
| D10 | E6 lever | State-triggered recheck vs identical recheck with a visible-only trigger | after E3A |
| D11 | Second annotator on a sample | Optional | before confirm |
