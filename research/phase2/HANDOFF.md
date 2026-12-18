# Phase 2 handoff · 15 December 2026

Branch: `work/phase1` tracking `origin/rc-v1.1`. **No new branch.** No GPU
instances created/resumed. No model-weight downloads. Phase 1 frozen artefacts
untouched. Specs remain **PROPOSED** (no freeze events).

## 1. Repository and commit audit

| Item | Value |
|---|---|
| Worktree | `/Users/adya/Projects/cr-phase1` |
| Branch | `work/phase1` → `origin/rc-v1.1` |
| Base tip before Phase 2 | `6e576c6` (mech launchers / A30 billing) |
| Implementation commit | `5bba2d90b7a37fa459aeb2d1c28ad0326e538ee0` |

Recent Phase 1 context on tip: Panel A/B confirmatory analyses, generic
copying + negative steering GPU paths, L1/W1 instruments.

## 2. Existing component reuse inventory

| Component | Path | Phase 2 use |
|---|---|---|
| Activation capture / fp16 zstd cache | `rc/run/cache.py` | Pattern + size discipline; S1 uses compact selected-site cache |
| Hooks (capture/patch/sham) | `rc/run/hooks.py` | S1 capture; S2 instrumentation |
| Model load + pins | `rc/run/model.py`, `configs/models/olmo3-7b-think*.yaml` | Checkpoint revisions |
| P1 backend pins | `rc/exp/phase1/p1_backend.py` | Cross-checked by `assert_pins_match_backend` |
| Snapshot resolve | `rc/exp/phase1/snapshot_resolve.py` | Future GPU preflight (not invoked) |
| Program positions | `rc/exp/e2_interchange.program_positions` | Audited spans |
| Exec-status spans | `rc/exp/exec_status_repr.py` (`span_positions`, `cache_unit`) | Prefer for exec-status units when packing full E0-style caches |
| Tokenizer align / G1–L1 tests | `rc/exp/phase1/tokenizer_align.py`, G1/L1 tests | Avoid silent alignment bugs |
| E1 probes | `rc/exp/e1_probes.py` | Grouped CV / baseline patterns reused in `phase2.probes` |
| E2 Engine / DAS | `rc/exp/e2_interchange.py`, `rc/run/das.py` | Production S2 triad-style interchange (hooks used in CPU fixtures first) |
| L1 donor cache | `rc/exp/phase1/l1.py` (`cache_donor_activations`, `patch_from_cache`) | Cross-checkpoint residual reuse; compact-z `source_rows` caveat |
| Developmental helpers | `rc/analysis/developmental.py` (`map_site_layer`, `local_sweep`) | Wired into S3 `transfer_site_layers` (not its outdated cost helper) |
| W1 / W1b | `rc/exp/phase1/w1.py`, `w1b.py` | Optional weight-level follow-ups after S3 activation diffs |
| Endpoint classify | `rc/analysis.p1.classify` | Trajectory multiclass labels |
| Tiny models | `rc/exp/phase1/tiny.py` | Real tensor CPU tests |
| Manifest / hashing / resume | `rc/common/{manifest,hashing,resume}.py` | Dataset manifests, integrity |

Known G1/L1 pitfalls retained as Phase 2 constraints: compact donor-z indexing,
fail-closed assign/answer alignment, GQA knockout mask expansion, optional
tokenizer sidecars omitted from inference allow-patterns.

## 3. Phase 2 research master

`research/phase2/MASTER_PLAN.md` — four original RQs, Phase 1 evidence,
unresolved questions, dependencies, claim boundaries.

## 4. Scientific specifications (PROPOSED)

- `S1_SPEC.md`, `S2_SPEC.md`, `S3_SPEC.md`
- Design-only: `S4_DESIGN.md`, `S5_DESIGN.md`, `S6_DESIGN.md`

## 5–6. Implementation

Package: `rc/exp/phase2/`

| Module | Role |
|---|---|
| `checkpoints.py` | Exact SFT/DPO/RLVR-0825/final pins |
| `trajectories.py` | Multiclass → groups 1–5 |
| `sites.py` | Span→token align; refuse guessed answer |
| `act_cache.py` | Compact residual cache + resume |
| `extract.py` | S1 pipeline + dry-run |
| `probes.py` | Linear/MLP probes, permutation, lexical/positional, transfer |
| `counterfactuals.py` | Factorial consumer programs (`x+3`) |
| `interchange.py` | S2 arms + sham/patch instrumentation |
| `model_diff.py` | S3 CKA/R²/alignment/hypotheses A–E |
| `storage_estimate.py` | Storage + forward + ₹ estimators |
| `common.py` | Manifests, Holm, endpoints |
| `cli.py` | `rc phase2 …` |

Config: `configs/campaigns/phase2_olmo.yaml`  
Launcher (CPU only): `scripts/launch_phase2_budget_check.sh`

## 7. Historical trajectory counts

From `research/p1/outputs/persistence/dead_labels.csv` (n=320 DEAD):

| Group | n (all) | n (DPO-correct) |
|---|---:|---:|
| Persistent assigned error | 177 | — |
| Temp correction then relapse | 37 | 37 |
| · classic SFT-assigned relapse | 31 | 31 |
| Stable recovery | 3 | 3 |
| Stable correctness | 57 | 57 |
| Other/error | 42 | 1 |
| Other pattern | 4 | 0 |

## 8. Proposed fresh validation population

**Phase-2 Val-C** (`rc phase2 val-c-plan`): family-disjoint from historical 320,
Panel A, Panel B, sealed E2 test; lock predictions before outcomes; immutable
split manifest. Panel A/B **not** fresh confirmation.

## 9. Activation storage estimates (selected resid, 16 layers × 5 sites)

Assumed pilot extract n=120 × 4 checkpoints:

| Quantity | Estimate |
|---|---:|
| Bytes / item (fp16 resid, ~zstd) | ~410 KB |
| Total resid-only | ~187 MB |
| With attn+mlp (×3) | ~561 MB |
| Policy | Remote `/tmp` → verify persistent volume; **no multi-GB Mac download** |

Full 32-layer × all sites × attn/mlp on full 320×4 would be multi-GB — not proposed for Mac.

## 10. Forwards, timing assumptions, GPU costs (planning only)

Assumptions: A100 ₹84.24/h GST-incl.; S1 0.40 s/fwd; S2 0.45 s/fwd.

| Study | Forwards (pilot plan) | ₹ est. | Ceiling | Within? |
|---|---:|---:|---:|---|
| S1 | 480 | ~17 | 350 | yes |
| S2 | ~80 pairs × arms × sites (see estimator) | see `rc phase2 estimate S2` | 400 | yes* |
| S3 | mostly CPU; placeholder GPU confirm ≤80 | 80 | 400 | yes |

\*Re-run `rc phase2 estimate all` on the host before any spend. **GPUs not started.**

## 11. CPU test and lint evidence

```sh
uv run ruff check rc/exp/phase2 tests/test_phase2_*.py   # clean
uv run mypy rc/exp/phase2 --ignore-missing-imports       # clean
uv run pytest -q tests/test_phase2_*.py                  # 17 passed
```

Tiny-model real tensor tests: sham unchanged; residual patch changes tensors;
cache resume idempotent. **No experimental results claimed from fixtures.**

## 12. Remaining blockers

**Scientific**

1. PI review of PROPOSED S1–S3 specs before freeze / GPU.
2. Finalize Val-C generation protocol and blocklist vs Panel A/B/historical.
3. Stable recovery n=3 — underpowered; plan oversampling or Val-C enrichment.
4. S3 causal validation blocked on S2 discovery sites.
5. Optional crosscoder deferred pending baseline residuals.

**Operational**

1. Mac disk critically low (~0.4–1 GB free during this work) — keep activations off Mac.
2. JarvisLabs: use `/home/cr_a/.venv/bin/python`; prefer `/tmp`; verify persistent storage; A30/A100 GST-incl. rates.
3. Do not start GPUs until PI budget authorization per study.
4. S4–S6 design-only until review.

## 13. Implementation commit SHA

Implementation: `5bba2d90b7a37fa459aeb2d1c28ad0326e538ee0`.
Tip after handoff-note commit: see `git rev-parse origin/rc-v1.1`.
