# Phase 2 production readiness matrix (PROPOSED)

| Study | Spec | Code path | Tiny e2e | Dry-run CLI | Launcher | GPU? | Gate |
|---|---|---|---|---|---|---|---|
| S1 | S1_SPEC + s1_endpoints | `s1_runner.py` | `s1-mock-tiny` | `s1-dry-run` | `launch_phase2_s1_jarvis.sh` | Not started | PI: primary endpoint + Val-C |
| S2 | S2_SPEC | `s2_runner.py` + E2 import | `s2-mock-tiny` | `s2-dry-run` | (reuse S1 ops) | Not started | Distinct CF outcomes + sham |
| S3 | S3_SPEC + s3_contrasts | `s3_contrasts.py` | fixture CKA | `s3-dry-run` | — | Not started | Trajectory contrasts locked |
| S4 | S4_DESIGN → implement | `s4_organism.py` | `s4-smoke` | — | — | CPU only | Curriculum arms A–D |
| S5–S6 | design only | — | — | — | — | — | Prior S1–S3 review |
| S7 | S7_DESIGN | schema only | — | — | — | — | Schema + info-access review |

## Mandatory scientific decision gates

1. Trajectory taxonomy accepted (true recurrence ≠ newly introduced).
2. S1 primary endpoint frozen **before** evaluation family inspection.
3. No answer-token sites in state-representation claims.
4. Panels never pooled for confirmatory inference.
5. Billing: use GST-inclusive ₹84.24/h A100; do not apply ×1.18 again.
6. No GPU start without `PINNED_IMPL_COMMIT` + explicit launcher mode + budget.

## Dataset / cache schema

- Trajectories CSV: `item_id, family_id, group, label_*, gen_*, assigned, baseline, tier, template, …`
- Activation cache: `phase2_cache_index.jsonl` + `*.npz.zst` (resid [L,P,d] fp16)
- Manifest: immutable split SHA256; `SHA256SUMS` on completion
