# Runbook status

Companion to [runbook_v1.1.md](runbook_v1.1.md) (PI-owned; do not edit that file here).
Where this table and the runbook disagree, prefer [design_v1.1_addendum.md](design_v1.1_addendum.md)
and the code on `rc-v1.1`.

Status words for steps: **built** / **superseded** / **not built**.
(Scientific campaigns remain **not run** on Qwen3-4B until a GPU session is recorded.)

## Setup S0.1–S0.10

| Step | Status | Note |
| --- | --- | --- |
| S0.1–S0.10 | superseded | Original artifact-only checklist; repo now has uv layout, CI, manifests, seeds. Treat engineering Step 1 as **built**. |

## Step 1 — environment and CLI

| Item | Status |
| --- | --- |
| uv project, `rc` CLI, manifests, seeds, lint/test | built |

## Step 2 — Tier 1 generator (S1.1–S1.7)

| Step | Status |
| --- | --- |
| S1.1 schema | built |
| S1.2 factors / names | built |
| S1.3 Template / LineBuilder | built |
| S1.4 template rules (tests) | built |
| S1.5 R1/R2/R3 templates | built |
| S1.6 reference 120 / 225 / 225 / 207 | built |
| S1.7 donors + `rc gen render\|demo-triad\|balance` | built |

## Steps 3–5 — oracle, rivals, triads, splits, alignment

| Item | Status |
| --- | --- |
| Oracle / rivals / distinctness / splits / token alignment | built |
| `rc gen items` triad stores | built |
| Sealed test open path (`rc.analysis.sealed`) | built |

## Step 6 — E0 (S6.0–S6.11)

| Step | Status |
| --- | --- |
| S6.0 freeze gate on GPU | built |
| S6.1 timings / dry-run | built |
| S6.2 round-1 runner + log_pass | built (CPU verified) |
| S6.3 waterfall | built |
| S6.4 later e0_roundN YAMLs | not built (runner reusable) |
| S6.5 thinking-mode sample | superseded (thinking off; P1) |
| S6.6 random-init | built |
| S6.7 SHA256SUMS | built |
| S6.8–S6.11 analyses / G0 packet | built (CPU) |
| E0 single-item generator `rc gen e0-items` | built (addendum) |
| Qwen3-4B E0 GPU session | not built as a recorded run (`gpu_e0_session.sh` ready) |

## Step 7 — E2 interchange (S7.x)

| Item | Status |
| --- | --- |
| units / sweep / localize / write-sites / test | built |
| CMAP (`rc e2 cmap`) | built |
| estimate dry-run | built |
| Site freeze + sealed test campaign | not built (no GPU localize yet) |
| E2B timing module | not built (stub) |

## Step 8 — toy track T

| Item | Status |
| --- | --- |
| `rc toy` tokenizer / train / plant / attrib | built |
| Planted-fix recovery on GPU | not built as a recorded run |

## Step 9 — E4 / E5 / Olmo (S9.x)

| Item | Status |
| --- | --- |
| E4 items converter + 33-run grid | built |
| `rc e4 train` / determinism / params | built |
| E5 attrib + method-1 arms | built |
| E5B compose | not built (stub) |
| Olmo stage configs + developmental analysis | built (CPU / dry-run) |
| E4/E5/Olmo GPU campaigns | not built (not run) |

## Step / design extras (addendum)

| Item | Status |
| --- | --- |
| Post-training labels (lane A) | built |
| RvC bridge (lane B) | built |
| Tier 2 templates (lane C) | built |
| Repr I1–I3 | built |
| Repr I4 address vs payload | not built |
| E3 natural / E6 policy | not built (stubs) |
| Local/Colab rehearsal + GPU stage 0 | built |

## Gates (prereg)

| Gate | Code | Status |
| --- | --- | --- |
| G0 | `rc gate check G0` | built; not run on Qwen3-4B |
| G1+ | triad_rule + thresholds | built (proposed thresholds PENDING-PI); not run |
