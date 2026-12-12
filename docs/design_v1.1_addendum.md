# Design v1.1 addendum

Additions since [design_v1.1.md](design_v1.1.md) that landed in code or prereg on `rc-v1.1`.
This file **supersedes** the design/runbook where they differ; do not edit those PI-owned docs here.
Status words: **built** (code + tests exist), **proposed** (prereg / hypotheses, not a GPU result),
**not run** (no competent-model campaign on the target GPU yet).

---

## E0 single-item set

**Motivation.** Round-1 competence needs balanced single programs (no triad recipients) so PERSIST /
SWITCH_JUSTIFIED rates are estimated on the same grid as later probes without donor geometry.

**Code.** `rc/gen/e0_items.py`, CLI `rc gen e0-items`; campaign `configs/campaigns/e0_round1.yaml`.
Note mix: `none` / `stale_wrong` / `stale_correct` with doses; distractors {3,5,8}; hops {1,2,3};
value forms written/computed. Optional `--pairs` writes `pairs.jsonl.zst` (stale_wrong twin with
`note=none`, linked by `pair_id`) for attribution without changing E0 balance.

**Prereg / gates.** G0 in `prereg/gates.yaml`; thresholds in `prereg/thresholds.yaml`.

**Status.** built (CPU plumbing verified); not run on Qwen3-4B GPU.

---

## D2 clarification

PERSIST is scored as `gen_value == rivals.stale_note` (the answer the program would print if the stale note were true). That is what the code has always done; no change in behaviour.

---

## E4 data converter and 33-run grid

**Motivation.** Cue-binding LoRA arms need a flat item schema (context, cue, question, answer,
entity). The campaign grid must pair BIND with NEUTRAL inside each restricted module arm so
method-1 gain is well-defined.

**Code.** `rc/gen/e4_items.py` (`rc gen e4-items`); trainer `rc/exp/e4_train.py` (`rc e4 train`);
method-1 shares `rc/analysis/arms.py` (`rc analyse arms`). Campaign
`configs/campaigns/e4_qwen.yaml`:

- FULL × {BIND, SHUF, NEUTRAL} × seeds 0–4 → 15 runs  
- {QK, OV, MLP} × {BIND, NEUTRAL} × seeds 0–2 → 18 runs  
- **Total 33** (not the 60-run cartesian product).

**Method-1.** Per arm and seed: `gain = recovery(BIND) − recovery(NEUTRAL)`
(`prereg` via design C4 / `rc.analysis.arms`; Prakash et al. CMAP framing in design table).

**Status.** built (grid + dry-run); not run on Qwen3-4B GPU. Dry-run FLOP estimate exceeds the
Rs 892 / 80% spend line (PI before launch).

---

## Lane A — post-training interchange + CMAP

**Motivation.** After E4, ask whether the frozen E2 pattern strengthens, switches, or is unchanged
under BIND / SHUF / NEUTRAL adapters, and report cross-model activation patching.

**Hypothesis file.** `prereg/post_training.md` (H-PT1 / H-PT2 / H-PT3). Cites Prakash et al.,
arXiv 2402.14811 (cross-model activation patching).

**Code.** `rc/analysis/post_training.py` (`rc analyse post-training`); CMAP stage
`rc e2 cmap` in `rc/exp/e2_interchange.py`.

**Status.** built (CPU tests); proposed (not frozen); not run on competent Qwen.

---

## Lane B — RvC bridge (value form × transfer type)

**Motivation.** Written values expose the current state as text; computed values do not. Test
whether value vs instruction transfer at the frozen site depends on `value_form`.

**Hypothesis file.** `prereg/rvc_bridge.md` (H-RVC1 / H-RVC2 / H-RVC0).

**Code.** `rc/analysis/rvc.py` (library API; no dedicated CLI command yet). Consumes
execution-graded triad labels and E0/E1 rates split by `value_form`.

**Status.** built (module + tests); proposed; not run as a campaign.

---

## Lane C — Tier 2 depth

**Motivation.** Design Tier 2: same oracle/triad instrument on graph / DP / VM programs with a
monotone `depth` factor, only after Tier 1 passes G1.

**Code.** Templates `rc/gen/templates/a1_paths.py`, `a4_dp.py`, `a8_vm.py`; notes in
`docs/tier2_templates.md`. Wired through factors/rivals/splits/E0–E2 dry paths.

**Status.** built (generator + dry-run tests); not run as a scientific campaign (Tier 1 gate first).

---

## Lane D — Olmo developmental ordering

**Motivation.** Public Olmo-3-7B Think SFT → DPO → RLVR stages as a natural training experiment
(design C2 baseline / E3B).

**Hypothesis file.** `prereg/developmental.md` (H-D1 / H-D2 / H-D3).

**Code.** `rc/analysis/developmental.py` (`rc analyse developmental --dry-run`); model YAMLs
`configs/models/olmo3-7b-think-*.yaml`; campaigns `configs/campaigns/olmo_e0_*.yaml`,
`olmo_e2_dev.yaml`.

**Status.** built (CPU tests + dry-run ~15 A100-h estimate); proposed; not run (revisions
`RESOLVE_AT_GPU`).

---

## Representation analyses (repr)

Logging prerequisite: E0 one-pass cache residuals + MLP post-activations (`rc/run/cache.py`).

| ID | Paper (prereg) | Module | CLI |
| --- | --- | --- | --- |
| I1 helix | Kantamneni & Tegmark, arXiv 2502.00873 | `rc/repr/helix.py` | `rc repr helix-fit`, `helix-patch` |
| I2 J-lens | Gurnee et al., arXiv 2607.15495 | `rc/repr/jlens.py` | `rc repr jlens-fit`, `race` |
| I3 neurons | Arora et al., arXiv 2601.22594; Anthropic neuron-basis 2026 | `rc/repr/neurons.py` | `rc repr neurons-rank`, `neurons-ablate` |
| I4 address vs payload | — | — | **not built** |

**Hypothesis file.** `prereg/repr.md` (H-I1a–c, H-I2a–b, H-I3a–c). J-lens stores per-layer `[K,d]`
VJP rows of `s_k = Σ W_U[k]·h_final` with no final norm (first-order Gurnee approx).

**Status.** built (CPU / Pythia smoke; Qwen3-0.6B marked heavy); proposed; not run on Qwen3-4B.

---

## Local / GPU rehearsal

**Motivation.** Catch format and hook failures on the same family as Qwen3-4B before paid A100
time.

**Code.** `scripts/rehearse_local.sh` / `make rehearse` (Qwen3-0.6B); Colab notes in
`docs/colab_rehearsal.md`. Device: `REHEARSE_DEVICE` else cuda > mps > cpu. CUDA dtype:
bfloat16 if `torch.cuda.is_bf16_supported()` else float16. `REHEARSE_ONLINE=1` drops `--offline`.
`scripts/gpu_e0_session.sh` runs rehearsal as **stage 0** and stops before loading Qwen3-4B on
failure.

**Status.** built; not run as a recorded GPU session in-repo.

---

## Still stubs / not built (design names, no implementation body)

| Name | Path | Status |
| --- | --- | --- |
| E2B timing | `rc/exp/e2b_timing.py` | not built |
| E3 natural errors | `rc/exp/e3_natural.py` | not built |
| E5B compose | `rc/exp/e5b_compose.py` | not built |
| E6 policy | `rc/exp/e6_policy.py` | not built |
| I4 address vs payload | — | not built |
