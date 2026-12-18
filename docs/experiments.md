# Experiments index

One row per experiment or analysis lane. Hours are **dry-run** estimates for Qwen3-4B / Olmo as
noted (no GPU spent). Status words: **built** / **proposed** / **not run**.

| Experiment | Question | Paper | Code module | CLI | Prereg | Gate | GPU hours (dry-run) | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E0 competence | Clean accuracy, PERSIST / justified-update band on StaleState-Py | design RQ3 / G0 | `rc/exp/e0_competence.py` | `rc run score` | `prereg/gates.yaml` G0 | G0 | ~0.91 A100-h (1,200 items) | built; not run |
| E0 items | Balanced single-item generator (note mix) | design benchmark | `rc/gen/e0_items.py` | `rc gen e0-items` | — | — | 0 (CPU) | built |
| Frontier export | Stage-0 human prompts + answer key | design anchors | `rc/gen/frontier.py` | `rc gen export-frontier` | `prereg/prompt.yaml` | — | 0 (CPU) | built |
| E1 probes | Decode current state at `pos_read` on PERSIST trials | design E1 / C1 baseline | `rc/exp/e1_probes.py` | `rc e1 probes` | — | after G0 | offline on cache | built; not run |
| E2 interchange | Which of value / instruction / binding / none does the site carry? | design Paper 1; triad instrument | `rc/exp/e2_interchange.py` | `rc e2 sweep\|localize\|test` | `prereg/triad_rule.md` | G1 (after freeze) | ~9.8 A100-h (+2.5 setup) sweep–test | built; not run |
| E2 CMAP | Cross-model activation patch base ↔ trained | Prakash et al. arXiv 2402.14811 | `rc/exp/e2_interchange.py` | `rc e2 cmap` | `prereg/post_training.md` | — | (within E2/E4 budgets) | built; not run |
| E4 cue LoRA | Cue-binding recovery under FULL / QK / OV / MLP × data arms | design Paper 2 / C4 | `rc/exp/e4_train.py` | `rc e4 train` | — | after G0; PI spend | 33 runs: ~22.4 FLOP-h / ~8.75 design-h | built; not run |
| E5 attribution | Removal/rescue + Shapley of E4 gain by component | design C4; method 1–2 | `rc/exp/e5_attrib.py`, `rc/analysis/arms.py` | `rc e5 attrib`, `rc analyse arms` | — | after E4 | campaign YAML (needs GPU for live dry-run device) | built; not run |
| Post-training (lane A) | H-PT1 stronger / H-PT2 switch / H-PT3 no change | Prakash et al. 2402.14811 | `rc/analysis/post_training.py` | `rc analyse post-training` | `prereg/post_training.md` | — | 0 (offline labels) | built; proposed; not run |
| RvC bridge (lane B) | Value vs instruction by `value_form` | design value-form factor | `rc/analysis/rvc.py` | library API | `prereg/rvc_bridge.md` | — | 0 (CPU) | built; proposed; not run |
| Tier 2 depth (lane C) | Same instrument on graph/DP/VM with `depth` | design Tier 2 | `rc/gen/templates/a{1,4,8}_*.py` | `rc gen items` (Tier 2 families) | — | after G1 | generator CPU; campaigns not run | built; not run |
| Olmo developmental (lane D) | Readability before use across SFT→DPO→RLVR | design C2 / E3B | `rc/analysis/developmental.py` | `rc analyse developmental` | `prereg/developmental.md` | — | ~15 A100-h estimate | built; proposed; not run |
| Repr I1 helix | Helical number geometry; helix vs ortho patches | Kantamneni & Tegmark arXiv 2502.00873 | `rc/repr/helix.py` | `rc repr helix-fit\|helix-patch` | `prereg/repr.md` | — | fit 0; patch ~0.22 | built; proposed; not run |
| Repr I2 J-lens | True-vs-stale number race via Jacobian lens | Gurnee et al. arXiv 2607.15495 | `rc/repr/jlens.py` | `rc repr jlens-fit\|race` | `prereg/repr.md` | — | fit ~0.92; race ~0.05 | built; proposed; not run |
| Repr I3 neurons | Stale-writing MLP neurons; ablate vs random | Arora et al. arXiv 2601.22594 | `rc/repr/neurons.py` | `rc repr neurons-rank\|neurons-ablate` | `prereg/repr.md` | — | rank ~0.10; ablate ~0.26 | built; proposed; not run |
| Repr I4 address vs payload | Separate address from payload coordinates | — | — | — | — | — | — | not built |
| Toy track T | Planted fix recovered by E5 pipeline | design Step 8 | `rc/toy/` | `rc toy train\|plant\|attrib` | — | before E5 claims | ~4 h / Rs ~200 (design) | built; not run |
| E2B / E3 / E5B / E6 | Timing / natural errors / compose / recheck policy | design | stub modules only | — | — | — | — | not built |
| Rehearsal | End-to-end dress rehearsal on Qwen3-0.6B | — | `scripts/rehearse_local.sh` | `make rehearse` | — | before GPU E0 | local/Colab T4 or A100 | built; not run |
