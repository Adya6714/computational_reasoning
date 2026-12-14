# Cross-lineage feasibility — Tülu 3 (GO / NO-GO)

Date: 14 December 2026 · Budget probed: **₹140** · **No weights downloaded**.

## Candidate lineage

AllenAI **Tülu 3** on Llama 3.1 — genuinely independent of Olmo Think.

| Stage | 8B Hugging Face ID (public) |
|---|---|
| Base | `meta-llama/Llama-3.1-8B` (Llama license / access gate) |
| SFT | `allenai/Llama-3.1-Tulu-3-8B-SFT` |
| DPO | `allenai/Llama-3.1-Tulu-3-8B-DPO` |
| Final (RLVR) | `allenai/Llama-3.1-Tulu-3-8B` |

Sources: [Tulu 3 collection](https://huggingface.co/collections/allenai/tulu-3-models),
[Ai2 Tülu 3 blog](https://allenai.org/blog/tulu-3-technical).

## Access / storage / tokenizer

- **Access:** AllenAI weights public; **Llama 3.1 base** requires Meta license acceptance.
- **Tokenizer:** Llama-3.1 family — **not** compatible with Olmo Think tokenization or
  frozen Olmo predictors. Predictors **must not** transfer; any replication needs
  **refit or a new protocol**.
- **Disk:** 8B × 3 stages ≈ **45–60 GB** weights (+ caches). Mac disk is limited;
  downloads should be GPU-host only — still **hours** and **out of band** for today.
- **Prompting:** Chat templates differ from Olmo Think / P1b; exec_status programs need
  re-validation.

## Cost vs ₹140 and 8 PM IST

Panel A Olmo 7B production (1000 pairs, 3 stages + margins) used ~0.76 h ≈ ₹64 on
cached snapshots. Tülu 8B similar size → **similar inference** *if already cached*.
**Today:** weights are **not** on the paused JarvisLabs hosts; fetch + convert +
preflight alone can consume most of ₹140 and the remaining calendar time.
Scientifically meaningful **held-out replication** also requires a new eligible cohort
definition and **cannot** reuse frozen Olmo M0–M4 weights.

Exploratory transfer of Olmo predictors onto Tülu would be **invalid**.

## Verdict

# **NO-GO for today**

Evidence: independent SFT/DPO/RLVR checkpoints exist and are the right long-term
target, but (1) Llama access + multi-tens-of-GB download, (2) tokenizer/predictor
incompatibility, and (3) ₹140 / same-day deadline make a *scientifically meaningful*
held-out replication infeasible before 8 PM IST without weakening safeguards.

**Deferred:** after demo day, provision Tülu-8B snapshots on GPU host and design a
**new** preregistered cross-lineage protocol (not Olmo predictor transfer).
