# F. Models, Interpretability Tooling and Compute Landscape for RC (as of 2026-11-19)

Prepared for: RC (Reasoning Computation) programme, PI review. Research only: no experiments run, no compute spent, no accounts created, no repos edited.

## 0. How to read this report

Verification tags used on every claim:
- **[V-primary]** verified this session on a primary source (official docs, Hugging Face model card, official pricing page, GitHub README/releases, PyPI JSON).
- **[V-secondary]** verified only on secondary sources (news, blogs, aggregators). Treat as likely but re-check.
- **[TK]** from my training knowledge (cutoff June 2026), not re-verified this session. Re-check before relying on it.
- **[EST]** my own estimate or arithmetic. Assumptions are stated.
- **[UNK]** could not verify. Do not rely on it.

Important limitation: the shared web-search budget for this turn ran out partway through. Direct fetches of primary pages kept working, but some items (Qwen3.5 full size list, Qwen3.6, DeepSeek-R1-Distill details, Pythia, OpenAI/Gemini logprob support) could not be re-searched and are marked [TK] or [UNK].

Exchange rate used: **Rs 94.8 per USD**. This is implied by the PI's JarvisLabs GLM-5.3 figures (Rs 66.34 / $0.70 = 94.8; Rs 208.49 / $2.20 = 94.8) [EST from V-primary USD prices].

---

## 1. Tier 1: closed frontier (behaviour only, via API)

### 1.1 Anthropic [V-primary: platform.claude.com/docs/en/models/overview, /about-claude/pricing, /build-with-claude/thinking, /build-with-claude/extended-thinking]

Note: docs.claude.com now redirects to platform.claude.com.

| Model | API ID | Context / max out | Input / Output per MTok | Batch (50% off) | Thinking |
|---|---|---|---|---|---|
| Claude Fable 5.2 | `claude-fable-5-2` | 1M / 128K | $8 / $40 | $4 / $20 | Adaptive, always on, cannot be disabled |
| Claude Opus 5.5 | `claude-opus-5-5` | 1M / 128K | $4 / $20 | $2 / $10 | Adaptive, always on, cannot be disabled; default effort `medium` |
| Claude Sonnet 5.5 | `claude-sonnet-5-5` | 1M / 128K | $2 / $10 | $1 / $5 | Adaptive |
| Claude Haiku 5.5 | `claude-haiku-5-5` | 1M / 128K | $0.10 / $0.50 (5x above 100K prompt tokens) | $0.05 / $0.25 | Adaptive; default effort `medium` |

Also listed (older): Mythos 5.2 ($8/$40), Fable/Mythos 5.1 and 5 ($10/$50), Opus 5, 4.8, 4.7, 4.6, 4.5 ($5/$25), Sonnet 5 ($2/$10), Sonnet 4.6/4.5/4 ($3/$15), Haiku 4.5 ($1/$5) [V-primary]. Cache read: $0.20/MTok for Fable 5.2 and Opus 5.5 [V-primary].

Methodologically critical facts for RC [V-primary, thinking docs]:
- On Fable 5.2, Opus 5.5 (and Mythos/Fable 5.x), `thinking: {type: "disabled"}` is **rejected**. You cannot get a no-thinking condition on these models. You can only lower `effort`.
- Manual budgets (`type: "enabled"`, `budget_tokens`) are rejected on 4.7 and later. Depth is controlled only by `output_config.effort`.
- Thinking `display` defaults to `"omitted"` on Fable 5.2 / Opus 5.5. `"summarized"` returns a **summary**, never the raw chain of thought ("No display setting returns the raw chain of thought"). Raw thinking only via contacting sales.
- Prompting the model to write its reasoning in the visible answer may be **refused** with `stop_details.category: "reasoning_extraction"` on Fable 5.2, Opus 5.5 and some others.
- Thinking tokens are billed as output even when omitted.
- Logprobs: not mentioned in docs [UNK; I am not aware of logprob support in the Messages API, TK].
- Inference [mine]: Sonnet 5.5 and Haiku 5.5 are not in the "rejects disabled" list, so they may allow a thinking-off condition. This would give a within-family thinking on/off contrast. Verify with one test call before designing around it.

### 1.2 "Sol / Astra" = OpenAI GPT-6.2 Astra and GPT-6.2 Sol (high confidence)

- OpenAI released **GPT-6.2 Astra** (frontier) and **GPT-6.2 Sol** (efficient) on **2026-11-17**, two days before this report [V-secondary: testingcatalog, the-decoder, marktechpost headline; Astra details V-primary on developers.openai.com].
- The PI's "Sol/Astra" matches this pair. Small uncertainty: "Sol"/"Astra" are family names that already existed in GPT-6 Astra and GPT-6.1 Sol, so the PI may mean an earlier version. Recommend pinning to `gpt-6.2-*` explicitly.

| Model | API ID | Context / max out | Input / cached / Output per MTok | Notes |
|---|---|---|---|---|
| GPT-6.2 Astra | `gpt-6.2-astra` | 1,050,000 (max input 922K) / 128K | $8 / $0.40 / $40 | Over 272K input: input 2x, output 1.5x. Batch 50%. Knowledge cutoff 2026-05-18. API **rejects reasoning effort `none`**. [V-primary] |
| GPT-6.2 Sol | `gpt-6.2-sol` | 1M tested by Vals [V-secondary] | $2 / $0.10 / $10 | Same rates as GPT-6.1 Sol [V-secondary] |

- No dated snapshot ID is listed for `gpt-6.2-astra` [V-primary]. The alias may move. Record response `model` field and dates.
- Reasoning trace / summary exposure and logprobs: [UNK] (not on fetched pages). TK: earlier OpenAI reasoning models exposed only reasoning summaries and no logprobs. Verify.
- Both models reached "Critical" cyber threshold in OpenAI's Preparedness Framework, with stricter safeguards that also block some legitimate security work [V-secondary: the-decoder]. Unlikely to affect RC tasks, but refusals on puzzle-like "exploit" phrasings are possible.
- RC-relevant claim [V-secondary, the-decoder citing Epoch AI]: Astra can do complex reasoning within a single output token "with no visible chain of thought", measured at **12.3 serial steps**. This is directly relevant to the "compute vs retrieve" question. Treat as an author claim until the Epoch source is read (Paper Investigator task).

### 1.3 Google Gemini [V-primary: aistudio.google.com/docs/pricing]

| Model ID | Input / Output per MTok (output includes thinking) | Batch | Announced change |
|---|---|---|---|
| `gemini-4-argon` | $2 / $10 | $1 / $5 | **Doubles 2026-12-01 to $4 / $20** |
| `gemini-3.8-flash` | $0.75 / $3.75 | $0.375 / $1.875 | Doubles 2027-01-01 to $1.50 / $7.50 |
| `gemini-3.1-pro-preview` | $2 / $12 (<=200K) | $1 / $6 | none |
| `gemini-3.5-flash-lite` | $0.30 / $2.50 | half | none |
| `gemini-2.5-pro` | $1.25 / $10 (<=200K) | half | none |

- Gemma 4 is free on the Gemini API free tier (rate limited); no paid price listed [V-primary].
- Thought exposure / logprobs for gemini-4-argon: [UNK]. TK: Gemini 2.5-era API exposed thought summaries and had `responseLogprobs` on some models.

### 1.4 Tier 1 recommended roster (information, not decision)
- **Primary:** Claude Opus 5.5, GPT-6.2 Astra, Gemini 4 Argon.
- **Ceiling subset:** Claude Fable 5.2 (ranked 1st on Artificial Analysis index at 65 vs Astra 62 per the-decoder [V-secondary]).
- **Cheap/control:** GPT-6.2 Sol, Claude Sonnet 5.5 (possible thinking-off control), Gemini 3.8 Flash, Claude Haiku 5.5.
- **Timing:** any Gemini 4 Argon runs before 2026-12-01 cost half.

---

## 2. Tier 2: open frontier (behaviour, maybe logprobs)

| Family | Latest (as of 2026-11-19) | Size | Licence | Thinking | Verification |
|---|---|---|---|---|---|
| GLM (Z.ai) | **GLM-5.3** (`zai-org/GLM-5.3`); GLM-5.3 Flash exists on JarvisLabs | 753B total; active not stated on card; tag `glm_moe_dsa` (MoE) | Custom "glm-5.3" licence (text not read) | `reasoning_effort` low/high/max, default max; OpenRouter says reasoning always on, cannot be disabled | V-primary (HF card, OpenRouter) |
| Kimi (Moonshot) | **Kimi K3** (`moonshotai/Kimi-K3`), OpenRouter release 2026-07-16 | 2.8T total / 104B active; 93 layers; 69 KDA (linear) + 24 Gated MLA layers; 896 experts, 16 active; native MXFP4 weights; 1M context | Custom "Kimi K3 License" (secondary sources flag restrictions; not read) | **Always on**; returns `reasoning_content`; effort low/high/max | V-primary (HF card, OpenRouter) |
| DeepSeek | **DeepSeek-V4.1-Flash**, OpenRouter release 2026-09-10; also DeepSeek V4 Pro (0813 GA). No V4.1 Pro found | 763B total (552B backbone + 196B "Engram" memory component); ~8B active prefill / 16B decode; encoder-decoder MoE, 1M context | **MIT** | Reasoning effort 1-100 | V-primary (HF card, OpenRouter) |
| Gemma | **Gemma 4** (2026-03-31; 12B Unified 2026-06-03) | E2B, E4B, 12B Unified, 26B A4B MoE (25.2B / 3.8B active), 31B dense (30.7B, 60 layers, 256K ctx) | **Apache 2.0** (changed from Gemma ToU) | `<|think|>` token toggles thinking on/off | V-primary (gemma.ai model card + releases) |
| Qwen | **Qwen3.8**: Qwen3.8-27B dense (2026-08-14), Qwen3.8-Flash-Next 125B/6B active (2026-08-26), **Qwen3.8-2.4T-A95B** (largest open, 2026-08-12); Qwen3.8-Max is API-only | 27B dense uses Qwen3.5 design (hybrid, 64 layers) | 27B: Apache 2.0. Flash-Next: qwen-community-1.0. 2.4T: custom "qwen3.8-max" licence | 27B: on by default, can disable; effort xhigh/medium/low | V-secondary (systemdesign.academy; JarvisLabs lists Qwen 3.8 27B FP8 V-primary) |

### 2.1 Hosted prices (USD per 1M tokens) and logprob availability

| Model | JarvisLabs Token Factory [V-primary] | First-party | OpenRouter cheapest listed | Endpoints with `logprobs`+`top_logprobs` on OpenRouter [V-primary, endpoints API] |
|---|---|---|---|---|
| GLM-5.3 | $0.70 / $2.20 (Rs 66.34 / 208.49) | Z.ai $1.40 / $4.40 | $0.0699 / $1.40 (Wafer) | 22 of 49 endpoints (e.g. Wafer us $0.07/$1.40, Novita fp8 $0.63/$1.98, Cloudflare $0.70/$2.20, Fireworks $1.40/$4.40). **Z.ai and Together endpoints do NOT list logprobs** |
| GLM-5.3 Flash | $0.075 / $0.25 | - | - | [UNK] |
| Kimi K3 | not listed | Moonshot $3 / $15 (no logprobs on OR) | $0.18 / $11.01 | 17 of 29 (e.g. Wafer us $0.276/$9.60, Together $3/$15, Fireworks $3/$15). All 29 support `reasoning`/`include_reasoning` |
| DeepSeek V4.1 Flash | $0.07 / $0.49 | snapshot "1017" via DeepSeek $0.035 / $0.15 | $0.051 / $0.567 | 19 of 39 (e.g. Cloudflare $0.10/$0.90, Novita $0.12/$0.48, Together $0.30/$1.20, Google Vertex $0.30/$1.20) |
| Qwen3.8-27B | $0.30 / $2.35 (FP8) | - | $0.035 / $1.50 | [UNK] (not checked) |
| Gemma 4 31B IT | $0.14 / $0.40 | Gemini API free tier | [UNK] | [UNK] |
| Gemma 4 26B A4B IT | $0.11 / $0.37 | free tier | [UNK] | [UNK] |

Key caveats:
- Many endpoints are quantized (fp4, nvfp4, fp8, mxfp4 tags visible in the endpoint API). Logprobs and even answers differ across quantizations. For any logprob analysis, **pin one provider and record its quantization tag** (OpenRouter provider routing). [V-primary tags; recommendation EST]
- Hidden reasoning: GLM-5.3 and Kimi K3 expose reasoning content (Kimi `reasoning_content` V-primary). DeepSeek V4.1 Flash reasoning exposure via OpenRouter not stated [UNK].
- Self-hosting Tier 2 frontier is not feasible on the PI budget: GLM-5.3 753B in bf16 is about 1.5 TB of weights; Kimi K3 2.8T at MXFP4 is about 1.4 TB [EST: params x bytes]. Tier 2 = API only.

### 2.2 Tier 2 recommended roster
- **Primary:** GLM-5.3, Kimi K3, DeepSeek V4.1 Flash, Gemma 4 31B, Qwen3.8-27B.
- **Alternatives:** DeepSeek V4 Pro (0813) for a stronger DeepSeek point; Qwen3.8-2.4T-A95B for "largest Qwen" (custom licence; check terms); GLM-5.3 Flash and Gemma 4 26B A4B as cheap controls.
- **Bridge to Tier 3:** Gemma 4 31B and Qwen3.8-27B are both API-cheap and self-hostable on one 80-96 GB GPU, so the same model can be studied behaviourally at scale and internally.

---

## 3. Tier 3: internals access (open weights for mechanistic interpretability)

### 3.1 Candidate models

| Model family | Sizes | Reasoning mode | Licence | SAEs / transcoders / crosscoders | Intermediate training checkpoints | Verification |
|---|---|---|---|---|---|---|
| **Qwen3** | 0.6B, 1.7B, 4B, 8B, 14B, 32B dense; 30B-A3B, 235B-A22B MoE | Hybrid thinking on/off in same weights | Apache 2.0 | SAELens pretrained SAEs: 0.6b, 1.7b(+base), 4b, 8b(+base), 14b, 30b-a3b-base. **Qwen-Scope** SAEs: 1.7B, 8B, 30B-A3B. circuit-tracer PLTs: 0.6B, 1.7B, 4B, 8B, 14B | No | Sizes/licence TK; tooling V-primary |
| **Qwen3.5** | Verified: 27B, 35B-A3B, 122B-A10B. Neuronpedia also lists 0.8b, 2b, 4b, 9b | Thinking on by default, `enable_thinking: False` to disable | Apache 2.0 (27B card) | Qwen-Scope SAEs: 2B, 9B, 27B, 35B-A3B (e.g. 27B: TopK, k=50, width 81,920, residual, all 64 layers; licence "qwen"). SAELens lists qwen3.5 2b-base, 9b-base, 27b, 35b-a3b-base. ICA Lens checkpoint for 2B. **No circuit-tracer transcoders** | No | V-primary (27B card, Qwen-Scope HF, SAELens list) |
| Qwen3.5 architecture | 27B: 64 layers in 16 blocks of [3 x (Gated DeltaNet + FFN), 1 x (Gated Attention + FFN)]; hidden 5120; GDN 48 V heads / 16 QK heads, head dim 128 | | | | | V-primary |
| **Qwen3.8-27B** | 27B dense, Qwen3.5 design | Thinking on, can disable | Apache 2.0 | Community ICA Lens checkpoint (GitHub issue on ica-lens-paper) only | No | V-secondary |
| **Olmo 3 / 3.1** | 7B (Base, Instruct, Think, RL-Zero), 32B (Base, Think); Olmo 3.1 32B Think (Dec 2025) | Think variants | Apache 2.0 | None public on SAELens; Neuronpedia lists olmo-3-1025-7b and olmo-3-1125-32b as "request access" only | **Yes, dense**: `stage1-stepXXX` (visible range step 2000 to 1,413,814, mostly every 1,000 steps, several hundred+ branches), `stage2` (3 midtraining mixes at step 47,684), `stage3-step1000..11921` (13 long-context). Data (Dolma 3 mixes) and code released | V-primary (HF card + refs API, partial listing) |
| **Olmo Hybrid 7B** (Mar 2026) | 7B; Base, Instruct (SFT, DPO), Think (SFT only, no RLVR) | Think-SFT | Apache 2.0 | None found | **Yes** (stage1/2/3 branches) | V-primary (HF card). Uses Gated DeltaNet 3:1, needs transformers >= 5.3.0 |
| **Gemma 3** | 270M, 1B, 4B, 12B, 27B (PT and IT) | No native thinking mode [TK] | Gemma Terms of Use [TK] | **Gemma Scope 2** (Dec 2025): every layer, residual / MLP-out / attn-out SAEs, MLP transcoders (with and without affine skip), widths 16k and 262k at 3 L0 levels, residual SAEs up to 1M width at 4 depths, **CLTs for 270M and 1B**, weakly causal crosscoders (4 concatenated layers) for all sizes. JumpReLU + Matryoshka. circuit-tracer PLT collection for all sizes (nnsight backend required) | No | V-primary (LessWrong announcement by GDM team, circuit-tracer README) |
| **Gemma 2** | 2B, 9B, 27B | No | Gemma ToU [TK] | Gemma Scope 1 [TK: all layers for 2B and 9B]; circuit-tracer PLTs and two CLTs (426K, 2.5M) for gemma-2-2b; Neuronpedia most complete here | No | circuit-tracer/Neuronpedia V-primary; rest TK |
| **Gemma 4** | E2B, E4B, 12B Unified, 26B A4B, 31B | `<|think|>` toggle | Apache 2.0 | **No Gemma Scope for Gemma 4 listed**. Neuronpedia shows gemma-4-31b-it sources for layers 0-59 as inference-enabled (source type not stated) | No | V-primary |
| **Llama 3.1 / 3.2 / 3.3** | 3.1: 8B, 70B, 405B; 3.2: 1B, 3B; 3.3: 70B Instruct | No | Llama Community licence [TK] | **Llama Scope** (Llama-3.1-8B base): 256 TopK SAEs, every layer and sublayer (resid, attn, MLP, transcoder), widths 32K and 128K, Apache 2.0, in SAELens. circuit-tracer: Llama-3.2-1B PLT + CLT; Llama-3.1-8B-Instruct TopK PLTs (`facebook/crv-8b-instruct-transcoders`). Neuronpedia: llama3.1-8b, 8b-it, llama3.3-70b-it residual SAEs | No | V-primary |
| **DeepSeek-R1-Distill** | Qwen-1.5B, 7B, 14B, 32B; Llama-8B, 70B | Always reasons (trained on R1 traces) | MIT (plus base-model licence for Llama variants) | SAELens: deepseek-r1-distill-llama-8b SAEs | No | sizes/licence TK; SAELens V-primary |
| **gpt-oss** | 20B, 120B | Reasoning model with effort levels [TK] | Apache 2.0 [TK] | circuit-tracer CLT for 20B (`mntss/clt-131k`); SAELens and Neuronpedia SAEs for 20B | No | tooling V-primary |
| **Pythia** | 70M to 12B | No | Apache 2.0 [TK] | SAELens: pythia-70m-deduped | **Yes**, 154 checkpoints per model [TK] | partly TK |

### 3.2 VRAM for inference plus activation caching (bf16) [EST]

Rule: weights = 2 bytes x params. Add KV cache and activations. Residual cache per token = d_model x n_layers x 2 bytes.

| Model (dims are TK unless noted) | Weights bf16 | Resid cache per token, all layers | Fits on | Notes |
|---|---|---|---|---|
| Qwen3-8B (d 4096, 36 L) | ~16.4 GB | 4096 x 36 x 2 = 0.29 MB | A100-40, A100-80, L40S-class | Comfortable with batch caching |
| Llama-3.1-8B (d 4096, 32 L) | ~16 GB | 0.26 MB | same | NDIF hosts it free |
| Olmo 3 7B (d 4096, 32 L; V-primary dims) | ~14.6 GB | 0.26 MB | same | Checkpoint sweeps: each checkpoint is a fresh ~15 GB download |
| Qwen3-14B (d 5120, 40 L) | ~29.5 GB | 0.41 MB | A100-80 / H100 (A100-40 tight) | |
| Gemma-3-12B (d 3840, 48 L) | ~24 GB | 0.37 MB | A100-40/80 | Gemma Scope 2 SAE weights add memory if loaded per layer |
| Gemma-3-27B (d 5376, 62 L) | ~55 GB | 0.67 MB | A100-80 / H100 (small batch); RTX Pro 6000 96GB or H200 comfortable | |
| Qwen3.5-27B / Qwen3.8-27B (d 5120, 64 L; V-primary) | ~54-56 GB (card: 28B incl. vision) | 0.66 MB residual. **GDN recurrent state** [EST, assumes state = V-heads x dk x dv]: 48 x 128 x 128 x 2 B = 1.57 MB per GDN layer per position; x 48 GDN layers = **~75 MB per position** if you cache state at every token | H100/A100-80 small batch; H200 better | Caching the recurrent "computational state" per token is ~100x the residual cost. Cache only selected positions/layers |
| Qwen3-32B / Olmo 3 32B (d 5120, 64 L) | ~64-66 GB | 0.66 MB | A100-80/H100-80 tight (batch 1-4); **H200 141 GB or RTX Pro 6000 96 GB recommended** | Backward passes (attribution patching) at 32B on 80 GB need small batches or gradient checkpointing [EST, uncertain] |

Disk example [EST]: 1,000 prompts x 512 tokens = 512K tokens. Full residual cache at all layers: 8B = 0.29 MB x 512K = ~151 GB; 32B = 0.66 MB x 512K = ~338 GB. Cache only answer-relevant positions (for example last 32 tokens: 32K tokens -> 9.4 GB at 8B, 21 GB at 32B) or a subset of layers. JarvisLabs storage pricing not verified [UNK].

### 3.3 Tier 3 recommended roster (information, with alternatives)
- **Core A: Qwen3 8B / 14B / 32B.** Same weights with thinking on and off, Apache 2.0, SAEs (SAELens, Qwen-Scope), circuit-tracer transcoders up to 14B, Neuronpedia for 8B and 32B, standard attention (all tooling works).
- **Core B: Gemma 3 4B / 12B / 27B.** Most complete open dictionary suite (Gemma Scope 2: SAEs, transcoders, crosscoders, CLTs at small sizes). Weakness: no native reasoning mode, Gemma ToU licence.
- **Core C (training dynamics): Olmo 3 7B (Base -> Think / RL-Zero) and Olmo 3/3.1 32B Think.** Only family here with dense pretraining, midtraining and long-context checkpoints plus open data and a reasoning post-trained endpoint. Gap: no public SAEs (would need own dictionaries, or ICA Lens which is cheaper to fit).
- **Free scale point: Llama 3.1 8B / 70B / 405B via NDIF + Llama Scope (8B).** Weak as a reasoning model.
- **Alternatives / contrasts:**
  - DeepSeek-R1-Distill-Qwen-7B/14B/32B: reasoning-distilled vs base contrast; SAEs only for the Llama-8B distill.
  - gpt-oss-20B (CLT available) and gpt-oss-120B on NDIF (free): open reasoning model with internals at 120B.
  - Qwen3.5-27B / Qwen3.8-27B and Olmo Hybrid 7B: hybrid linear-attention contrast (explicit recurrent state). Olmo Hybrid also has checkpoints.
  - Pythia: classic training-dynamics baseline (no reasoning ability).

---

## 4. Interpretability tooling as of late 2026

Versions from PyPI JSON queried 2026-11-19 [V-primary]:

| Tool | Latest version (date) | What it can do | What it cannot / caveats |
|---|---|---|---|
| **TransformerLens** | **4.4.0 (2026-11-12)**. 3.0.0 final was 2026-04-17; 4.0.0 was 2026-09-21. The PI's "TransformerLens 3" is already superseded | `TransformerBridge.boot_transformers(...)` wraps raw HF weights; claims 15,000+ models in 140+ families; named support for gated-delta-net (Qwen3.5 / Qwen3-Next), Mamba-1/2, NemotronH. Qwen3.5 adapter fix in v4.2.0; Gemma 4 hook fixes (v3.7.2); OLMo 3 / OLMo 2 fixes (v3.8.0); MoE hook generalisation. 4.x adds vLLM and Inspect drivers, edge attribution patching, built-in logit lens (4.2), sparse probing, subspace interchange interventions and **distributed alignment search** (4.3) | README says legacy `HookedTransformer.from_pretrained` was **removed in 4.0**; release notes describe it as deprecated. Treat legacy code as broken on 4.x and pin `transformer_lens~=2.17` or 3.x for old notebooks. Bridge default numerics differ from HookedTransformer unless `enable_compatibility_mode()`. SSM support experimental |
| **nnsight** | **0.8.3 (2026-11-18)** | Intervention graphs on any PyTorch/HF model; `remote=True` runs on NDIF; vLLM integration with tensor parallelism (logit lens, steering, activation patching, probes examples) | Remote limited to NDIF-hosted models |
| **NDIF** | service | **Free for research**, signup at login.ndif.us. Hosted now: Llama-3.1-8B (hot), Llama-3.1-70B (hot), Llama-3.1-405B (warm), gpt-oss-120b (warm) [V-primary, ndif.us] | Not hosted: Qwen, Gemma, OLMo, DeepSeek distills. Rate limits, queueing and **eligibility for non-US users not stated** [UNK]. No training checkpoints |
| **pyvene** | 0.1.8 (2025-05-26) | Declarative interventions, DAS, interchange interventions | **Stale** (no release in 18 months). TL 4.3 now ships DAS and subspace interchange, which may replace it |
| **SAELens** | **6.55.6 (2026-11-19)** | Train and load SAEs; works with HF and nnsight activations; `SAETransformerBridge`; pretrained SAEs for Gemma 2/3, Qwen3, Qwen3.5, Llama 3.1/3.3, DeepSeek-R1-Distill-Llama-8B, gpt-oss-20b, Pythia-70m, Mistral-7B, GPT-2 | Pretrained list shows no Gemma 4 or OLMo SAEs. Qwen-Scope ships as raw `.pt` dicts (W_enc, W_dec, b_enc, b_dec); SAELens wrapper status unclear |
| **circuit-tracer** (Anthropic / Decode / Neuronpedia) | **0.5.0 on PyPI (2026-03-29)**; GitHub has no tagged releases | Attribution graphs with PLTs/CLTs. Supported: Gemma-2-2B (PLT, CLT), Llama-3.2-1B (PLT, CLT), Qwen3 0.6B/1.7B/4B/8B/14B (PLT), gpt-oss-20B (CLT), Gemma-3 270M-27B PT/IT (PLT, nnsight backend), Llama-3.1-8B-Instruct (TopK PLT). Backends: TransformerLens (default) or nnsight (experimental, slower) | **Pins `transformers>=4.56,<=4.57.3`, `huggingface-hub<1.0`**. Qwen3.5 and Olmo Hybrid need newer transformers (Qwen3.5 card: latest/main; Olmo Hybrid: >=5.3.0; current is 5.23.0), so circuit-tracer cannot run them in the same env [EST from V-primary pins]. No transcoders for Qwen3.5, Gemma 4, OLMo, R1-distills. Memory needs for >2B not documented. Use a separate pinned env |
| **Neuronpedia** | hosted | Feature browser, inference/steering, attribution graphs. Inference-enabled sources include gemma-2-2b (broad), Gemma 3 base 270m-12b residual, llama3.1-8b(+it), llama3.3-70b-it, qwen3-8b, qwen3-32b, gpt-oss-20b, gemma-4-31b-it, qwen3.6-27b (ICA lens) | Many sources are "request access": Gemma 3 IT variants, gemma-3-27b, qwen3-4b/14b/1.7b, all Qwen3.5, olmo-3 7B/32B. Model-level support for graphs and steering not listed |
| **Goodfire Ember** | SDK repo **archived 2025-10-13** | Was a hosted SAE feature API (Llama-3.3-70B-Instruct examples) | Treat as **unavailable** unless confirmed. Hosted API status [UNK] |
| **ICA Lens** (`pip install icalens`; arXiv 2606.11722; GitHub v0.4.0) | 2026 | Fits ICA "lenses" on activations without training an SAE ("substantially more compute-efficient"); token-level views, steering by ICA coordinates, component profiling with logit lens. Checkpoints: GPT-2 small, Qwen3.5-2B; community Qwen3.8-27B (64 layers); Neuronpedia hosts ICA sources for gemma-2-2b and qwen3.6-27b | Linear and not overcomplete. Labels and signs must be checked by experiment. Young tool. Attractive for OLMo checkpoint sweeps where no SAEs exist |

### 4.1 Compatibility matrix (Y = supported, P = partial / unverified path, N = no / not found)

| Model | TL 4.x Bridge | nnsight | pyvene | SAELens pretrained | Other dictionaries | circuit-tracer | Neuronpedia | NDIF free |
|---|---|---|---|---|---|---|---|---|
| Qwen3 8B / 14B | P (expected via HF bridge; not checked in supported_models.json) | Y | P | Y | Qwen-Scope (8B) | Y (8B, 14B PLT) | 8B Y; 14B request | N |
| Qwen3 32B | P | Y | P | N | - | N | Y (residual) | N |
| Qwen3.5 27B / Qwen3.8 27B | Y (Qwen3.5 adapter v4.2.0; 3.8 P) | Y (needs new transformers) | P | Y (3.5-27b) | Qwen-Scope (3.5-27B), ICA Lens (community 3.8) | **N** (no transcoders, transformers pin) | 3.5 request only | N |
| Olmo 3 7B / 32B + checkpoints | Y (OLMo 3 fixes v3.8.0) | Y | P | N | none public | N | request only | N |
| Olmo Hybrid 7B | P (gated-delta-net) | Y | P | N | none | N | N | N |
| Gemma 3 4B / 12B / 27B | P | Y | P | Y | Gemma Scope 2 (full) | Y (nnsight backend) | base Y up to 12B; IT and 27B request | N |
| Gemma 2 2B / 9B | Y [TK] | Y | Y [TK] | Y | Gemma Scope 1 | Y (2B PLT, CLT) | Y | N |
| Gemma 4 31B | P (Gemma 4 fixes) | Y | P | N | none official | N | 31b-it Y | N |
| Llama 3.1 8B | Y | Y | Y | Y (Llama Scope) | Llama Scope incl. transcoders | Y (8B-Instruct TopK PLT; 3.2-1B) | Y | **Y (hot)** |
| Llama 3.1 70B / 405B | P | Y | P | 3.3-70b-it only | - | N | 3.3-70b-it Y | **Y (70B hot, 405B warm)** |
| R1-Distill-Llama-8B / Qwen-7B/14B/32B | P | Y | P | Llama-8B only | - | N | N | N |
| gpt-oss-20B / 120B | P | Y | P | 20B Y | - | 20B CLT Y | 20B Y | **120B warm** |
| Pythia | Y [TK] | Y | Y | 70m only | - | N | request | N |

---

## 5. Cost estimates (show arithmetic) [EST unless noted]

### 5.0 GPU price basis
- JarvisLabs USD [V-primary]: H100 SXM 80GB $3.49 on-demand / $1.54 spot; H200 141GB $4.59 / $2.29; RTX Pro 6000 96GB $2.19 / $1.15; A100 80GB $1.49 / $0.89; A100 40GB $0.89 / $0.79. On-demand billed per second; spot can be interrupted.
- INR page not retrieved. PI's figures: Rs 10,000 = ~30 H100-h -> **Rs ~333/h**; = ~71 A100-80-h -> **Rs ~141/h**. Implied ~Rs 95/USD, consistent with 94.8.
- Spot in INR [EST at 94.8]: H100 ~Rs 146/h; A100-80 ~Rs 84/h; H200 ~Rs 217/h (on-demand ~Rs 435/h); RTX Pro 6000 ~Rs 109/h (on-demand ~Rs 208/h).

### 5.1 (i) 1,000-item behavioural eval

Token assumptions per item:
- **Standard reasoning run:** 1,000 input tokens (problem + instructions), 5,000 output tokens (thinking + answer). Totals: **1M input, 5M output**.
- **Heavy run (max effort):** 1,000 input, 20,000 output -> **1M input, 20M output**.
- Thinking cannot be disabled on Fable 5.2, Opus 5.5, GLM-5.3, Kimi K3, so the "no-thinking cheap" case does not exist for them.
- Reliability work usually needs k repeated samples per item. Multiply by k (k=5 shown).

Formula: cost = (in_M x price_in) + (out_M x price_out).

| Model | Standard (1M in, 5M out) | x5 samples | Batch (if 50% off) | Heavy (1M in, 20M out) |
|---|---|---|---|---|
| Claude Fable 5.2 ($8/$40) | 8 + 200 = **$208** (Rs 19,700) | $1,040 | $104 | 8 + 800 = $808 |
| Claude Opus 5.5 ($4/$20) | 4 + 100 = **$104** (Rs 9,860) | $520 | $52 | $404 |
| Claude Sonnet 5.5 ($2/$10) | 2 + 50 = $52 | $260 | $26 | $202 |
| Claude Haiku 5.5 ($0.10/$0.50) | 0.1 + 2.5 = $2.60 | $13 | $1.30 | $10.10 |
| GPT-6.2 Astra ($8/$40) | **$208** | $1,040 | $104 | $808 |
| GPT-6.2 Sol ($2/$10) | $52 | $260 | $26 | $202 |
| Gemini 4 Argon now ($2/$10) | $52 | $260 | $26 | $202 |
| Gemini 4 Argon from 2026-12-01 ($4/$20) | $104 | $520 | $52 | $404 |
| Gemini 3.8 Flash ($0.75/$3.75) | 0.75 + 18.75 = $19.50 | $97.50 | $9.75 | $75.75 |
| GLM-5.3 JarvisLabs (Rs 66.34 / 208.49) | 66.34 + 5 x 208.49 = **Rs 1,109** ($11.70) | Rs 5,544 | - | Rs 4,236 |
| GLM-5.3 Z.ai ($1.40/$4.40) | 1.4 + 22 = $23.40 | $117 | - | $89.40 |
| GLM-5.3 with logprobs, Novita fp8 ($0.63/$1.98) | 0.63 + 9.9 = $10.53 | $52.65 | - | $40.23 |
| Kimi K3 Moonshot ($3/$15) | 3 + 75 = $78 | $390 | batch $2.28/$11.40 -> $59.28 | $303 |
| Kimi K3 with logprobs, Wafer us ($0.276/$9.60) | 0.28 + 48 = $48.28 | $241 | - | $192 |
| DeepSeek V4.1 Flash, DeepSeek 1017 snapshot ($0.035/$0.15) | 0.035 + 0.75 = $0.79 | $3.93 | - | $3.04 |
| DeepSeek V4.1 Flash JarvisLabs ($0.07/$0.49) | 0.07 + 2.45 = $2.52 | $12.60 | - | $9.87 |
| DeepSeek V4.1 Flash with logprobs, Together ($0.30/$1.20) | 0.3 + 6 = $6.30 | $31.50 | - | $24.30 |
| Qwen3.8-27B JarvisLabs FP8 ($0.30/$2.35) | 0.3 + 11.75 = $12.05 | $60.25 | - | $47.30 |
| Gemma 4 31B JarvisLabs ($0.14/$0.40) | 0.14 + 2 = $2.14 | $10.70 | - | $8.14 |

Tier 3 self-hosted with vLLM (rough throughput assumptions, not measured):
- 8B on one A100-80, assume ~2,000 aggregate output tok/s with batching: 5M / 2,000 = 2,500 s = 0.69 h -> **~Rs 100** (+0.5-1 h setup = Rs 70-140).
- 27-32B on one H100, assume ~1,000 tok/s: 5M / 1,000 = 5,000 s = 1.39 h -> **~Rs 460** on-demand, ~Rs 200 spot.
- Throughput varies 2-5x with sequence length, batch and quantization. Measure on a 50-item pilot first.

Takeaway: a full Tier 1 sweep (Fable, Opus, Astra, Sol, Argon) at standard settings with k=1 costs about 208 + 104 + 208 + 52 + 52 = **$624 (~Rs 59,000)**, or ~$312 with batch. With k=5 it is ~$3,100 (~$1,560 batch). Tier 2 at k=1 is ~$50-130 total. Tier 1 cost is driven by output tokens, so an effort cap and a smaller item subset for Fable/Astra are the main levers.

### 5.2 (ii) Activation caching and patching sweeps

Assumptions: patching dataset of 200 clean/corrupt prompt pairs, ~300 tokens each. Residual-stream patching at every layer x 20 positions. Forward FLOPs = 2 x params x tokens. Effective throughput with hooks and moderate batches = ~35% of dense bf16 peak: A100 312 TFLOPS -> ~109 TFLOPS; H100 989 TFLOPS -> ~350 TFLOPS. (Peak figures TK.)

| Model | Forwards = layers x 20 pos x 200 pairs | FLOPs per forward (2 x N x 300) | Total FLOPs | Time | Cost |
|---|---|---|---|---|---|
| 8B (36 L) | 720 x 200 = 144,000 | 2 x 8e9 x 300 = 4.8e12 | 6.9e17 | A100: 6.9e17 / 1.09e14 = 6,300 s = 1.75 h; H100: 1,970 s = 0.55 h | A100 Rs 247; H100 Rs 183 |
| 14B (40 L, 14.8B) | 800 x 200 = 160,000 | 8.9e12 | 1.42e18 | A100: 3.6 h; H100: 1.13 h | A100 Rs 510; H100 Rs 376 |
| 32B (64 L, 32.8B) | 1,280 x 200 = 256,000 | 1.97e13 | 5.0e18 | H100: 14,300 s = 4.0 h (tight memory); H200: ~4 h | H100 Rs 1,330 on-demand / ~Rs 580 spot; H200 ~Rs 1,740 / ~Rs 870 spot |

Cheaper path: **attribution patching** (one forward + one backward per pair, ~3 forward-equivalents) gives approximate effects for all layers and positions at once: 200 pairs x 3 = 600 forward-equivalents. Even at 32B that is ~1.2e16 FLOPs, about 30-60 seconds of GPU time. Use it to screen, then run exact patching only on top candidates (cuts exact sweeps 5-10x).

Activation caching pass (1,000 prompts x 512 tokens) costs little compute: 32B = 2 x 32.8e9 x 512K = 3.4e16 FLOPs = ~100 s on H100. The bottleneck is disk (151-338 GB for full residual caches, see 3.2).

Olmo checkpoint sweep: per checkpoint, download ~15 GB (7B) and run a small probe/patch set. 20 checkpoints x (download ~3-5 min + 10 min compute on A100) = ~5 h A100 = ~Rs 700 [EST; download speed UNK].

Budget picture for Rs 10,000 JarvisLabs credit [EST]:
- Core compute (8B + 14B full sweeps, one 32B sweep, 20 Olmo checkpoints, Tier 3 behavioural evals on 3 models): ~Rs 250 + 510 + 1,330 + 700 + 3 x ~300 = **~Rs 3,700**.
- Real projects typically spend 2-3x on debugging, env setup and reruns -> **Rs 7,500-11,000**. The credit is enough for one well-planned pass at 8-14B and limited 32B work. Use spot for resumable jobs, on-demand for interactive debugging, and do development on Colab/free GPUs or on 1-4B models first.

### 5.3 (iii) Can NDIF or similar free access replace paid GPUs?
- **Partly.** NDIF gives free remote internals for Llama-3.1-8B/70B (hot), 405B and gpt-oss-120b (warm) [V-primary]. With Llama Scope (8B) this covers SAE work at 8B and patching at 70B-405B scale at zero cost.
- **Cannot replace** the core RC models: no Qwen3, Gemma 3, OLMo checkpoints, or R1-distills on NDIF. Llama 3.1 is not a reasoning model; gpt-oss-120b is the only reasoning model there.
- Unknowns: queueing on "warm" models, per-user limits, and **non-US eligibility** [UNK]. Check with a free account before planning around it.
- Other free options: Neuronpedia hosted inference/steering/graphs for its inference-enabled sources (gemma-2-2b, qwen3-8b, qwen3-32b, llama3.1-8b, gemma-4-31b-it); Gemini API free tier for Gemma 4 behaviour. Colab/Kaggle free GPUs for 1-4B prototyping [TK].

---

## 6. Risks

1. **Hidden or uncontrollable reasoning in Tier 1 (high impact on RC).** Fable 5.2 and Opus 5.5 cannot disable thinking, return only summaries, and may refuse "show your reasoning" prompts (`reasoning_extraction`). GPT-6.2 Astra rejects effort `none`. GLM-5.3 and Kimi K3 also have always-on thinking. Any "thinking vs no-thinking" or process-level analysis must use models with a toggle (Qwen3, Qwen3.5/3.8, Gemma 4, DeepSeek effort 1-100, possibly Sonnet/Haiku 5.5). Tier 1 is outcome-only.
2. **Model churn.** GPT-6.2 launched 2026-11-17. `gpt-6.2-astra` lists no dated snapshot. Gemini 4 Argon doubles price 2026-12-01; Gemini 3.8 Flash on 2027-01-01. Pin model IDs, log the returned model string, request date, effort, and provider.
3. **Provider and quantization variance (Tier 2).** OpenRouter endpoints serve fp4/nvfp4/fp8/mxfp4. Logprobs exist on only some endpoints (none on Z.ai or Moonshot first-party). Pin provider and quantization for all logprob work.
4. **Tooling version conflicts.** circuit-tracer 0.5.0 pins transformers <=4.57.3, but Qwen3.5 and Olmo Hybrid need transformers 5.x. TransformerLens 4.x removed or deprecated HookedTransformer, so older circuit code needs TL 2.17/3.x. Keep separate pinned environments (lockfiles) per tool.
5. **Hybrid-attention models.** In Qwen3.5/3.8 and Olmo Hybrid, 75% of layers are Gated DeltaNet. Attention-pattern analyses do not apply there, recurrent state is large to cache (~75 MB per position at 27B, EST), and no transcoders or attribution graphs exist yet. Interesting scientifically (explicit computational state), but high engineering risk.
6. **Dictionary coverage gaps.** No public SAEs for OLMo (the key training-dynamics family) or Gemma 4. No SAEs for R1-Distill-Qwen. Many Neuronpedia sources are request-only. Plan for own dictionaries or ICA Lens on OLMo.
7. **Licences.** Gemma 2/3 use the Gemma Terms of Use [TK]; Gemma 4 is Apache 2.0 [V]. Llama Community licence [TK]. Qwen-Scope SAEs use a custom "qwen" licence; Kimi K3, GLM-5.3, Qwen3.8-2.4T and Qwen3.8-Flash-Next use custom licences (texts not read). All are probably fine for research and publication. Read before redistributing weights or derived dictionaries.
8. **Goodfire Ember** SDK archived; do not depend on it.
9. **Verification gaps** from the exhausted search budget: Qwen3.5 full size list, Qwen3.6 existence/details (only seen on Neuronpedia), R1-Distill specifics, Pythia, OpenAI/Gemini logprob and reasoning-summary support, NDIF eligibility and limits, JarvisLabs INR and storage prices.

---

## 7. Sources (primary unless marked)
- Anthropic models: https://platform.claude.com/docs/en/models/overview ; pricing: https://platform.claude.com/docs/en/about-claude/pricing ; thinking: https://platform.claude.com/docs/en/build-with-claude/thinking and /extended-thinking
- OpenAI: https://developers.openai.com/api/docs/models/gpt-6.2-astra ; secondary: https://www.testingcatalog.com/openai-launches-gpt-6-2-astra-and-sol-on-chatgpt-and-apis/ , https://the-decoder.com/openai-launches-gpt-6-2-astra-and-sol-with-lower-api-prices-and-some-benchmark-gains/
- Gemini pricing: https://aistudio.google.com/docs/pricing
- JarvisLabs: https://jarvislabs.ai/pricing
- GLM-5.3: https://huggingface.co/zai-org/GLM-5.3 ; https://openrouter.ai/z-ai/glm-5.3 ; endpoints API
- Kimi K3: https://huggingface.co/moonshotai/Kimi-K3 ; https://openrouter.ai/moonshotai/kimi-k3 ; endpoints API
- DeepSeek V4.1 Flash: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash ; https://openrouter.ai/deepseek/deepseek-v4.1-flash
- Qwen3.8: secondary https://www.systemdesign.academy/explained/qwen-3-8 ; https://openrouter.ai/qwen/qwen3.8-27b
- Qwen3.5-27B: https://huggingface.co/Qwen/Qwen3.5-27B ; Qwen-Scope: https://huggingface.co/Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_50 , https://arxiv.org/abs/2605.11887
- Gemma: https://gemma.ai/models/releases/ ; https://gemma.ai/models/gemma-4/model-card/ ; Gemma Scope 2: https://www.lesswrong.com/posts/YQro5LyYjDzZrBCdb/announcing-gemma-scope-2
- Olmo: https://huggingface.co/allenai/Olmo-3-1025-7B (+ /api/models/.../refs) ; https://huggingface.co/allenai/OLMo-Hybrid-7B ; https://allenai.org/newsletters/2026-03-newsletter
- Llama Scope: https://huggingface.co/fnlp/Llama-Scope
- circuit-tracer: https://github.com/safety-research/circuit-tracer ; PyPI JSON
- TransformerLens: https://github.com/TransformerLensOrg/TransformerLens and /releases ; PyPI JSON
- nnsight: https://nnsight.net/ ; NDIF: https://ndif.us/
- SAELens: https://decoderesearch.github.io/SAELens/latest/pretrained_saes/ ; https://github.com/decoderesearch/SAELens
- Neuronpedia: https://www.neuronpedia.org/available-resources
- Goodfire SDK: https://github.com/goodfire-ai/goodfire-sdk
- ICA Lens: https://github.com/liusida/ica-lens-paper ; https://arxiv.org/abs/2606.11722
