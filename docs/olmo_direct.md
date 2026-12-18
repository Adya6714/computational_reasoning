# Olmo-3-7B-Think for immediate answering (P1b)

Status: proposed. Documents how the three public Think checkpoints treat
thinking in their chat templates, and how `rc.run.prompts` P1b closes the
forced think block so free generation and rival scoring share one sequence.

## Checkpoints

| Config | HF id | Stage | Tokenizer revision (pinned) |
| --- | --- | --- | --- |
| `olmo3-7b-think-sft` | `allenai/Olmo-3-7B-Think-SFT` | SFT | `6ff857587e040d6d523a3d5f3a56e918f5401d66` |
| `olmo3-7b-think-dpo` | `allenai/Olmo-3-7B-Think-DPO` | DPO | `7b18bf927b430ff06376fdfa5610eb3b1b6a5c38` |
| `olmo3-7b-think` | `allenai/Olmo-3-7B-Think` | RLVR | `d97e442d7cc678210054dbcc9b440894d62c89a4` |

Weight `revision` stays `RESOLVE_AT_GPU` until the first GPU load pins it.

## How thinking is triggered

Inspected with tokenizer-only loads (`local_files_only=True`), December 2026.

Every stage's Jinja chat template ends the generation prompt with:

```text
<|im_start|>assistant
<think>
```

The template does **not** honour `enable_thinking=False` (or omit the flag):
`apply_chat_template(..., add_generation_prompt=True)` always opens an empty
`<think>` block. There is no alternate generation-prompt branch that skips it.

So "disable thinking" for immediate answering is not a tokenizer flag; it is a
**prefill**: close the opened think block, then write the answer cue.

## P1b prefill for Olmo

`rc.run.prompts.render(..., prompt_id="P1b")` detects an unclosed trailing
`<think>` (with optional whitespace) and appends:

```text
</think>
Answer: 
```

For Qwen / other templates that do not force a think opener, P1b still appends
only `Answer: ` as before.

Generation, teacher-forced rival scoring, and `pos_pre_answer` all use this
same prefilled string; `pos_pre_answer` is the last prefill token.

## Digit tokenization

Olmo uses GPT-2 BPE. Whole integers are usually **one** token (`40`, `75`,
`100`, `225` each encode as a single id). This differs from Qwen3 (one token
per digit). Rival scoring already tokenises `str(value)` as a whole string via
`rc.run.score.rival_ids`, so multi-digit single tokens are handled without a
per-digit split. Alignment probes on same-width integers remain valid because
each 2-digit value costs one token on both sides.

## E0 campaigns

Olmo E0 configs under `configs/campaigns/e0_olmo_*.yaml` use `prompt_id: P1b`,
`gen_config: configs/gen/tier1_short.yaml`, and `requires_freeze: G0-v2`.
