# S1 — Computational state representation (PROPOSED)

Status: **PROPOSED**. Budget ceiling ₹350. No freeze. No GPU started.

## Question

At audited program sites, what computational state is linearly / nonlinearly
decodable from Olmo Think residuals across SFT → DPO → RLVR-0825 → final, and
how does decodability relate to generated behavioural trajectory groups?

## Checkpoints

Exact pins from `configs/models/` and `rc.exp.phase1.p1_backend.CHECKPOINT_SPEC`
plus campaign RLVR intermediate:

| Key | Model yaml | Revision |
|---|---|---|
| SFT | olmo3-7b-think-sft | 6ff857587e040d6d523a3d5f3a56e918f5401d66 |
| DPO | olmo3-7b-think-dpo | 7b18bf927b430ff06376fdfa5610eb3b1b6a5c38 |
| RLVR | olmo3-7b-think-rlvr-step_0825 | ebeabbcaab2b4a49ef13a60dd354bb6b0725bd28 |
| final | olmo3-7b-think | d97e442d7cc678210054dbcc9b440894d62c89a4 |

## Behavioural trajectory groups

Construct from **exact generated outcomes** with full multiclass labels
(`assigned` / `correct` / `other` / `invalid`) before collapsing:

1. Persistent assigned error
2. Temporary correction then relapse
3. Stable recovery
4. Stable correctness
5. Other/error (where available)

Retrospective sources: historical 320 + Panel A/B archives.
**Do not** treat Panel A/B as fresh confirmation for new probe hypotheses.
New mechanistic predictions require Val-C (family-disjoint) when feasible.

## Extraction sites (audited spans → tokenizer offsets)

Fail explicitly on ambiguous alignments. Never guess answer position.

| Site key | Semantics |
|---|---|
| `assign_orig` | Initial relevant value assignment |
| `guard` | Guard / execution condition |
| `assign_compete` | Competing assignment |
| `use` | Downstream variable use |
| `answer` | Answer position (`pos_pre_answer` only when uniquely determined) |

Capture all required layers in **one forward per example** where possible via
`rc.run.hooks` / compact Phase-2 activation cache.

## Decode targets

- Original value
- Most recent assigned value
- Oracle execution value
- Execution status (LIVE/DEAD / guard truth)
- Variable identity

## Analyses (primary vs exploratory)

**Primary**

- Linear probes with family-grouped CV
- Label-permutation controls
- Lexical / positional baselines (block trivial lexical decoding claims)
- Held-out templates and value combinations
- Probe selectivity and uncertainty
- Correct-state decodability conditional on incorrect generated outputs

**Exploratory**

- Capacity-controlled nonlinear probes
- Cross-checkpoint probe transfer
- Counterfactual items with independently varied candidate values and execution
  status (prefer downstream arithmetic consumers, e.g. `x+3`)

## Storage policy

Estimate before full capture. Prefer residual-only at selected layers/sites on
remote `/tmp` or verified persistent volume. Avoid downloading multi-GB
activations to the Mac. Cache entries carry content hashes, revision metadata,
layer/site metadata, and resume support.

## Endpoints

Prespecified primary estimand: see `rc/exp/phase2/s1_endpoints.py`
(`S1_primary_exec_state_decode`). Decoding original assignment on DEAD alone
is **insufficient**. Require LIVE/DEAD counterfactual pairs, downstream
consumers (`x+3`, `x*2`), and controls for lexical/position/template/leakage.
Never use generated answer tokens for state claims.

| Endpoint | Type |
|---|---|
| Family-CV oracle-at-`use` decode − max(lexical, positional, perm null) on CF pairs | Primary |
| Incorrect-output × correct-state decode | Primary |
| Frozen discovery (layer, site) transferred to eval families | Primary procedure |
| Nonlinear capacity sweep | Exploratory |
| Cross-checkpoint transfer | Exploratory |

## Reuse

`rc.run.cache`, `rc.run.hooks`, `rc.exp.e1_probes` (grouped CV, baselines),
`rc.exp.e2_interchange.program_positions`, `rc.exp.phase1.tokenizer_align`,
`rc.exp.phase1.tiny`, `rc.analysis.p1.classify`.

## Falsification

- Probe accuracy indistinguishable from lexical/positional baselines or
  permutation null → do not claim computational-state representation.
- Ambiguous span alignment rate above tolerance → halt extraction; fix spans.
