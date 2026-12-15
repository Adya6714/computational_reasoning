# S1 Production Scientific Specification (PROPOSED — awaiting approval)

Status: **PROPOSED**. Not preregistration-frozen. Do not inspect Val-C outcomes until freeze.

## Primary question

When a model produces the **wrong** computational answer, is the **correct execution state** nevertheless decodable at the downstream use site?

Distinguish **state decoding** (recovering the oracle execution value from activations at `use`) from **candidate retrieval** (recovering a literal that appeared in the program).

## Sources (explicit)

| Source | Use | Pooling |
|--------|-----|---------|
| `historical` | Retrospective discovery population labels | Never pool with panels for inference |
| `panel_a` | Retrospective panel trajectories | Preserve panel identity + family IDs |
| `panel_b` | Retrospective panel trajectories | Preserve panel identity + family IDs |
| `counterfactual` | Primary LIVE/DEAD representation design | Family-disjoint discovery/eval |
| `val_c` | Prospective validation only | Spec + feasibility only until freeze |

### Trajectory inventory (locked counts)

| Source | true recurrence | new error | durable recovery | stable correct |
|--------|----------------:|----------:|-----------------:|---------------:|
| Historical | 31 | 6 | 3 | 57 |
| Panel A | 73 | 25 | 31 | 183 |
| Panel B | 80 | 17 | 26 | 138 |

## Exact definitions (1–10)

### 1. Probe target and output space

- **Target:** oracle execution value at consumer expression (integer in a closed rival set).
- **Output space:** discrete multiclass over `{original, assigned, distractor, …}` rivals present in the item; never open-vocab free text for the primary metric.
- **Site:** primary `use` (consumer expression token span). Secondary audit sites: `assign_compete`, `guard`, `assign_orig`. Answer / generated-answer tokens **forbidden** for state claims.

### 2. Training and evaluation distribution

- **Discovery:** family-disjoint hash split; layer/site selection allowed once.
- **Evaluation:** held-out families only; frozen (layer, site); held-out value combinations.
- **Incorrect-output subset:** primary claim conditioned on model answer ≠ oracle (when generations are available); report correct-output subset separately as exploratory.

### 3. Primary metric

Family-grouped OOF accuracy for oracle value at frozen `(layer, use)` on incorrect-output evaluation items, minus the max of:

- lexical bag-of-token / lexical+position combined baseline
- positional baseline
- simple symbolic/structural baseline
- label-permutation null

### 4. Paired counterfactual consistency

For matched LIVE/DEAD pairs sharing candidate values with independently manipulated oracle:

`consistency = P(decode(LIVE)=oracle_LIVE ∧ decode(DEAD)=oracle_DEAD)` on held-out pairs.

Report separately from unpaired accuracy.

### 5. Primary null hypothesis

H0: after subtracting the best control baseline, family-clustered decode accuracy on incorrect-output eval equals chance (permutation null), i.e. no recoverable execution state beyond lexical/positional/symbolic cues.

### 6. Family-clustered uncertainty

Cluster-bootstrap or family-grouped CV standard errors; never treat items within a family as independent for primary CIs.

### 7. Success / failure criteria (PROPOSED)

- **Success:** primary gap vs best baseline ≥ prespecified δ on eval incorrect-output subset with family-clustered lower CI > 0; paired consistency above permutation null.
- **Failure:** gap ≤ 0 after controls, or only answer-token / lexical decode succeeds.
- **Disqualify run:** missing revision, family_id, site metadata, fingerprint mismatch, answer-token site used for primary, or eval used for layer selection.

### 8. Multiple layers and sites

Instrument all discovery candidates (every 2nd layer × primary sites) in one-pass capture. Select ≤1 `(layer, site)` on discovery; freeze before eval. No re-tuning.

### 9. Minimum usable group and family counts

- Discovery: ≥8 families and ≥24 items with both LIVE and DEAD coverage.
- Evaluation: ≥6 families and ≥16 items; incorrect-output subset ≥12 when generations exist.
- Per trajectory contrast cell (retrospective): ≥10 items or mark underpowered.

### 10. Leakage checks and disqualification

- Answer / generated-answer positions in state decode → disqualify.
- Eval family appearing in discovery selection → disqualify.
- Manifest fingerprint mismatch → refuse run.
- Empty/missing items or silent mock → refuse run.
- Value combination overlap between discovery selection and eval primary claim → disqualify for that claim.

## Representation evaluation checklist

- LIVE/DEAD counterbalanced matched pairs
- Same candidate values across paired counterfactuals; oracle independently manipulated
- Downstream consumers (`+3`, `*2`, …)
- Family-disjoint evaluation
- Prespecified or discovery-selected layer; no generated-answer access for state claims
- No evaluation-driven site/layer tuning
- Lexical, positional, permutation controls + combined lexical+position + symbolic/structural baselines
- Held-out value combinations; incorrect-output subsets reported separately

## Retrospective vs prospective

- **Retrospective discovery population:** historical + panel trajectory labels for sampling / contrasts (never confirmatory for new mechanistic claims).
- **Prospective validation:** Val-C only, after specification freeze; outcomes sealed until approval.

## Val-C (PROPOSED — do not generate or inspect outcomes)

| Item | Proposal |
|------|----------|
| Size | ~120–200 family-disjoint items; ≥40 matched LIVE/DEAD pairs |
| Feasibility | Fits S1 ₹250 ceiling residual after pilot if reuse S1 activation stack |
| Precision | SE ≈ √(p(1−p)/n_eff) with n_eff ≈ n_families for clustered accuracy; target n_families≥30 for ±0.09 at p=0.7 |
| Sealing | Immutable SHA256 manifest before any model run; lock predictions first |

## Pilot (engineering only — no scientific inference)

- 8–16 matched CF pairs; all four pinned checkpoints where available
- Full layer/site instrumentation; one-pass capture; end-to-end probe plumbing
- Ceiling ₹40 within S1 ₹250
- Measure: forward timing, load/release, peak VRAM/RAM, disk bytes/example, transfer time

## Pins

See `rc.exp.phase2.checkpoints.CHECKPOINT_PINS` (SFT/DPO/RLVR-0825/final). Offline only; one checkpoint loaded at a time.
