# Negative-dose status steering — prospective specification

Status: **PROSPECTIVE** · Budget ceiling **₹40** · Do **not** start GPU from this doc.

## Scientific question

Does **negative-dose** steering along the existing G2/G2n1 **status direction**
(LIVE−DEAD difference-of-means at assign sites) **reduce DEAD assigned-following**
(or improve DEAD baseline preference) **without** being explained by generic
copy-suppression / global degradation, while preserving LIVE?

## Recovered G2 semantics (from `rc/exp/phase1/g2.py`)

| Item | Value |
|---|---|
| Direction | `fit_status_direction` = DoM(LIVE acts, DEAD acts) at assign |
| Layers | STEER_LAYERS (fit/eval family-disjoint via `g2_split`) |
| Alphas (positive) | `DEFAULT_ALPHAS = (0.0, 0.5, 1.0, 2.0, 4.0)` |
| Controls | Norm-matched random directions; alpha=0 bit-identity sanity |
| Sites | Assign (and note arms in G2 plan) |
| Split | Discovery fit on held-in families; eval on held-out families |

G2n1 adds context-vs-prior and copy-suppression labelled controls
(`g2_n1_controls.py`) on the same family-disjoint split.

## Negative-dose design (confirmatory arm)

**Fixed before execution** (do not pick layer/dose on confirmatory data):

1. Use the **same held-out eval families** as the frozen G2/G2n1 split artifacts
   when available; otherwise a fresh family-disjoint eval set.
2. Layers: the **pre-registered G2 steer layer set** (not cherry-picked).
3. Doses: `α ∈ {0.0, −0.5, −1.0, −2.0, −4.0}` plus existing positive
   `{+0.5,+1.0,+2.0,+4.0}` for comparison on the **same** items.
4. Arms: status direction · matched random · (optional) copy-suppression control
   direction from G2n1 if already fitted — not newly selected on eval.
5. Metrics:
   - DEAD: assigned log-odds margin and generated exact assigned/correct rates
   - LIVE: assigned margin / exact accuracy (preservation)
   - Side effects: note-follow / unrelated token degradation proxies already in G2
6. **Success requires** DEAD improvement under negative status dose that
   **exceeds** matched random **and** is **not** explained by the copy-suppression
   control (if run): i.e. status-specific benefit, not generic copy kill.

## Success / failure

- **Support:** On held-out DEAD, negative status α* (pre-chosen grid, not max-picked
  post hoc — report full grid) improves baseline preference vs α=0 with CI excluding 0,
  LIVE preservation within pre-set tolerance, and excess over random / copy-suppression.
- **Null:** No status-specific DEAD benefit after controls.
- **Abort:** Leakage into discovery families, alpha=0 non-identity, budget breach.

## Compute estimate

| Item | Value |
|---|---|
| Model | Qwen3-4B (G2 stack) |
| Forwards | ~2k–6k (eval units × layers × |α| × arms) |
| VRAM | ~8–12 GB |
| Runtime | ~20–40 min A100 |
| Budget | **₹40** |

## Launch (do not execute)

```bash
cd /Users/adya/Projects/cr-phase1
export PINNED_IMPL_COMMIT=<commit>
# ./scripts/launch_negative_steer_jarvis.sh start-and-watch
uv run python -m rc.exp.phase1.negative_steer_cli --help
```
