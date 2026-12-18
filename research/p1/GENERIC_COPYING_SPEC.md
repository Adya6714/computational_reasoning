# Generic copying control — prospective specification

Status: **PROSPECTIVE** · Budget ceiling **₹40** · Do **not** start GPU from this doc.

## Scientific question

Do the Qwen G1/G1b **seven selected attention heads** that mediate LIVE→DEAD assigned-value
retrieval also mediate **generic non-code value copying / key–value retrieval**?

A nonsignificant generic-copying result does **not** by itself prove execution-specific
computation.

## Recovered heads (frozen in `rc/exp/phase1/common.py`)

Six-head G1 set `G1_FETCH_HEADS`:

| # | (layer, head) |
|---:|---|
| 1 | (23, 5) |
| 2 | (23, 4) |
| 3 | (23, 30) |
| 4 | (21, 11) |
| 5 | (24, 29) |
| 6 | (24, 1) |

Seven-head G1b set = six + `G1_EXTRA_HEAD` **(24, 31)**.

Provenance: Qwen3-4B exec_status fetch-head ranking used by G1/G1b ablation; historical
analysis reports six-head answer attenuation 1.490 vs 0.346 random (HANDOFF). Ranking
source is the Phase-1 G1 selection path (not refit here).

## Benchmark (non-code)

Independent synthetic items (no Python programs):

1. **Direct copying** — prompt contains a marked integer; answer must copy it.
2. **Key–value retrieval** — small dict; query one key.
3. **Distractor-matched retrieval** — multiple keys; matched length/format distractors.
4. **Position / token-length controls** — vary answer position and digit length.
5. **Clean** — no intervention.
6. **Sham** — intervention at wrong positions / zero effect expected.
7. **Matched random head sets** — same cardinality, layer-matched where possible.
8. **Exec-status comparison** — reuse existing LIVE/DEAD units only as a secondary arm
   if snapshot/hooks already loaded (do not enlarge budget for this).

## Intervention semantics

Reuse G1b `heads_knockout` / freeze-z semantics on the selected seven heads vs matched
random sets. Primary metrics:

- Teacher-forced **correct-answer margin** (log-odds correct vs foil)
- Generated **exact accuracy** where affordable (short decode)

Report degradation of selected vs random (paired family/item bootstrap).

## Success / failure (pre-registered for this arm)

- **Generic mediation supported:** selected-head knockout reduces correct margin by more
  than matched random, with 95% CI for (selected − random) excluding 0 on the primary
  non-code pool.
- **Null / inconclusive:** CI includes 0 — report null; **do not** claim execution
  specificity from the null alone.
- **Abort:** snapshot missing, hook failure, budget breach.

## Compute (estimate; no download in this prep)

| Item | Value |
|---|---|
| Model | Qwen3-4B (same pin as G1/G1b) |
| Items | ~120 non-code + optional ≤80 exec-status |
| Interventions | clean + selected + ≥10 random sets + sham |
| Forwards (order) | ~3k–8k |
| VRAM | ~8–12 GB (4B) |
| Runtime | ~15–35 min A100 |
| Budget ceiling | **₹40** |

## Launch (do not execute until PI starts GPU)

```bash
cd /Users/adya/Projects/cr-phase1
export PINNED_IMPL_COMMIT=<commit-with-this-spec>
# ./scripts/launch_generic_copying_jarvis.sh start-and-watch   # scaffolding
uv run python -m rc.exp.phase1.generic_copying_cli --help
```

Outputs: `store/runs/generic_copying/` (remote `/tmp/...`); never write into P1 Panel A/B dirs.
