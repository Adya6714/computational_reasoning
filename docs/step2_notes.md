# Step 2 implementation notes (oracle, rivals, distinctness, alignment, splits)

What was built follows runbook S2.1 to S2.6 and S2.9. This page lists where it goes beyond the text, because the runbook leaves a choice open or the text cannot be followed literally. Nothing here changes a threshold or a preregistered number.

## Modules

| Module | Role |
| --- | --- |
| `rc/gen/oracle.py` | `run(program) -> Trace` in a fresh subprocess; `Oracle` keeps one worker for batches. 2 s alarm, audit hook blocks sockets, subprocesses and writes. `settrace` rows `item_id, step, line, name, path, value`, plus source line and update target. |
| `rc/gen/rivals.py` | Rival edits as programs, run by the oracle under all six operators (`compute_rivals`). |
| `rc/gen/distinct.py` | Collision and signature rules. |
| `rc/gen/align.py` | Pinned Qwen3-4B tokenizer, per-line token counts, probe positions. |
| `rc/gen/triads.py` | Triad builder, up to 50 draws, rejection log and per-template rates. |
| `rc/gen/splits.py`, `rc/gen/names.py` | Family hash, value partitions, leakage audit, split-aware writing. |
| `rc/gen/items.py`, `rc gen items` | Writes `items.jsonl.zst`, `triads.jsonl.zst`, `rejections.jsonl`, `rejection_rates.json`, `traces.parquet`, `manifest.json`. |

## Decisions the runbook leaves open

1. **Family.** `template_id + structural factors + name slot`. The structural factors include the skeleton variant (it follows from the distractor parity). The runbook's "template + variant + name pool" gives only 7 x 2 x 8 = 112 families, fewer than the 140 S2.7 asks for. The finer family still is the unit of the split and of the hash. The name pool is not in the family id: the split comes from the hash and the pool follows from the split.
2. **Name slots.** Each pool is 8 groups of 3 names (consecutive rows in `configs/gen/names.yaml`). A family fixes one group; items draw the key order inside it.
3. **Names rebuilt for the tokenizer.** The old pools failed alignment: names like `lisa` and `ines` take different numbers of Qwen3 tokens in the same context. Every group now holds three names with identical token counts in 27 contexts the templates use. The pools are still disjoint, 24 names each, four letters.
4. **Value hashes.** A (start, inc) pair belongs to one split through `sha256("values:s:k") mod 100` with the same bounds as families. Recipients and donors only draw pairs from their split's partition.
5. **Digit counts.** Starts and increments are two digits. For `written` cells every written value is at most 99 (`start + inc`, and the recipient's target value plus its increment). In R3 the active element is `M * (inc + Q) + R` with a per-shape offset Q so it always has three digits, and the update amount is `e // M - Q`.
6. **Donors.** No donor start or increment equals the recipient's (otherwise instruction, binding and alias_as_copy coincide for trivial reasons).
7. **Operators.** All six operators are run for every triad (`Triad.rivals[operator][rival][donor]`). An operator is *usable* when distinctness and signatures hold. A triad needs a usable operator from its split's pool (held-out for dev and test, training for train) and is rendered with one of them, chosen at random. On `v - c` the `donor_copy` rival equals `value` by definition, so train triads are always rendered with `v + c`.
8. **Stale notes.** Triads use only `stale_wrong`. A `stale_correct` note equals the recipient's true value, so `stale_note` would equal `none` under every operator.
9. **donor_copy** is the donor under the training operator `v - c`. **wrong_key** reads the recipient's updated record in the recipient; **wrong_key_donor** reads that record's key in the donor. **alias_as_copy, decoy_applied, call_skipped, condition_ignored** are edits to the donor program. For copy cells `alias_as_copy` drops the write-back (the update is lost).
10. **Exempt pair and inert rivals.** `alias_as_copy` and `call_skipped` both mean "the donor's update is lost" and always agree, so their equality is not a collision. A conditional rival (`decoy_applied`, `call_skipped`, `condition_ignored`) that predicts the donor's own value for all three donors describes a mistake that cannot happen in that program (for example ignoring a condition around a `written` assignment) and is left out of the comparison.
11. **Sampling screen.** Before any oracle pass the builder redraws numbers whose linear rivals obviously coincide (`rivals.screen_values`). It costs microseconds, executes nothing and is not a logged rejection; its redraws are counted separately. The oracle stays the authority for every stored prediction and for every rejection. Without the screen, collisions among 12 rivals over a range of about 100 values reject 60 to 90 percent of draws.
12. **Sealed output.** Test files are written through `rc.analysis.sealed.write_sealed` (the guard test forbids naming the sealed folder elsewhere). It refuses to overwrite and appends a `sealed_write` line with the sha256 to `prereg/ledger.jsonl`. The test split's rejection log and traces are sealed too.
13. **Tokenizer pin.** `tokenizer_revision` in `configs/models/qwen3-4b.yaml` is set to `1cfa9a7208912126459214e8b04321603b3df60c`; the model `revision` stays `RESOLVE_AT_STEP_6`. The prompt is `rc.run.prompts` P1 (the frozen prompt file is still a placeholder).

## Not done

S2.7 (pool generation, `rc gen pool`, `rc gen triads`) and S2.8 (frontier check). Tier 2 (PR #12) has its own increment range; its R3 packing offsets and written-value bounds need the same treatment when it merges.
