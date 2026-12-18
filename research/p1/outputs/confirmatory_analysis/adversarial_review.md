# Adversarial review — P1 Panel A confirmatory analysis

## Distributional differences (historical vs production)

- Historical eligible n=98 (from 320 DEAD); production eligible n=314 (from 1000 DEAD).
- Historical follower relapse 91.2% vs production 69.5%; nonfollower 9.4% vs 12.0%.
- Absolute risk difference attenuated (57.6pp vs 81.8pp) while direction preserved.
- Panel A uses a train-split namespace with a different name pool / value partition; preregistration
  explicitly does **not** claim identical distribution to the DEV historical cohort.
- SFT assignment-follow base rate among DPO-correct differs (historical 34/98≈34.7% vs production
  33.4%).

## Leakage risks remaining

- Structural skeleton overlap with historical d0–1 design is unavoidable by construction;
  independence is at family_id / name-pool / value-partition level (readiness audit).
- Locked predictions were generated before final scoring; no final columns appear in the lock file.
- Predictors were fit on the historical 98-item cohort only; production evaluation is prospective
  for those weights, but the *scientific question* was informed by the same lineage's retrospective analysis.
- STATE/current_stage.txt checksum mismatch is operational (marker rewritten to READY) and does not
  affect generation JSONL / margins / lock hashes, which verify.

## Selection on DPO correctness

- Primary cohort conditions on DPO generating the baseline. This selects items where DPO
  already prefers the correct value and may enrich for particular templates/margins.
- External validity is to "fragile DPO successes," not to all DEAD programs.
- Production yield (314/1000=31.4%) differs from historical (98/320=30.6%) only mildly.

## Parsing / eight-token limits

- All observed `n_tokens` equal 8; invalid DEAD generations in production: 0.
- Integer parse policy matches `classify_generation`; independent reclassification found
  0 mismatches.
- Short generations reduce free-form reasoning leakage into the scored token but cannot
  rule out that a longer decode would change answers.

## Is SFT history merely a difficulty proxy?

- Other-error cells remain informative but still limited; see robustness strata.
- Within DPO-margin quartiles, history-vs-rate Brier contrasts are reported under
  `history_within_structure` in `robustness_results.csv`.
- LIVE assigned rates remain ≈0.996, arguing against global
  competence collapse as the explanation for DEAD recurrence.
- Residual confounding by unmeasured difficulty is not ruled out; this analysis is predictive.

## Incremental practical value of the combined predictor

- Primary estimand asks whether M4 improves Brier over M3 (structure+margin).
- Separately, M1 (history alone) may still beat M4; if so, the combined model is not the
  best practical scorer even when M3−M4 is positive.
- A monitor that only needs SFT assignment-follow would be simpler than M4.

## Lineage replication vs cross-lineage generalisation

- This campaign replicates the checkpoint-history association **within** Olmo Think
  SFT→DPO→final under matched Panel A tasks.
- It does **not** establish generalisation to other post-training recipes, models, or
  prompt formats. Panel B (harder distractors) remains unevaluated here.

## Fatal / material limitations

1. **Not cross-lineage generalisation.** Same model family and training stack.
2. **Distribution shift vs historical DEV cohort** is acknowledged; magnitude attenuation
   may partly reflect that shift rather than effect instability alone.
3. **Predictive, not causal.** No claim that intervening on SFT history would change finals.
4. **Conditioning on DPO correctness** limits the estimand.
5. **Operational checksum mismatch** on STATE marker — material only if scientific hashes failed
   (they did not).
6. **Eight-token decode** may interact with answer formatting; zero invalids reduce but do not
   eliminate this concern.
