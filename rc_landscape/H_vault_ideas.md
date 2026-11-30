# RvC / RR vault: inspiration only (no inherited claims)

Source: Project synced copies of github.com/Adya6714/reasoning-reliability (docs/, research-vault/) and RvC vault notes. Read 2026-11-19.

## Experimental ideas worth borrowing (as design patterns)
- Plan/execute split + controlled false-state injection (RvC Probe 2): you know exactly when an error enters. Strong pattern for RQ3 error-path studies.
- "Computed mode never writes the gold value" (RR Q1 UpdateLedger): rules out surface retrieval as the explanation for a decodable value. Pattern for represented-vs-computed tests.
- Competitor labels for wrong answers (stale / neighbour / prior): turns "wrong" into "which wrong", giving dose-response tests.
- Famous item vs structure-matched fresh twin, with number magnitude matched: makes exposure a measured variable rather than a confound.
- Generators with two independent exact solvers; leak checks; fake clients (always-gold, always-stale, echo) before any model run.
- Minimal pairs differing in one update (for patching).
- Pre-registered pass bars for mechanistic stages: probe +0.05 AUROC over question-only and text-only baselines; patching recovers >=50% of the pass/fail gap from <=3 layers; steering beyond 95th percentile of random-direction controls with dose response.
- Fix baselines: matched (same compute, no targeting), strong (generic "check your work", RL on pooled data), mismatch (fix for a different weakness).
- Fix-first pilot: if majority vote / code tool / verifier / written state fix almost everything, the mechanism story has little practical value.

## Pain-point evidence (from RR sweeps, Oct 2026; grades as stated there, many items unverified)
- Rank 1 loses context/state (grade A, 17 sources); rank 4 loops after failure; rank 5 misjudges done; rank 9 weak self-check (incorrect verification 66-94% of failed vs 14-50% of successful traces, per T13, unverified number).
- Gaps RR flagged: no fresh long-state benchmark; nothing scoring claim vs actual state; no loop-after-failure benchmark; no controlled thinking-budget test.

## Lessons (from RvC v1 audit, docs/v1_audit.md)
- Instruction drift across conditions created the headline effect (Gemini canonical .89 vs W3 with instruction .16). Rule: identical instruction text across conditions, code-applied rewrites only.
- Reversed Blocksworld items were easier (22/65): difficulty must be matched across conditions.
- n=1 per cell made per-problem claims impossible; 44 paired items gave ~21% power for a 10-pt drop.
- Log temperature, seed, provider, timestamp, finish reason; rule out truncation.
- Rewrite model must not be an evaluated model.

## Eval design rules (RR sweeps)
- Null agent (empty/echo/refuse) must score zero; attack validators with wrong solutions; ensure single valid outcome; check solvability and token limits (Illusion of Thinking critique); report pass^k; hold harness and format fixed; model-card sampler settings.

## NOT inherited
- RR's RQ1-6, root abilities, Q1 UpdateLedger question, model roster, pass marks as decisions; RvC numbers; RvC mechanistic CSVs.
