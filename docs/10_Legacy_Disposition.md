# 10 · Legacy Experiment Disposition

The legacy designs (RQ1 E1 to E6, RQ2 V1 and E1 to E8, RQ3 X3-0 to X3-8, RQ4 E0 to E10) and their PI decision logs are retired from the working tree by this documentation set. They remain recoverable at commit `0062481`. Two pasted external reviews were synthesized into the consolidated portfolio: the programme-level critique motivated consolidation; the detailed experiment review supplied historical IDs and claims.

| Original IDs | Decision | New home |
|---|---|---|
| RQ1 E1 to E4 | Merge; localize only where it tests value, binding or source use | S1/E1, S2/E2A |
| RQ1 E5 | Drop sweep; keep targeted interference controls | E2A controls |
| RQ1 E6 | Redesign | S5/E5A |
| RQ2 V1 and RQ3 X3-0 | Merge into known-route validation gate | V0 |
| RQ2 E1 to E4 | Merge; keep operator timing where it discriminates hypotheses | S2/E2A, E2B |
| RQ2 E5 to E7 | Drop independent depth, composition and control campaigns | (composition kept only in E5B) |
| RQ2 E8 | Integrate into repository benchmark | docs/01 |
| RQ3 X3-1 to X3-5 | Merge into natural-event corpus | S3/E3A, E3B |
| RQ3 X3-6 to X3-7 | Drop standalone geometry and self-conditioning; keep relevant matched controls | E3 controls |
| RQ3 X3-8 | Replace checkpoint-only inference | S4/E4, S5 |
| RQ4 E0 | Keep as shared scoring infrastructure | rc/grading, rc/model/score.py |
| RQ4 E1 to E3, E6, E7, E9, E10 | Consolidate into one conditional lever and evaluation contract | S6/E6 |
| RQ4 E4, E5, E8 | Defer (restricted LoRA, auxiliary objectives, grafting) | docs/06 §5 |

## Files to delete from the working tree (PI action)

```
RC_Research_Programme.md
RC_Research_Programme_Master_Checklist_and_Handoff.md
RC_Research_Programme_Handoff_for_Claude.md
RC_Research_Direction_1_Implementation.md
Research_Programme_Current_Direction_2026-11-19.md
GT_Research_Pipeline.md
checklist.md
rc_landscape/
RQ1/
"RQ 2/"
RQ3/
RQ4/
```

Suggested commit: `docs: replace legacy RQ1-RQ4 designs with consolidated Research Master set (legacy at 0062481)`.

Keep `web/` (updated separately by the site prompt).
