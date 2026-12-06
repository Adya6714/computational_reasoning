# DOC FIXES PROPOSED (nothing edited in docs/00-10 or pilot/legacy)
1. `docs/Implementation_Checklist.md` is referenced by the run prompt but absent. Old versions: `checklist.md` and `RC_Research_Programme_Master_Checklist_and_Handoff.md` (deleted in d1e58e4, recoverable at 0eaf3f6). Restore or point docs to the right file.
2. docs/04 §2 lists `rc/agent/`, `rc/train/`, `rc/model/load.py|score.py`, `rc/data/variants.py`; the committed skeleton (README) has `rc/render/variants.py`, `rc/score/*`, no agent/train. Swarm added `rc/train/`, `rc/tasks/`, `rc/model/load.py`.
3. docs/05 S0 refers to Qwen3.5-0.8B/2B; run prompt/D13 use Qwen3-4B. Align.
4. docs/03 E2A says the donor should require a *different downstream action* than the recipient; under rule R1 alone (follow/check) only REL vs IRR exist, so this control reduces to REL vs IRR. Needs a PI-approved second rule.
5. docs/03 'GDN state' site rows apply only to hybrid Qwen3.5; not to Pythia/Qwen3-4B.
6. docs/01 §5 variant list (REL_FLIP/SUPPORT) needs a new rule+action; PENDING-PI.
