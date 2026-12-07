# Preregistration

This folder holds everything that must be fixed before data is looked at. Files here change only with PI approval, and every change is recorded in `ledger.jsonl`.

| File | Purpose |
|---|---|
| `gates.yaml` | Go or no-go gates checked by `rc gate` before freezes and compute spend |
| `thresholds.yaml` | Numeric thresholds used by the gates and the triad rule |
| `triad_rule.md` | The decision rule applied to matched item triads |
| `prompt.yaml` | The frozen prompt specification used by `rc.run.prompts` |
| `ledger.jsonl` | Append-only log of freezes, unsealing events and PI approvals, one JSON object per line |

Every run manifest records the sha256 of `ledger.jsonl`, so each result can be traced to the preregistration state it ran under.

All files except this README are placeholders. Step TBD will fill them in.
