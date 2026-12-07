# Preregistration

This folder holds everything that must be fixed before data is looked at. Files here change only with PI approval, and every change is recorded in `ledger.jsonl`.

| File | Purpose |
|---|---|
| `gates.yaml` | Go or no-go gates, rendered into `docs/gates/<gate>.md` by `rc.analysis.report.build` |
| `thresholds.yaml` | Numeric thresholds used by the gates and the triad rule |
| `triad_rule.md` | The decision rule applied to matched item triads by `rc.analysis.triad_rule` |
| `prompt.yaml` | The frozen prompt specification used by `rc.run.prompts` |
| `ledger.jsonl` | Append-only log of freezes, sealed-split accesses and PI approvals, one JSON object per line |

Every run manifest records the sha256 of `ledger.jsonl`, so each result can be traced to the preregistration state it ran under.

`gates.yaml`, `thresholds.yaml` and `triad_rule.md` are marked `status: proposed`. Their gates and numbers are still to be copied from the v1.1 design doc, so every threshold is null and no gates are listed. `prompt.yaml` is a placeholder.

## Freezing

```
rc gate freeze --name prereg-v1 --files prereg/gates.yaml prereg/thresholds.yaml prereg/triad_rule.md --signed-by PI
```

The command refuses if the working tree is dirty. It hashes every named file (a folder stands for every file inside it), appends a `freeze` line to `ledger.jsonl`, commits the ledger alone and creates the annotated tag `freeze-<name>`. It does not push. `ledger.jsonl` itself cannot be frozen.

## Ledger lines

| `event` | Written by | Fields |
|---|---|---|
| `freeze` | `rc gate freeze` | `name`, `signed_by`, `utc`, `commit` (HEAD when the files were hashed), `files` (path to sha256) |
| `sealed_access` | `rc.analysis.sealed.open_test` | `freeze`, `utc`, `commit`, `user`, `purpose`, `n_files` |

The sealed test split opens only through `rc.analysis.sealed.open_test(freeze_name)`: the freeze must be in the ledger, its tag must exist, every frozen file must still match its sha256, and every file in the sealed split must be covered by the freeze. Each access appends a `sealed_access` line, which leaves the working tree dirty until it is committed.
