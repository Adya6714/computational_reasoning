# store/

Local data store. Only this README is tracked; every subfolder is gitignored and lives off-repo or on the run machine.

| Folder | Contents |
|---|---|
| `store/dev/` | Development items, free to inspect |
| `store/train/` | Training items |
| `store/test_sealed/` | Sealed test items. Opened only through `rc.analysis.sealed` after a PI entry in `prereg/ledger.jsonl` |
| `store/test_sealed_reserve/` | Reserve sealed test items, for a replication after the first unsealing |
| `store/runs/` | Run outputs, one folder per run, each with its `manifest.json` |
| `store/logs/` | Logs |

Large files (`*.parquet`, `*.npy.zst`, `*.safetensors`) are never committed.
