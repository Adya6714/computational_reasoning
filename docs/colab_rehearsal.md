# Colab dress rehearsal (Qwen3-0.6B)

Runs `scripts/rehearse_local.sh` on a free Colab T4 (or local CUDA/MPS/CPU). Same family,
tokenizer and chat template as Qwen3-4B. Stops at the first failed stage and prints a checklist.

## Environment knobs

| Variable | Effect |
| --- | --- |
| `REHEARSE_DEVICE` | Force `cuda`, `mps` or `cpu`. If unset: cuda if available, else mps, else cpu. |
| `REHEARSE_ONLINE=1` | Drop `--offline` and set `local_files_only: false` so weights download on first use. |
| `REHEARSE_OUT` | Output directory (default `runs/rehearsal/<timestamp>/`). |
| `REHEARSE_TS` | Timestamp segment of the default output path. |

On **cuda**, dtype is **bfloat16** when `torch.cuda.is_bf16_supported()` (A100+), else
**float16** (Colab T4). On mps/cpu it is float32. Both device and dtype are written into
`manifest.json` and the resolved model YAML.

## Colab cells

Runtime → Change runtime type → **T4 GPU**. Then run these cells in order.

### Cell 1 — clone and install

```python
# Cell 1: clone repo and install (CPU/GPU env from Colab)
import os
os.chdir("/content")
!git clone --branch rc-v1.1 --depth 1 https://github.com/Adya6714/computational_reasoning.git
%cd computational_reasoning
!curl -LsSf https://astral.sh/uv/install.sh | sh
import os
os.environ["PATH"] = os.path.expanduser("~/.local/bin") + os.pathsep + os.environ.get("PATH", "")
!uv sync
```

### Cell 2 — online CUDA rehearsal

```python
# Cell 2: Colab T4 — download weights, float16, write checklist under runs/rehearsal/
import os
os.environ["REHEARSE_DEVICE"] = "cuda"
os.environ["REHEARSE_ONLINE"] = "1"
!bash scripts/rehearse_local.sh
```

### Cell 3 — read the checklist

```python
# Cell 3: print the latest rehearsal checklist and manifest
from pathlib import Path
root = Path("runs/rehearsal")
runs = sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
assert runs, "no runs/rehearsal/<ts> yet — Cell 2 did not finish"
out = runs[-1]
print("OUT =", out)
print((out / "checklist.tsv").read_text(encoding="utf-8") if (out / "checklist.tsv").is_file() else "(no checklist.tsv)")
print("--- manifest ---")
print((out / "manifest.json").read_text(encoding="utf-8"))
# Tail of the first failed stage log, if any
failed = [ln.split("\t")[0] for ln in (out / "checklist.tsv").read_text().splitlines() if "\tFAILED\t" in ln]
if failed:
    log = out / "logs" / f"{failed[0]}.log"
    print(f"--- failed stage {failed[0]} (tail) ---")
    print("\n".join(log.read_text(encoding="utf-8").splitlines()[-40:]) if log.is_file() else "(missing log)")
```

### Optional — CPU-only smoke (no GPU runtime)

```python
# Optional: force CPU float32 with online weight download
import os
os.environ["REHEARSE_DEVICE"] = "cpu"
os.environ["REHEARSE_ONLINE"] = "1"
!bash scripts/rehearse_local.sh
```

## How to read the checklist

The script always ends with a block:

```text
======== REHEARSAL CHECKLIST (runs/rehearsal/<ts>) ========
device: cuda
dtype: float16
online: 1 (1 drops --offline)
...
  [OK] prep_e0_items  wall_s=12  files=.../logs/prep_e0_items.log
  [OK] e0  wall_s=...
  [FAILED] e4_full_bind  wall_s=...  files=.../logs/e4_full_bind.log
STOPPED at first failure: e4_full_bind
======== END CHECKLIST ========
```

- **device / dtype / online** — confirm Colab picked `cuda` + `float16` and downloads were allowed.
- **`[OK]` / `[FAILED]` rows** — one per stage; the first `FAILED` stops the pipeline.
- **parse success rate** — must be > 0.90 (format-failure < 10%).
- **logs** — `runs/rehearsal/<ts>/logs/<stage>.log` has the full traceback for a failed stage.
- **manifest.json** — same device/dtype/online fields, plus host and start time.

Local (non-Colab) default keeps `--offline` so a missing HF cache fails fast instead of downloading.

## Related

- `make rehearse` → `bash scripts/rehearse_local.sh`
- Campaign E4 grid (Qwen3-4B spend): `configs/campaigns/e4_qwen.yaml` (33 runs; method-1 gain = BIND − NEUTRAL within arm and seed).
