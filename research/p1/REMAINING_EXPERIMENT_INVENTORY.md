# Remaining experiment inventory — final closure (14 Dec 2026)

Deadline: 8 PM IST · Grants ≈ ₹423 · Both instances paused · **No GPU started by agents**.

| ID | Experiment | Status | Budget | GO? | Notes |
|---|---|---|---:|---|---|
| B | Panel B harder replication | **READY** (`531a0bb`+) | ₹150 | **YES** | Launch cmd in handoff; highest priority |
| A | Adversarial CPU (Panel A) | **DONE** | ₹0 | n/a | Primary SUPPORT unchanged; M1 beats M4 |
| C | Generic copying control | Spec + dry-run CLI | ₹40 | Conditional | Needs Qwen snapshot on host |
| D | Negative-dose steering | Spec + dry-run CLI | ₹40 | Conditional | Needs G2 stack/snapshots |
| E | Tülu 3 cross-lineage | **NO-GO today** | ₹140 | **NO** | Download + tokenizer + new protocol |
| F | Operational audit | **DONE** | ₹0 | n/a | STATE checksum fix shipped |

## Suggested spend order (if GPU time remains)

1. **Panel B** (₹150) — only confirmatory GPU arm ready.
2. Hold remainder; C/D only after B archive verified and if ≥₹80 left with buffer.
3. Do **not** attempt E today.

## Panel B launch (reference)

```bash
cd /Users/adya/Projects/cr-phase1
export PINNED_IMPL_COMMIT=<latest-rc-v1.1-sha>
export BUDGET_RUPEES=150
./scripts/launch_p1_panel_b_jarvis.sh start-and-watch
```
