# Operational audit — P1 launchers (Workstream F)

Date: 14 December 2026 · No GPU started.

## Scope

`launch_p1_{pilot,production,panel_b}_jarvis.sh`, remote runners, `p1_pilot.write_sums`,
production/panel_b CLIs.

## Findings

| # | Check | Status |
|---:|---|---|
| 1 | Instance ID after resume | OK — JSON + “ID changed” parse; persist to file |
| 2 | Production dataset hashes | OK — Panel A/B frozen main hashes enforced in runners |
| 3 | Predictor / prereg hashes | OK — deploy_and_verify content hashes |
| 4 | Offline snapshot validation | OK — preflight `local_files_only` / require_real |
| 5 | `/tmp` outputs | OK — JL_TMP / JL_OUT under `/tmp/p1_*` |
| 6 | Storage availability | OK — local free-disk check before download |
| 7 | Real backend only | OK — RC_P1_REQUIRE_REAL / --require-real |
| 8 | Atomic checkpoint resume | OK — JSONL merge by item_id |
| 9 | Persistent global deadline | OK — session clock before resume; reuse |
| 10 | Budget accounting | Partial — uses configured ₹/h; billing clock captured; not live Jarvis invoice scrape |
| 11 | Stage markers | OK — STATE/*; READY at end |
| 12 | Archive names / relative paths | OK — fixed sha256 filename bug earlier; Panel B separate names |
| 13 | Scientific checksums vs mutable STATE | **Fixed** — `write_sums` / archive rebuild exclude `STATE/` |
| 14 | Verified archive before pause | OK — multi-attempt verify; no pause on failure |
| 15 | Failure diagnostics | OK — diagnostic tar; preserve-failure |
| 16 | No duplicate GPU execution | OK — resume skips done items; watcher does not relaunch |

## Material fixes shipped (this closure)

1. Exclude `STATE/` from scientific SHA256SUMS (`p1_pilot.write_sums` + both production
   archive builders) — addresses Panel A `current_stage.txt` READY rewrite mismatch.
2. Panel B launcher verifies **main** hashes (not only pilot).

## Residual risks

- Panel A launcher still uploads/verifies pilot files for overlap checks but relies on
  git checkout for main artifacts — ensure `PINNED_IMPL_COMMIT` contains panel data.
- Budget uses fixed ₹84.24/h, not live invoice.
- Prior unit tests do not prove remote `jl` production compatibility; always run
  remote preflight before inference.
- Do not run Panel A and Panel B on the same instance/output dir concurrently.

## Panel B inheritance

`launch_p1_panel_b_jarvis.sh` copies the hardened Panel A fetch/pause pattern with
separate state dirs (`store/runs/p1_prod_b_jl`, `/tmp/p1_prod_b`).
