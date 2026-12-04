# Fresh-checkout verification (2026-12-04, 1 thread)

Setup: `git clone --branch pythia-run` into an empty directory, new virtualenv (`--system-site-packages`, so torch/transformers are this container's installed versions; dependency resolution was NOT independently redone), `pip install -e . --no-deps`, `HF_HUB_OFFLINE=1`.

| check | result |
|---|---|
| light tests | 45 passed (code imported from the fresh copy) |
| S0 smoke (2 runs) | deterministic; hash `c9459d63134cfddecd21b48c8ab879ccfbf96cbd111ee8bce71bb91d50a38054` in both runs; run IDs `20261204-2005-smoke_fixtures-6e6cc736`, `-f787ce5a` |
| V0 known routes (`20261204-2005-v0_known_routes-2b4d47f2`) | 3/3 recovered: DIAG (acc 0.50, patch 0.088 vs max random 0.060), RECENT (acc 0.50, patch 0.003 vs 0.011), BOUND (acc 0.573, patch 4.744 vs max random 2.243) |

The V0 numbers equal the earlier in-place rerun (`20261204-0701-v0_known_routes-2b4d47f2`) to the printed precision. Both used 1 thread on this machine, so this shows code-and-data reproducibility, not hardware or thread-count independence (BOUND numbers are known to differ across thread counts; see DEVIATIONS).

Not covered by this fresh-checkout run: the E2A slice (the pooled E2A runs were produced in the working checkout; the E4 numbers were separately recomputed by `scripts/independent_recompute.py`, see `reports/INDEPENDENT_RECOMPUTE.md`), and unsupported-state/failure-path tests beyond the existing test suite.
