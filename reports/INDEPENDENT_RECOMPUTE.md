# Independent recomputation (E4, 70m, 10 deterministic units)

Split overlap: discovery skins ['alert', 'cache', 'config', 'feed', 'locale', 'mail', 'permission', 'thumb']; confirm skins ['deploy', 'export', 'sched', 'tenant']; skin overlap = []. Entity-ID pools: train 24, test 16; id overlap = [].

Held-out items: 144.

| unit | my acc | stored acc | my S | stored S | max abs diff in acc/S |
|---|---|---|---|---|---|
| s1_BIND | 0.979 | 0.979 | 20.10 | 20.10 | 1.3e-05 |
| s1_SHUF | 0.500 | 0.500 | 0.00 | 0.00 | 5e-05 |
| s2_BIND | 1.000 | 1.000 | 28.55 | 28.55 | 2.4e-05 |
| s2_SHUF | 0.597 | 0.597 | 0.37 | 0.37 | 1.3e-05 |
| s3_BIND | 0.521 | 0.521 | 0.33 | 0.33 | 1.8e-05 |
| s3_SHUF | 0.500 | 0.500 | 0.04 | 0.04 | 1.7e-05 |
| s4_BIND | 0.590 | 0.590 | 3.01 | 3.01 | 0.00011 |
| s4_SHUF | 0.799 | 0.799 | 4.72 | 4.72 | 3.5e-05 |
| s5_BIND | 0.646 | 0.646 | 9.30 | 9.30 | 3.4e-05 |
| s5_SHUF | 1.000 | 1.000 | 19.34 | 19.34 | 1.1e-05 |

Largest absolute disagreement across all units: 0.000115. (Differences of order 1e-4 in S are expected from padded-batch vs single-sequence float arithmetic.)
