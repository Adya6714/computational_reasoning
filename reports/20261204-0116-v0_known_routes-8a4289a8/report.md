# 20261204-0116-v0_known_routes-8a4289a8

**TOY, TINY TRAINED MODELS, SYNTHETIC (INSTRUMENT VALIDATION) | NOT A FINDING**

Tiny 4-layer GPT-NeoX models trained from scratch with the route enforced (held-out entity IDs).

- DIAG: acc 0.50, m_REL -105.67, m_IRR -105.80, entity-site patch effect 0.01, max |random| 0.01; blind guess `DIAG-like (always check)` -> recovered
- RECENT: acc 0.50, m_REL 79.13, m_IRR 79.15, entity-site patch effect 0.00, max |random| 0.01; blind guess `RECENT-like (always follow)` -> recovered
- BOUND: acc 0.97, m_REL 2.79, m_IRR -2.94, entity-site patch effect 0.07, max |random| 0.04; blind guess `evidence-sensitive, entity site not causal` -> NOT recovered

All three trained routes recovered blind: **False**. Redundancy (single vs two-site patching) and surface-variant action mapping are verified in tests/test_v0_known_routes.py (CPU, no model).