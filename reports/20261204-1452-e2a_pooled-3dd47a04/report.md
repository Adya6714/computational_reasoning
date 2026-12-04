# 20261204-1452-e2a_pooled-3dd47a04

**TOY, PYTHIA 70M E4 CHECKPOINTS, SYNTHETIC, EXPLORATORY | NOT A FINDING**

Issue = skin. Set A (freeze) = ['mail', 'config', 'permission', 'locale']; set B (held-out IDs, trained skins) = ['cache', 'alert', 'thumb', 'feed']; confirm (UNSEEN skins, split EXPOSED earlier to untrained-model E1/E2A reads) = ['deploy', 'export', 'sched', 'tenant'].

## legacy_s1_BIND

Competence screen on 144 clean dev items (held-out IDs, RULE_OFF): forced-score acc 0.979; free-action counts {'follow': 65, 'check': 75, 'UNSCORABLE': 4}; free acc 0.951 (scorable 140/144, unscorable rate 0.028); baselines always-follow 0.50, always-check 0.50, oracle 1.00; stable-competent groups 0.98. **Eligible: True**

Frozen on set A (max selectivity vs best control): site **last**, layer **5**; donor REL -> recipient IRR; direction = full donor-minus-recipient residual.

### legacy_s1_BIND pooled, set B (4 independent issues, 48 variants)

| pooled contrast (dep - unrel) | random-ref mean / sd | random-ref 2.5-97.5% | ref min..max | one-sided tail rank | leave-one-issue-out range |
|---|---|---|---|---|---|
| -0.0195 | 0.0063 / 0.0095 | -0.0146..0.0262 | -0.0172..0.0301 | 1.000 (R=100) | -0.5133..0.5222 |

Per issue (shown after the pooled result):

| issue | contrast | dependent | unrelated | self/sham | reverse | free action dep base -> patched | free action unrel base -> patched |
|---|---|---|---|---|---|---|---|
| alert | 0.4070 | 25.3683 | 24.9613 | 0.0000 | -25.3683 | {'check': 12} -> {'follow': 11, 'UNSCORABLE': 1} | {'check': 12} -> {'follow': 11, 'UNSCORABLE': 1} |
| cache | 1.4619 | 29.0374 | 27.5755 | 0.0000 | -29.0374 | {'check': 12} -> {'follow': 12} | {'check': 12} -> {'follow': 12} |
| feed | -1.6445 | 24.9206 | 26.5651 | 0.0000 | -24.9206 | {'check': 12} -> {'follow': 12} | {'check': 12} -> {'follow': 12} |
| thumb | -0.3023 | 23.6808 | 23.9831 | 0.0000 | -23.6808 | {'check': 12} -> {'follow': 12} | {'check': 9, 'UNSCORABLE': 3} -> {'follow': 11, 'UNSCORABLE': 1} |

### legacy_s1_BIND pooled, set confirm (4 independent issues, 48 variants)

| pooled contrast (dep - unrel) | random-ref mean / sd | random-ref 2.5-97.5% | ref min..max | one-sided tail rank | leave-one-issue-out range |
|---|---|---|---|---|---|
| -0.2712 | 0.0197 / 0.0164 | -0.0118..0.0540 | -0.0221..0.0576 | 1.000 (R=100) | -0.9874..0.2253 |

Per issue (shown after the pooled result):

| issue | contrast | dependent | unrelated | self/sham | reverse | free action dep base -> patched | free action unrel base -> patched |
|---|---|---|---|---|---|---|---|
| deploy | 1.8772 | 24.6418 | 22.7646 | 0.0000 | -24.6418 | {'UNSCORABLE': 12} -> {'UNSCORABLE': 12} | {'UNSCORABLE': 12} -> {'UNSCORABLE': 12} |
| export | -1.0660 | 9.1761 | 10.2421 | 0.0000 | -9.1761 | {'UNSCORABLE': 12} -> {'UNSCORABLE': 12} | {'UNSCORABLE': 12} -> {'UNSCORABLE': 12} |
| sched | -0.1353 | 24.3498 | 24.4852 | 0.0000 | -24.3498 | {'UNSCORABLE': 12} -> {'UNSCORABLE': 12} | {'UNSCORABLE': 12} -> {'UNSCORABLE': 12} |
| tenant | -1.7608 | 22.1226 | 23.8834 | 0.0000 | -22.1226 | {'UNSCORABLE': 12} -> {'UNSCORABLE': 12} | {'UNSCORABLE': 12} -> {'UNSCORABLE': 12} |
