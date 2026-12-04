# 20261204-1822-e2a_pooled-e90985df

**TOY, PYTHIA 70M E4 CHECKPOINTS, SYNTHETIC, EXPLORATORY | NOT A FINDING**

Issue = skin. Set A (freeze) = ['mail', 'config', 'permission', 'locale']; set B (held-out IDs, trained skins) = ['cache', 'alert', 'thumb', 'feed']; confirm (UNSEEN skins, split EXPOSED earlier to untrained-model E1/E2A reads) = ['deploy', 'export', 'sched', 'tenant'].

## det_s5_SHUF

Competence screen on 144 clean dev items (held-out IDs, RULE_OFF): forced-score acc 1.000; free-action counts {'follow': 70, 'check': 72, 'UNSCORABLE': 2}; free acc 0.986 (scorable 142/144, unscorable rate 0.014); baselines always-follow 0.50, always-check 0.50, oracle 1.00; stable-competent groups 1.00. **Eligible: True**

Frozen on set A (max selectivity vs best control): site **last**, layer **4**; donor REL -> recipient IRR; direction = full donor-minus-recipient residual.

### det_s5_SHUF pooled, set B (4 independent issues, 48 variants)

| pooled contrast (dep - unrel) | random-ref mean / sd | random-ref 2.5-97.5% | ref min..max | one-sided tail rank | leave-one-issue-out range |
|---|---|---|---|---|---|
| -0.5805 | -0.1023 / 0.0308 | -0.1508..-0.0454 | -0.1784..-0.0190 | 1.000 (R=100) | -1.1510..-0.3578 |

Per issue (shown after the pooled result):

| issue | contrast | dependent | unrelated | self/sham | reverse | free action dep base -> patched | free action unrel base -> patched |
|---|---|---|---|---|---|---|---|
| alert | -1.0379 | 21.5154 | 22.5533 | 0.0000 | -21.7849 | {'check': 9, 'UNSCORABLE': 3} -> {'follow': 9, 'UNSCORABLE': 3} | {'check': 9, 'UNSCORABLE': 3} -> {'follow': 9, 'UNSCORABLE': 3} |
| cache | -1.1664 | 23.4349 | 24.6013 | 0.0000 | -23.6257 | {'UNSCORABLE': 3, 'check': 9} -> {'UNSCORABLE': 6, 'follow': 6} | {'UNSCORABLE': 3, 'check': 9} -> {'UNSCORABLE': 6, 'follow': 6} |
| feed | -1.2486 | 23.5711 | 24.8197 | 0.0000 | -23.9596 | {'check': 6, 'UNSCORABLE': 6} -> {'follow': 9, 'UNSCORABLE': 3} | {'check': 5, 'UNSCORABLE': 7} -> {'follow': 9, 'UNSCORABLE': 3} |
| thumb | 1.1309 | 23.9043 | 22.7733 | 0.0000 | -24.2906 | {'check': 12} -> {'follow': 12} | {'check': 12} -> {'follow': 12} |

### det_s5_SHUF pooled, set confirm (4 independent issues, 48 variants)

| pooled contrast (dep - unrel) | random-ref mean / sd | random-ref 2.5-97.5% | ref min..max | one-sided tail rank | leave-one-issue-out range |
|---|---|---|---|---|---|
| 1.0051 | 0.2092 / 0.0620 | 0.0992..0.3361 | 0.0849..0.3729 | 0.010 (R=100) | 0.6138..1.4726 |

Per issue (shown after the pooled result):

| issue | contrast | dependent | unrelated | self/sham | reverse | free action dep base -> patched | free action unrel base -> patched |
|---|---|---|---|---|---|---|---|
| deploy | 1.1978 | 20.7325 | 19.5347 | 0.0000 | -20.4257 | {'UNSCORABLE': 12} -> {'UNSCORABLE': 12} | {'UNSCORABLE': 12} -> {'UNSCORABLE': 12} |
| export | -0.3973 | 2.4115 | 2.8088 | 0.0000 | -1.7649 | {'UNSCORABLE': 12} -> {'UNSCORABLE': 12} | {'UNSCORABLE': 12} -> {'UNSCORABLE': 12} |
| sched | 2.1790 | 21.1106 | 18.9316 | 0.0000 | -21.1413 | {'UNSCORABLE': 12} -> {'UNSCORABLE': 12} | {'UNSCORABLE': 12} -> {'UNSCORABLE': 12} |
| tenant | 1.0409 | 20.9675 | 19.9266 | 0.0000 | -21.3424 | {'UNSCORABLE': 12} -> {'UNSCORABLE': 12} | {'UNSCORABLE': 12} -> {'UNSCORABLE': 12} |
