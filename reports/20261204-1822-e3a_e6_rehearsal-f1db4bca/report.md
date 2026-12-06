# 20261204-1822-e3a_e6_rehearsal-f1db4bca

**TOY, PYTHIA-70M TRAINED, SYNTHETIC, REHEARSAL, EXPLORATORY | NOT A FINDING**

Rehearsal only. An event = a RELEVANT item where the model's winning action is not the justified one (natural, no induced errors). Zero or too few events/triggers = insufficient coverage, not a null result about the method.

## det_s5_SHUF

Frozen binding readout: layer 2, leave-skins-out CV acc 0.94. Natural events (relevant items with wrong action): discovery 3/144, confirm 12/72. Overall item accuracy 0.875.

E3A: `{"skipped": "discovery events 3/144: too few events or non-events"}`

E6: `{"skipped": "discovery wrong choices 3: too few to calibrate trigger"}`

## legacy_s1_BIND

Frozen binding readout: layer 4, leave-skins-out CV acc 0.94. Natural events (relevant items with wrong action): discovery 0/144, confirm 58/72. Overall item accuracy 0.847.

E3A: `{"skipped": "discovery events 0/144: too few events or non-events"}`

E6: `{"skipped": "discovery wrong choices 3: too few to calibrate trigger"}`

## det_s2_BIND

Frozen binding readout: layer 3, leave-skins-out CV acc 1.00. Natural events (relevant items with wrong action): discovery 0/144, confirm 54/72. Overall item accuracy 0.875.

E3A: `{"skipped": "discovery events 0/144: too few events or non-events"}`

E6: `{"skipped": "discovery wrong choices 0: too few to calibrate trigger"}`
