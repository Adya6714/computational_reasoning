# S7 — Functional computational transfer (DESIGN ONLY · PROPOSED)

Status: **DESIGN ONLY**. Bridge between Computational Reasoning and Cognitive
Machina. No runtime dependency between repositories. No GPU. No freeze.

## Question

Can an internal computational state transferred from one model to another
causally support a **new** downstream operation?

## Distinctions (must not collapse)

| Concept | Definition |
|---|---|
| Decodability | Probe recovers a labelled quantity from activations |
| Geometric similarity | CKA / displacement / subspace overlap |
| Functional transferability | Donor features usable by a receiver model under patch/interchange |
| Causal usability | Interchange changes receiver outputs in the predicted direction |
| Correct downstream computation | Receiver produces the oracle for a **new** consumer (e.g. donor saw `x+3`, receiver must compute `x*2` from transferred state) |

## Information-access controls

Prevent the receiving model from bypassing transferred state by recomputing
from visible source tokens:

1. **Occlusion / redact** original literals in the receiver prompt after transfer.
2. **Distractor scramble** of visible numbers while holding transferred residual fixed.
3. **No-source baseline**: receiver prompt lacks value literals entirely; only
   transferred residual can supply the quantity.
4. **Sham / random transfer** controls must fail these tests.

## Shared schema (compatible with Cognitive Machina; no import coupling)

```json
{
  "schema": "cr.cm.functional_transfer.v0",
  "donor": {"model_id": "", "revision": "", "site": "", "layer": 0},
  "receiver": {"model_id": "", "revision": "", "site": "", "layer": 0},
  "state_label": "oracle_execution_value",
  "donor_operation": "+3",
  "receiver_operation": "*2",
  "controls": ["occlusion", "distractor_scramble", "no_source", "sham", "random"],
  "endpoints": {
    "primary": "receiver_counterfactual_accuracy_minus_sham",
    "secondary": ["decode_gap", "cka_to_donor", "live_preservation"]
  }
}
```

JSON Schema artefacts may live under `research/phase2/schemas/` without
importing Cognitive Machina code.

## Dependencies

- S1 decodability maps; S2 causal sites; optional S4 organism for controlled demos.
- Cognitive Machina route-selection experiments consulted when available
  (path noted in handoff; no hard dependency).

## Gate to implement

PI review of schema + information-access controls; separate budget; explicit
claim boundary vs within-model S2 interchange.
