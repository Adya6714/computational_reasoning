# S3 — Developmental model diffing (PROPOSED)

Status: **PROPOSED**. Budget ceiling ₹400. No freeze. No GPU started.
Reuse S1 activations wherever possible. Reuse
`rc.analysis.developmental.map_site_layer` / `local_sweep` for cross-checkpoint
site transfer (`phase2.model_diff.transfer_site_layers`). Do not use
`developmental.dry_run_cost` (pre-GST-inclusive rates); use Phase 2 estimators.

## Question

Across SFT → DPO → RLVR-0825 → final, how do representations and component-level
causal effects change for corrected vs relapsed items?

## Analyses

- Per-layer representation change
- Linear CKA
- Centered R² with held-out evaluation
- Subspace alignment
- Activation displacement
- Neuron activation differences / co-active groups
- Corrected × relapsed interaction effects
- Cross-checkpoint functional transfer
- Changes in component-level causal effects (requires S2-style validation)

## Explicit hypothesis separation

| ID | Hypothesis | Predicted observations | Falsification | Confounds |
|---|---|---|---|---|
| A | Representation repair | Correct-state decode ↑; CKA to correct donor ↑ on recovered items | Decode flat while behaviour corrects | Output-only readout change |
| B | Suppression of incorrect computation | Assigned-state decode ↓ or causal effect ↓; LIVE preserved | Assigned decode intact and still causal | Global capacity loss |
| C | Emergence of alternative computation | New sites/layers gain causal effect; old sites retain decode | New causal sites absent; only residual patches work | Prompt-template shift |
| D | Output-level correction | Behaviour corrects; probes/interchange null at computation sites | Site-level causal restoration succeeds | Answer-token lexical shortcut |
| E | Stable item difficulty | Trajectory groups explained by static features alone | History adds predictive value after features (P1 M3−M4) | Family leakage |

## Neuron identity controls

Do not equate neuron index identity across checkpoints with functional
identity. Require alignment, permutation, and stability controls.

## Causal validation

Candidate components selected **only** on discovery items; evaluated on
held-out families. Prefer targeted S2 interventions over broad sweeps.

## Optional crosscoder / sparse features

Assess feasibility of a lightweight crosscoder or sparse-feature model using
the S1 activation cache. **Optional.** Justify against simpler baselines
(linear CKA, ridge probes, neuron overlap) before recommending compute.
Default recommendation: defer unless baselines leave residual structure
unexplained.

## Endpoints

| Endpoint | Type |
|---|---|
| Interaction: trajectory group × checkpoint on decode/CKA | Primary |
| Held-out centered R² / CKA | Primary |
| Causal effect change on discovery-selected sites | Secondary (needs S2) |
| Crosscoder vs baselines | Exploratory / optional |
