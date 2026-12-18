"""Prespecified S1 primary representation endpoints (PROPOSED — not frozen).

Critical: decoding the original assignment on DEAD items alone is NOT sufficient
evidence for execution-state representation. Primary claims require LIVE/DEAD
counterfactual pairs with independently varied values and controls below.
"""

from __future__ import annotations

from typing import Any

# Discovery layers (relative depth); evaluation uses held-out families only.
DISCOVERY_LAYER_CANDIDATES = tuple(range(0, 32, 2))  # every 2nd
# Predeclare evaluation layers OR lock discovery→eval transfer before looking at eval.
PRIMARY_SITES = ("assign_orig", "guard", "assign_compete", "use")
# Answer / pre-answer site used only for leakage audits — NEVER as a decode site
# for computational-state claims when it includes generated answer tokens.
FORBIDDEN_FOR_STATE_CLAIMS = ("answer", "pos_pre_answer", "generated_answer")

CONTROLS = (
    "lexical_visibility",
    "original_value",
    "recent_assigned_value",
    "token_position",
    "variable_identity",
    "token_count",
    "guard_syntax",
    "program_template",
    "answer_token_leakage",
)

DOWNSTREAM_CONSUMERS = ("+3", "*2", "+5")


def primary_endpoint_spec() -> dict[str, Any]:
    return {
        "status": "PROPOSED",
        "name": "S1_primary_exec_state_decode",
        "estimand": (
            "Family-grouped OOF accuracy for oracle execution value at the "
            "`use` site (consumer expression), conditional on incorrect generated "
            "output, minus the max of (lexical bag-of-token baseline, positional "
            "baseline, label-permutation null), on LIVE/DEAD counterfactual pairs "
            "with independently varied original/assigned/guard factors."
        ),
        "sites": {
            "primary": "use",
            "secondary": ["assign_compete", "guard", "assign_orig"],
            "forbidden_for_state_claims": list(FORBIDDEN_FOR_STATE_CLAIMS),
        },
        "layers": {
            "discovery_candidates": list(DISCOVERY_LAYER_CANDIDATES),
            "selection_rule": (
                "Select at most one (layer, site) on discovery families by "
                "primary estimand; freeze before evaluation. No re-selection on eval."
            ),
            "evaluation": "held-out families only; report frozen site/layer only as primary",
        },
        "pair_design": {
            "require_live_dead": True,
            "independent_factors": [
                "original_value",
                "assigned_value",
                "guard_truth",
                "variable_binding",
                "distractor_position",
                "downstream_consumer",
            ],
            "consumers": list(DOWNSTREAM_CONSUMERS),
            "answer_not_visible": (
                "Prefer consumers where the numeric answer is not a literal substring "
                "of the program (e.g. x+3, x*2)."
            ),
        },
        "controls": list(CONTROLS),
        "insufficient_alone": [
            "decode_original_assignment_on_dead_only",
            "decode_at_answer_token",
            "lexical_baseline_without_gap",
        ],
        "claim_boundary": (
            "Geometric similarity / raw decode without controls ≠ computational-state "
            "representation. Availability ≠ causal use (see S2)."
        ),
    }
