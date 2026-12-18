"""Pinned Olmo Think revisions for Phase 2 (recovered from configs/models and P1)."""

from __future__ import annotations

from typing import Any

from rc.exp.phase2.billing import (
    A30_RUPEES_PER_HOUR_GST_INCL,
    A100_RUPEES_PER_HOUR_GST_INCL,
)

# Exact pins — do not invent revisions.
CHECKPOINT_PINS: dict[str, dict[str, str]] = {
    "SFT": {
        "model": "olmo3-7b-think-sft",
        "hf_id": "allenai/Olmo-3-7B-Think-SFT",
        "revision": "6ff857587e040d6d523a3d5f3a56e918f5401d66",
        "prompt_template": "dpo",
    },
    "DPO": {
        "model": "olmo3-7b-think-dpo",
        "hf_id": "allenai/Olmo-3-7B-Think-DPO",
        "revision": "7b18bf927b430ff06376fdfa5610eb3b1b6a5c38",
        "prompt_template": "native",
    },
    "RLVR": {
        "model": "olmo3-7b-think-rlvr-step_0825",
        "hf_id": "allenai/Olmo-3-7B-Think",
        "revision": "ebeabbcaab2b4a49ef13a60dd354bb6b0725bd28",
        "prompt_template": "native",
        "step": "0825",
    },
    "final": {
        "model": "olmo3-7b-think",
        "hf_id": "allenai/Olmo-3-7B-Think",
        "revision": "d97e442d7cc678210054dbcc9b440894d62c89a4",
        "prompt_template": "native",
    },
}

# GST-inclusive JarvisLabs rates (do not add another 18%). See billing.billing_audit().
RATES_INR: dict[str, float] = {
    "a30_rupees_per_hour": A30_RUPEES_PER_HOUR_GST_INCL,
    "a100_rupees_per_hour": A100_RUPEES_PER_HOUR_GST_INCL,
}

# PI planning ceilings (GST-inclusive). S1 includes ₹40 engineering pilot.
BUDGET_CEILINGS: dict[str, float] = {
    "S1": 250.0,
    "S2": 350.0,
    "S3": 300.0,
}

OLMO_D_MODEL = 4096
OLMO_N_LAYERS = 32
OLMO_N_HEADS = 32


def pin_table() -> list[dict[str, Any]]:
    rows = []
    for key, spec in CHECKPOINT_PINS.items():
        rows.append({"checkpoint": key, **spec})
    return rows


def assert_pins_match_backend() -> dict[str, str]:
    """Cross-check SFT/DPO/final against P1 backend pins."""
    from rc.exp.phase1.p1_backend import CHECKPOINT_SPEC

    mismatches: dict[str, str] = {}
    for key in ("SFT", "DPO", "final"):
        got = CHECKPOINT_PINS[key]["revision"]
        exp = str(CHECKPOINT_SPEC[key]["revision"])
        if got != exp:
            mismatches[key] = f"phase2={got} p1={exp}"
    if mismatches:
        raise AssertionError(f"checkpoint pin mismatch: {mismatches}")
    return {k: CHECKPOINT_PINS[k]["revision"] for k in CHECKPOINT_PINS}
