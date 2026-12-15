"""Common JarvisLabs billing rates for Phase 2.

Investigation (rc_notes/RC_Handoff_2026-12-10.md):
  ``A100 40GB is ₹84.24/h + 18% GST ≈ ₹99/h``

Phase 1 launchers treat **₹84.24/h as GST-inclusive** (see
``scripts/launch_p1_production_jarvis.sh`` ``RUPEES_PER_HOUR=84.24`` and
``rates_include_gst: true`` in campaign YAMLs).

Therefore ₹99.40 ≈ 84.24 × 1.18 is **double-counted GST** if applied on top of
the Phase-1 GST-inclusive rate. Do not add GST twice.

Authoritative Phase 2 rates (GST-inclusive, do not multiply by 1.18 again):
"""

from __future__ import annotations

from typing import Any

# GST-inclusive (authoritative for Phase 1/2 launchers).
A30_RUPEES_PER_HOUR_GST_INCL = 38.88
A100_RUPEES_PER_HOUR_GST_INCL = 84.24

# Mistaken double-GST figure sometimes seen in older notes (84.24 * 1.18).
A100_RUPEES_PER_HOUR_DOUBLE_GST_MISTAKE = round(84.24 * 1.18, 2)  # 99.40

RATES = {
    "a30_rupees_per_hour_gst_inclusive": A30_RUPEES_PER_HOUR_GST_INCL,
    "a100_rupees_per_hour_gst_inclusive": A100_RUPEES_PER_HOUR_GST_INCL,
    "rates_include_gst": True,
    "do_not_multiply_by_1_18_again": True,
}


def billing_audit() -> dict[str, Any]:
    return {
        **RATES,
        "discrepancy": {
            "mistaken_a100_figure": A100_RUPEES_PER_HOUR_DOUBLE_GST_MISTAKE,
            "explanation": (
                "₹99.40 = 84.24 × 1.18. If 84.24 is already GST-inclusive "
                "(Phase 1 launcher convention), applying +18% double-counts GST."
            ),
            "source_note": "rc_notes/RC_Handoff_2026-12-10.md phrased 84.24 as pre-GST; "
            "campaign YAMLs and launchers mark 84.24 as GST-inclusive. "
            "Prefer launcher/YAML convention; do not invent a third rate.",
            "decision": "USE_84_24_GST_INCLUSIVE",
        },
    }


def session_seconds(budget_rupees: float, *, sku: str = "a100") -> int:
    rate = A100_RUPEES_PER_HOUR_GST_INCL if sku == "a100" else A30_RUPEES_PER_HOUR_GST_INCL
    return int(budget_rupees / rate * 3600)
