"""Program templates for the generator families (R1, R2, R3, A1, A4, A8) and the template registry."""
from __future__ import annotations

from rc.gen.templates.a1_paths import TEMPLATES as A1_TEMPLATES
from rc.gen.templates.a4_dp import TEMPLATES as A4_TEMPLATES
from rc.gen.templates.a8_vm import TEMPLATES as A8_TEMPLATES
from rc.gen.templates.base import Template
from rc.gen.templates.r1_records import AliasChainFn, NestedRecord, ObjectAttr
from rc.gen.templates.r2_lists import ListShift, SliceVsView
from rc.gen.templates.r3_loops import CondAccumulator, NestedLoop

# Tier 1 only: shared Step 2 tests and ``load_config()`` (tier1.yaml) iterate this map.
REGISTRY: dict[str, Template] = {
    t.template_id: t
    for t in (AliasChainFn(), ObjectAttr(), NestedRecord(), ListShift(), SliceVsView(), CondAccumulator(), NestedLoop())
}

TIER2_REGISTRY: dict[str, Template] = {}
TIER2_REGISTRY.update(A1_TEMPLATES)
TIER2_REGISTRY.update(A4_TEMPLATES)
TIER2_REGISTRY.update(A8_TEMPLATES)

# Lookup table for every template the generator can render.
ALL_TEMPLATES: dict[str, Template] = {**REGISTRY, **TIER2_REGISTRY}

# The template whose structure is "nested" in each family (chosen with probability nested_rate by the sampler).
NESTED_TEMPLATE = {"R1": "R1.nested_record", "R3": "R3.nested_loop"}
TIER2_FAMILIES = ("A1", "A4", "A8")


def get_template(template_id: str) -> Template:
    try:
        return ALL_TEMPLATES[template_id]
    except KeyError:
        raise KeyError(f"unknown template {template_id!r}") from None


def template_ids(family: str) -> list[str]:
    return [tid for tid in ALL_TEMPLATES if tid.startswith(family + ".")]


def is_tier2(family_or_template: str) -> bool:
    fam = family_or_template.split(".", 1)[0]
    return fam in TIER2_FAMILIES
