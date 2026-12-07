"""Program templates for the generator families (R1, R2, R3) and the template registry."""
from __future__ import annotations

from rc.gen.templates.base import Template
from rc.gen.templates.r1_records import AliasChainFn, NestedRecord, ObjectAttr
from rc.gen.templates.r2_lists import ListShift, SliceVsView
from rc.gen.templates.r3_loops import CondAccumulator, NestedLoop

REGISTRY: dict[str, Template] = {
    t.template_id: t
    for t in (AliasChainFn(), ObjectAttr(), NestedRecord(), ListShift(), SliceVsView(), CondAccumulator(), NestedLoop())
}

# The template whose structure is "nested" in each family (chosen with probability nested_rate by the sampler).
NESTED_TEMPLATE = {"R1": "R1.nested_record", "R3": "R3.nested_loop"}


def get_template(template_id: str) -> Template:
    try:
        return REGISTRY[template_id]
    except KeyError:
        raise KeyError(f"unknown template {template_id!r}") from None


def template_ids(family: str) -> list[str]:
    return [tid for tid in REGISTRY if tid.startswith(family + ".")]
