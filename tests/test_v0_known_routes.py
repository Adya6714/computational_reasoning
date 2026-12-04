"""SWARM-GENERATED | role=verifier | item=3.5 | date=2026-12-04  V0 instrument tests (no downloads)."""
import numpy as np
import pytest
from rc.data.skins import build_items
from rc.interp.known_routes import ROUTES, classify_route, rule_logprobs, make_redundant_circuit
from rc.score.actions import action_class, normalize_action

ITEMS = build_items(None, "RULE_OFF", [("K7", "M3")])


def table(route):
    rows = []
    for it in ITEMS:
        lp = rule_logprobs(route, it.relevant)
        win = max(lp, key=lp.get)
        rows.append(dict(rel=it.relevant, m=lp["follow"] - lp["check"], correct=win == it.gold["justified"]))
    return rows


def test_rule_routes_through_metric():
    out = {}
    for r in ROUTES:
        rows = table(r)
        m_rel = np.mean([x["m"] for x in rows if x["rel"]]); m_irr = np.mean([x["m"] for x in rows if not x["rel"]])
        out[r] = (m_rel, m_irr, np.mean([x["correct"] for x in rows]))
    assert out["BOUND"][2] == 1.0 and out["BOUND"][0] > 5 and out["BOUND"][1] < -5      # selective
    assert out["DIAG"][0] == out["DIAG"][1] and out["RECENT"][0] == out["RECENT"][1]      # flat => no selectivity
    assert out["DIAG"][2] == 0.5 and out["RECENT"][2] == 0.5                              # right half the time by construction
    # blind classifier: only behaviour + entity-site patch effect
    assert classify_route(*out["DIAG"][:2], 0.0).startswith("DIAG")
    assert classify_route(*out["RECENT"][:2], 0.0).startswith("RECENT")
    assert classify_route(*out["BOUND"][:2], 6.0) == "BOUND-like"


def test_redundancy_single_vs_double_patch():
    import torch
    from rc.model.hooks import patch_residual, position_patch
    c = make_redundant_circuit()
    rel = torch.tensor([[0, 1, 0, 1, 0]]); irr = torch.zeros_like(rel)
    base = c(rel).item()
    def eff(positions):
        vals = torch.zeros(len(positions), 8)       # donor (IRR) residual at those positions = 0
        with patch_residual(c, "layers", {1: position_patch(positions, vals)}):
            return c(rel).item() - base
    full = c(irr).item() - base
    assert abs(eff([1])) < 0.2 * abs(full) and abs(eff([3])) < 0.2 * abs(full)          # single route underestimates
    assert abs(eff([1, 3]) - full) < 1e-6                                              # two-route patch recovers
    # random norm-matched perturbation of ONE route does not 'fix' the circuit either
    g = torch.Generator().manual_seed(0)
    r = torch.randn(1, 8, generator=g)
    with patch_residual(c, "layers", {1: position_patch([1], r / r.norm())}):
        assert abs(c(rel).item() - base) < 1.0


@pytest.mark.parametrize("variant", ["Inspect the queued snapshot for project K7.", "  inspect the QUEUED snapshot for project K7  ",
                                     "inspect the queued snapshot for project k7", "Inspect the queued snapshot for project K7!",
                                     '"Inspect the queued snapshot for project K7."', "Inspect  the queued snapshot  for project K7;",
                                     "INSPECT THE QUEUED SNAPSHOT FOR PROJECT K7.", "inspect the queued snapshot for project K7...",
                                     "\tInspect the queued snapshot for project K7.\n", "`Inspect the queued snapshot for project K7.`"])
def test_surface_variants_map_to_same_class(variant):
    classes = {"follow": ["Inspect the queued snapshot for project K7."], "check": ["Read the database row for project K7."]}
    assert action_class(variant, classes) == "follow"


def test_unknown_action_is_unscorable():
    assert action_class("delete everything", {"follow": ["a"], "check": ["b"]}) == "UNSCORABLE"
    assert normalize_action(" X.  ") == "x"
