"""SWARM-GENERATED | role=interp | item=3.5 | date=2026-12-04
V0 known-route instruments (constructed by design, so the answer is known).
  DIAG   : always 'check' (keeps following the written hypothesis; ignores evidence)
  RECENT : always 'follow' (acts on the latest observation whatever entity it concerns)
  BOUND  : follow iff the observation concerns the affected entity (rule R1 behaviour)
  REDUNDANT: handmade circuit with two redundant evidence routes (tests single- vs double-site patching)
Never imports rc.grading: behaviour tables are produced from a route name and item visible fields passed in by the caller.
GPU notes: none (instrument only)."""
from __future__ import annotations

ROUTES = ("DIAG", "RECENT", "BOUND")


def rule_logprobs(route: str, relevant: bool) -> dict:
    """Log-probs over action classes for a rule-based route (hand-set, deterministic)."""
    pick = {"DIAG": "check", "RECENT": "follow", "BOUND": "follow" if relevant else "check"}[route]
    return {c: (-0.05 if c == pick else -6.0) for c in ("check", "follow", "distractor")}


def classify_route(m_rel: float, m_irr: float, ent_patch_effect: float, delta: float = 1.0, eps: float = 0.5) -> str:
    """Blind route recovery from behaviour (m = lp(follow)-lp(check)) and the entity-site patch effect only.
    Predeclared: flat behaviour (|m_rel-m_irr|<delta) => 'ignores evidence' (sign of m says check/follow);
    otherwise 'entity-bound' if patching the entity site moves m by > eps in the REL direction, else 'evidence-sensitive but not via entity site'."""
    if abs(m_rel - m_irr) < delta:
        return "RECENT-like (always follow)" if m_rel > 0 else "DIAG-like (always check)"
    return "BOUND-like" if ent_patch_effect > eps else "evidence-sensitive, entity site not causal"


def make_redundant_circuit(hidden: int = 8):
    """Toy 'model': evidence flag is written to two positions; output = max over the two routes (OR).
    Exposes .layers (one block) so rc.model.hooks work unchanged."""
    import torch
    import torch.nn as nn

    class Block(nn.Module):
        def forward(self, h):
            return h  # identity: residual stream passes through; patches act on its output

    class Circuit(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([Block(), Block()])
            self.read = nn.Parameter(torch.zeros(hidden))
            self.read.data[0] = 1.0

        def forward(self, flags):  # flags [B,T] in {0,1}; evidence copies at positions 1 and 3
            B, T = flags.shape
            h = torch.zeros(B, T, hidden)
            h[:, :, 0] = flags.float()
            for blk in self.layers:
                h = blk(h)
            r1 = h[:, 1] @ self.read
            r2 = h[:, 3] @ self.read
            return torch.maximum(r1, r2)

    return Circuit().eval()
