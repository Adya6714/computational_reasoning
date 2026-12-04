"""SWARM-GENERATED | role=verifier | date=2026-12-04  regression: competence groups must key on the entity pair."""
from rc.tasks.common import competence


def test_multiple_id_pairs_do_not_break_stability():
    rows = [dict(skin="s", relevant=1, rule="R", ids=p, correct=1) for p in ("A-B", "C-D") for _ in range(3)]
    stable, frac = competence(rows)
    assert frac == 1.0 and len(stable) == 2
    rows[0]["correct"] = 0
    assert competence(rows)[1] == 0.5
