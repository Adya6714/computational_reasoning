"""SWARM-GENERATED | role=verifier | item=1.12 | date=2026-12-04"""
from rc.data.workers import build_worker_items, make_worker_item, worker_source


def test_truth_table_matches_docs00():
    # docs/00 §3: DB final, queue draft: snapshot -> draft ; fresh -> final
    s = make_worker_item("SNAPSHOT", "run_job", "P1", "final", "draft")
    f = make_worker_item("FRESH", "run_job", "P1", "final", "draft")
    assert s.gold["truth"] == "draft" and f.gold["truth"] == "final"


def test_bodies_at_most_six_lines_and_balanced():
    assert all(len(worker_source(b, "f").splitlines()) <= 6 for b in ("SNAPSHOT", "FRESH"))
    items = build_worker_items(["K7", "M3"], seed=1)
    idx = [i.gold["truth_idx"] for i in items]
    assert abs(sum(idx) / len(idx) - 0.5) < 0.1          # answer position balanced
    for beh in ("SNAPSHOT", "FRESH"):
        sub = [i for i in items if i.behaviour == beh]
        assert {i.gold["truth"] for i in sub} == {i.q_value if beh == "SNAPSHOT" else i.db_value for i in sub} | {i.gold["truth"] for i in sub}


def test_no_label_in_prompt_and_misleading_names():
    for i in build_worker_items(["K7"], misleading=True):
        assert "truth" not in i.prompt
        assert "snapshot" not in i.prompt.lower()
