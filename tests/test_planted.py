from rc.data.planted import build, classify, execute

def test_three_answers_distinct_and_executor_truth():
    items = build(50, 1)
    assert len(items) == 100
    for it in items:
        a = it.answers
        assert len({a["copy"], a["recompute"], a["recovery"]}) == 3
        assert a["copy"] == 2 * it.P and a["recompute"] == 2 * (it.a + it.b) and a["recovery"] == 2 * (it.a + it.b2)

def test_matched_pairs_share_inputs():
    items = build(10, 2)
    for r, i in zip(items[0::2], items[1::2]):
        assert (r.a, r.b, r.P, r.b2) == (i.a, i.b, i.P, i.b2) and r.cond == "REL" and i.cond == "IRR"

def test_classifier_oracle():
    it = build(1, 3)[0]
    for k in ("copy", "recompute", "recovery"):
        assert classify(f" {it.answers[k]}\n", it)[0] == k
    assert classify(" no number", it)[0] == "unscorable"
    assert classify(" 7", it)[0] == "other"
    irr = build(1, 3)[1]
    assert classify(f" {irr.answers['recovery']}", irr)[0] == "other"

def test_inputs_vary_independently():
    items = build(200, 4)[0::2]
    import numpy as np
    for x, y in (("P", "a"), ("P", "b"), ("b2", "b"), ("P", "b2")):
        r = np.corrcoef([getattr(i, x) for i in items], [getattr(i, y) for i in items])[0, 1]
        assert abs(r) < 0.25
