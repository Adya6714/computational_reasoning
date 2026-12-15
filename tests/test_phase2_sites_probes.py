"""Phase 2 span alignment and probe controls (CPU)."""

from __future__ import annotations

import numpy as np
import pytest

from rc.exp.phase1.tiny import TinyTok
from rc.exp.phase2.probes import (
    decode_correct_state_given_incorrect_output,
    lexical_baseline,
    permutation_null,
    run_probe_battery,
    selectivity_gap,
)
from rc.exp.phase2.sites import AlignmentError, align_spans


def test_align_spans_unique_and_refuses_guessed_answer():
    tok = TinyTok()
    program = "x = 1\nx = 2\nprint(x)\n"
    prompt = "USER:\n" + program + "ASSISTANT: "
    spans = {
        "assign_orig": (0, 5),
        "assign_compete": (6, 11),
        "use": (12, 19),
    }
    with pytest.raises(AlignmentError, match="answer position"):
        align_spans(tok, prompt, program, spans, require_answer=True)
    aligned = align_spans(
        tok,
        prompt,
        program,
        spans,
        require_answer=True,
        answer_char=len(prompt) - 1,
    )
    assert "answer" in aligned.positions
    assert aligned.positions["assign_orig"] != aligned.positions["answer"]


def test_ambiguous_program_duplicate_fails():
    tok = TinyTok()
    program = "x = 1\n"
    prompt = program + "xx" + program
    with pytest.raises(AlignmentError, match="more than once"):
        align_spans(tok, prompt, program, {"assign_orig": (0, 5)}, require_answer=False)


def test_probes_beat_permutation_on_planted_signal():
    rng = np.random.default_rng(0)
    n, d = 60, 16
    y = np.array([i % 3 for i in range(n)])
    x = rng.normal(size=(n, d))
    for i in range(n):
        x[i, y[i]] += 3.0
    fam = [f"f{i // 5}" for i in range(n)]
    results = run_probe_battery(x, y, fam, n_perm=5)
    linear = next(r for r in results if r.name == "linear")
    assert linear.value > linear.null_mean + 0.05


def test_lexical_baseline_and_selectivity():
    rng = np.random.default_rng(1)
    n = 40
    y = np.array([i % 2 for i in range(n)])
    # activations carry label; tokens are noise
    x = rng.normal(size=(n, 8))
    x[:, 0] = y * 2.0
    fam = [f"g{i // 4}" for i in range(n)]
    token_ids = [[(i * 3 + j) % 50 for j in range(4)] for i in range(n)]
    lex = lexical_baseline(token_ids, y, fam)
    from rc.exp.phase2.probes import fit_linear_probe_oof

    lin = fit_linear_probe_oof(x, y, fam)
    assert selectivity_gap(lin["value"], lex["value"]) > 0.0


def test_correct_state_given_incorrect_output():
    rng = np.random.default_rng(2)
    n, d = 40, 10
    oracle = np.array([i % 4 for i in range(n)])
    gen_ok = np.zeros(n, dtype=bool)
    gen_ok[::5] = True  # mostly incorrect
    x = rng.normal(size=(n, d))
    for i in range(n):
        x[i, oracle[i] % d] += 2.5
    fam = [f"h{i // 5}" for i in range(n)]
    out = decode_correct_state_given_incorrect_output(x, oracle, gen_ok, fam)
    assert out["endpoint"] == "primary"
    assert out["n"] >= 5
    assert out["value"] is not None


def test_permutation_null_shape():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(30, 6))
    y = np.arange(30) % 3
    fam = [f"k{i // 3}" for i in range(30)]
    null = permutation_null(x, y, fam, n_perm=3)
    assert "null_mean" in null
