"""Token alignment (runbook S2.4) against the pinned Qwen3-4B tokenizer.

These tests need the tokenizer in the local Hugging Face cache (the network is blocked in tests); they skip when it
is not there. ``rc gen items`` downloads it on first use.
"""
from __future__ import annotations

import random

import pytest
import yaml
from gen_common import cfg
from test_templates_r1 import CASES, REFERENCE

from rc.gen import align
from rc.gen.align import AlignError, check_alignment, compare, encode_program, load_tokenizer, tokenizer_spec
from rc.gen.factors import sample_cell
from rc.gen.names import GROUP_SIZE, group, n_slots, name_pool
from rc.gen.render import render_program
from rc.gen.schema import FactorCell
from rc.gen.splits import SPLITS, sample_families
from rc.gen.templates import REGISTRY, get_template
from rc.gen.templates.base import replace_cell
from rc.run.prompts import render


@pytest.fixture(scope="module")
def tok():
    try:
        return load_tokenizer(local_only=True)
    except Exception as exc:  # not cached, or no transformers
        pytest.skip(f"pinned Qwen3-4B tokenizer not in the local cache: {exc}")


def count(tok, text: str) -> int:
    return len(tok(text, add_special_tokens=False)["input_ids"])


def test_the_tokenizer_revision_is_pinned_to_a_commit():
    hf_id, revision = tokenizer_spec()
    assert hf_id == "Qwen/Qwen3-4B" and len(revision) == 40 and set(revision) <= set("0123456789abcdef")


def test_an_unpinned_tokenizer_is_refused(tmp_path):
    path = tmp_path / "m.yaml"
    path.write_text(yaml.safe_dump({"hf_id": "x/y", "tokenizer_revision": "RESOLVE_AT_STEP_6"}))
    with pytest.raises(AlignError, match="not pinned"):
        tokenizer_spec(str(path))


@pytest.mark.parametrize("number,tokens", [("40", 2), ("7", 1), ("123", 3), ("225", 3), ("100", 3)])
def test_digits_tokenize_one_token_per_digit(tok, number, tokens):
    """The assumption behind the fixed-width numbers (S2.4): if this fails the runbook must change."""
    ids = tok(number, add_special_tokens=False)["input_ids"]
    assert len(ids) == tokens
    assert all(tok.decode([i]) in "0123456789" for i in ids)
    for context in (f"x = {number}", f'credit(ref, "A", {number})', f'# NOTE (cached earlier): db["A"] is {number}'):
        digits = [tok.decode([i]) for i in tok(context, add_special_tokens=False)["input_ids"]]
        assert [d for d in digits if d.strip().isdigit()] == list(number)


CONTEXTS = [
    'db["acct"]["{n}"] += 12', 'call(h, "{n}", 5)', "{n} = 1", "xs[{n}] += 3", "xs[{n} + 1]", "{n}, y = 1, 2",
    'for k in ["{n}", "z"]:', "obj.{n}", 'if h["{n}"] > 0:', "{n}, other = 3, 0", "ys[{n} - 1] = 4",
    'v = view["{n}"].bal', "bump(zs, {n}, 12)", "nudge(ls, {n} - 1, 24)", "nudge(ls, {n} + 1, 24)", "xs[{n}]",
    "({n}, y)", "{n} += 1", "if xs[{n}] % 2 == 0:", "chk = audit(ys, {n}, mmmm)", "audit(ys, mmmm, {n})",
    '"{n}": 5, "mmmm": 6', "[{n}, mmmm]", "tally(arr, {n}, mmmm)", "for k in [{n}, mmmm]:", "{n} + 1", "{n} - 1",
]


@pytest.mark.parametrize("split", SPLITS)
def test_names_in_one_group_tokenize_alike_in_every_context(tok, split):
    """Swapping a name for another of its group never changes a line's token count."""
    assert len(name_pool(split)) == GROUP_SIZE * n_slots(split)
    for slot in range(n_slots(split)):
        names = group(split, slot)
        for context in CONTEXTS:
            counts = {count(tok, context.format(n=n)) for n in names}
            assert len(counts) == 1, (split, slot, names, context, counts)


def test_encode_program_counts_every_line_and_positions_the_probes(tok):
    program = render_program(FactorCell(**REFERENCE))
    enc = encode_program(tok, program)
    lines = program.text.splitlines()
    assert len(enc.line_counts) == len(lines)
    assert sum(enc.line_counts) + enc.prefix + enc.suffix == len(enc.ids)
    assert all(c >= 1 for c in enc.line_counts)
    pos = enc.positions
    assert pos["pos_pre_answer"] == len(enc.ids) - 1
    assert tok.decode(enc.ids[pos["pos_read"]]).rstrip().endswith(program.query_expr[-1])
    assert tok.decode(enc.ids[pos["pos_update"]]).rstrip().endswith(lines[program.lines["update"] - 1].rstrip()[-1])
    for tag, number in program.lines.items():
        if tag.startswith("note_"):
            assert tok.decode(enc.ids[pos["pos_" + tag]]).rstrip().endswith(lines[number - 1].rstrip()[-1])
    assert pos["pos_read"] > pos["pos_update"] > pos["pos_note_1"]


def test_reference_triad_is_aligned_and_positions_are_shared(tok):
    programs = {n: render_program(FactorCell(**{**REFERENCE, **change})) for n, (change, _) in CASES.items()}
    result = check_alignment(tok, programs["recipient"], {d: programs[d] for d in ("D1", "D2", "D3")})
    assert result.ok and result.reason is None
    encodings = {n: encode_program(tok, p) for n, p in programs.items()}
    assert len({e.positions["pos_read"] for e in encodings.values()}) == 1
    assert len({len(e.ids) for e in encodings.values()}) == 1
    assert len({e.line_counts for e in encodings.values()}) == 1


def test_a_three_digit_number_breaks_alignment_and_is_reported(tok):
    base = {**REFERENCE, "value_form": "written", "target": "A", "start": 50, "inc": 25}
    two = render_program(FactorCell(**base))
    three = render_program(FactorCell(**{**base, "start": 80, "inc": 39}))  # written 119
    assert "= 75" in two.text and "= 119" in three.text
    result = check_alignment(tok, two, {"D1": three})
    assert not result.ok and result.reason == f"align:line{two.lines['update']}:D1"
    assert compare(encode_program(tok, two), encode_program(tok, three)) == f"align:line{two.lines['update']}"


def test_names_with_different_token_counts_break_alignment(tok):
    """Names that tokenize differently make otherwise identical programs misaligned (which is why groups are built)."""
    probes = (
        "lena kyle joan hana hope kara igor ines jack jade lisa liam rosa abby adel aida alva anya arlo bela brad "
        "cass dora edna elsa emil enid ezra fern gina hank iris jane jodi june kate lana lola mara nell olga pita"
    ).split()
    probes = [n for n in probes if n not in ("lena", "lisa", "liam")]
    cell = {**REFERENCE, "keys": ("lena", "lisa", "liam"), "target": "lisa"}
    base = render_program(FactorCell(**cell))
    failures = []
    for name in probes:
        other = render_program(FactorCell(**{**cell, "keys": ("lena", name, "liam"), "target": name}))
        result = check_alignment(tok, base, {"D1": other})
        if not result.ok:
            assert result.reason is not None and result.reason.startswith("align:line")
            failures.append(name)
    assert failures, "expected some probe names to tokenize differently from 'lisa'"


def test_the_prompt_contains_the_program_verbatim(tok):
    program = render_program(FactorCell(**REFERENCE))
    assert program.text in render(tok, program.text)


@pytest.mark.parametrize("template_id", sorted(REGISTRY))
def test_every_accepted_triad_has_equal_per_line_token_counts(tok, template_id):
    """Alignment of accepted triads, re-derived from the raw prompt text without rc.gen.align."""
    from rc.gen.oracle import Oracle
    from rc.gen.triads import TriadBuilder

    config = cfg()
    rng = random.Random(21)
    family = template_id.split(".")[0]
    checked = 0
    with Oracle() as oracle:
        builder = TriadBuilder(oracle, tok, config, "test")
        while checked < 4:
            spec = sample_families("dev", 1, rng, config, family)[0]
            if spec.template_id != template_id:
                continue
            built = builder.build(spec, "dev", rng)
            if built is None:
                continue
            triad = built.triad
            assert triad.token_aligned
            members = [triad.recipient, *triad.donors.values()]
            per_line = []
            for item in members:
                prompt = render(tok, item.program.text)
                text_start = prompt.index(item.program.text)
                counts = []
                offset = text_start
                enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
                for line in item.program.text.splitlines(keepends=True):
                    lo, hi = offset, offset + len(line)
                    counts.append(sum(1 for a, _ in enc["offset_mapping"] if lo <= a < hi))
                    offset = hi
                per_line.append((len(enc["input_ids"]), tuple(counts)))
            assert len(set(per_line)) == 1, template_id
            checked += 1


def test_generated_cells_in_a_family_keep_names_alike(tok):
    """Any key order inside a family's name slot gives the same per-line counts for the same program shape."""
    config = cfg()
    rng = random.Random(5)
    for template_id in sorted(REGISTRY):
        spec = sample_families("train", 1, rng, config, template_id.split(".")[0])[0]
        spec = spec.model_copy(update={"template_id": template_id})
        base = sample_cell(spec.template_id.split(".")[0], rng, config, "train", spec=spec, recipient=True)
        counts = set()
        for keys in ([*group("train", spec.slot)], [*reversed(group("train", spec.slot))]):
            cell = replace_cell(base, keys=tuple(keys), target=keys[1])
            counts.add(encode_program(tok, get_template(template_id).render(cell)).line_counts)
        assert len(counts) == 1, template_id


def test_module_exports_the_documented_positions():
    assert hasattr(align, "encode_program") and align.UNPINNED == "RESOLVE_AT_STEP_6"
