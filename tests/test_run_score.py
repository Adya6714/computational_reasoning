"""Teacher-forced scoring and greedy generation on Pythia-70M (CPU, float32 as its config pins)."""
from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from rc.run import generate, hooks, model, prompts, score  # noqa: E402

PYTHIA = "pythia-70m-deduped"
COUNTING = [
    ("1,2,3,4,5,", {"current": 6, "stale": 5, "distractor": 7}),
    ("2,4,6,8,", {"current": 10, "stale": 8, "distractor": 12}),
    ("10,11,12,", {"current": 13, "stale": 12, "distractor": 14}),
    ("21,22,23,", {"current": 24, "stale": 23, "distractor": 25}),
]


@pytest.fixture(scope="module")
def L():
    try:
        return model.load(PYTHIA, local_files_only=True)
    except OSError as e:
        pytest.skip(f"{PYTHIA} not in the local Hugging Face cache: {e}")


def manual_logprob(L, prompt_ids, cont):
    with torch.no_grad():
        lp = torch.log_softmax(L.model(input_ids=torch.tensor([prompt_ids + cont])).logits.float(), -1)[0]
    return sum(lp[len(prompt_ids) - 1 + i, t].item() for i, t in enumerate(cont))


def test_batched_score_equals_unbatched_forward(L):
    it = prompts.FAKE_ITEMS[3]
    ids = prompts.build(L, it).ids
    rivals = {**it.rivals, "negative": -3, "long": 98765}
    got = score.score(L, ids, rivals)
    toks = score.rival_ids(L.tok, rivals)
    assert len(toks["negative"]) > 1 and len(toks["long"]) > 1
    for name, cont in toks.items():
        assert abs(got[name] - manual_logprob(L, ids, cont)) < 1e-4, name


def test_score_groups_repeat_the_rival_batch(L):
    ids = prompts.encode(L.tok, COUNTING[0][0])
    groups = score.score_groups(L, ids, COUNTING[0][1], groups=3)
    assert len(groups) == 3
    for g in groups[1:]:
        assert all(abs(g[k] - groups[0][k]) < 1e-4 for k in g)


def test_duplicate_rival_values_are_rejected(L):
    with pytest.raises(ValueError, match="distinct"):
        score.score(L, [1, 2, 3], {"current": 4, "stale": 4})


def test_greedy_loop_matches_hf_generate(L):
    ids = prompts.build(L, prompts.FAKE_ITEMS[0]).ids
    ours = generate.greedy(L, ids, 6)
    with torch.no_grad():
        hf = L.model.generate(torch.tensor([ids]), do_sample=False, max_new_tokens=6, pad_token_id=0)
    assert ours == hf[0, len(ids):].tolist()


def test_teacher_forced_top_equals_greedy_when_greedy_is_a_rival(L):
    cases = [(prompts.encode(L.tok, s), r) for s, r in COUNTING]
    cases += [(prompts.build(L, it).ids, it.rivals) for it in prompts.FAKE_ITEMS]
    checked = []
    for ids, rivals in cases:
        g = generate.generate(L, ids, rivals)
        if g.label in rivals:
            assert score.top(score.score(L, ids, rivals)) == g.label, (g.text, rivals)
            checked.append(g.label)
    assert len(checked) == len(COUNTING)
    assert "stale" in checked


def test_generate_labels_and_patched_generation(L):
    ids = prompts.encode(L.tok, COUNTING[0][0])
    g = generate.generate(L, ids, COUNTING[0][1], max_new_tokens=4)
    assert (g.text, g.value, g.label, g.strict) == ("6,7,", 6, "current", False)
    pos = [len(ids) - 1]
    store = {}
    with torch.no_grad(), hooks.capture(L, "resid", [2], store, pos):
        L.model(input_ids=torch.tensor([ids]))
    with hooks.patch_resid(L, 2, pos, store[("resid", 2)][0]):
        assert generate.generate(L, ids, COUNTING[0][1], max_new_tokens=4) == g
    hooks.assert_no_hooks(L.model)
    fake = prompts.FAKE_ITEMS[0]
    assert generate.generate(L, prompts.build(L, fake).ids, fake.rivals).label == generate.FORMAT_FAILURE


def test_score_appends_eos_when_no_chat_template_and_records_manifest(L, tmp_path):
    assert L.tok.chat_template is None
    assert score.end_of_turn_token(L.tok) == L.tok.eos_token
    toks = score.rival_ids(L.tok, {"short": 1, "prefix": 12})
    assert toks["short"][-1] == L.tok.eos_token_id and toks["prefix"][-1] == L.tok.eos_token_id
    # Appending end-of-turn prevents "1" from being a token prefix of "12".
    assert toks["prefix"][: len(toks["short"])] != toks["short"]

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text('{"seeds": [0]}\n', encoding="utf-8")
    ids = prompts.encode(L.tok, COUNTING[0][0])
    score.score(L, ids, COUNTING[0][1], manifest_path=manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["score_end_of_turn_token"] == L.tok.eos_token
    assert manifest["score_end_of_turn_token_id"] == L.tok.eos_token_id
    assert manifest["score_end_of_turn_source"] == "eos_token"


def test_score_prefers_chat_template_im_end_over_eos_and_records_manifest(tmp_path):
    class ChatMLTok:
        eos_token = "<|endoftext|>"
        eos_token_id = 151643
        unk_token_id = 999
        all_special_tokens = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
        chat_template = "chatml"
        _vocab = {"1": 16, "12": 27, "<|endoftext|>": 151643, "<|im_end|>": 151645}

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=False):
            return f"<|im_start|>assistant\n{messages[-1]['content']}<|im_end|>\n"

        def convert_tokens_to_ids(self, tok):
            return self._vocab.get(tok, self.unk_token_id)

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [self._vocab[text]]}

    tok = ChatMLTok()
    assert score.end_of_turn_token(tok) == "<|im_end|>"
    assert score.end_of_turn_id(tok) == 151645
    assert score.rival_ids(tok, {"a": 1, "b": 12}) == {"a": [16, 151645], "b": [27, 151645]}

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text('{"seeds": [0]}\n', encoding="utf-8")
    score.record_score_token(manifest_path, tok)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["score_end_of_turn_token"] == "<|im_end|>"
    assert manifest["score_end_of_turn_token_id"] == 151645
    assert manifest["score_end_of_turn_source"] == "chat_template"
