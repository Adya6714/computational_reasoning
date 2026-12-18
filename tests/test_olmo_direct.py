"""Olmo-3 Think: chat-template think close for P1b, whole-integer BPE rivals, E0 campaign wiring."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from rc.gen import align
from rc.run import prompts, score

ROOT = Path(__file__).resolve().parents[1]
OLMO_MODELS = (
    "olmo3-7b-think-sft",
    "olmo3-7b-think-dpo",
    "olmo3-7b-think",
)
CAMPAIGNS = (
    ROOT / "configs" / "campaigns" / "e0_olmo_sft.yaml",
    ROOT / "configs" / "campaigns" / "e0_olmo_dpo.yaml",
    ROOT / "configs" / "campaigns" / "e0_olmo_rlvr.yaml",
)


def _olmo_tok(name: str):
    path = ROOT / "configs" / "models" / f"{name}.yaml"
    try:
        return align.load_tokenizer(str(path), local_only=True)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"{name} tokenizer not in local HF cache: {exc}")


@pytest.mark.parametrize("name", OLMO_MODELS)
def test_olmo_chat_template_always_opens_think(name):
    tok = _olmo_tok(name)
    text = tok.apply_chat_template(
        [{"role": "user", "content": "Say 2"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    assert text.rstrip().endswith("<think>")
    assert prompts._ends_with_open_think(text)


@pytest.mark.parametrize("name", OLMO_MODELS)
def test_olmo_p1b_closes_think_then_answer(name):
    tok = _olmo_tok(name)
    text = prompts.render(tok, "print(1)", prompt_id="P1b")
    assert "<think></think>" in text.replace("\n", "") or "</think>\nAnswer: " in text
    assert text.endswith(prompts.PREFILL)
    assert "</think>" in text
    ids = prompts.encode(tok, text)
    # Last prompt token is the end of the Answer: prefill (pos_pre_answer).
    assert tok.decode([ids[-1]]).strip() in ("Answer", ":", "Answer:") or text.endswith("Answer: ")


@pytest.mark.parametrize("name", OLMO_MODELS)
@pytest.mark.parametrize("number,n_tokens", [("40", 1), ("75", 1), ("100", 1), ("225", 1), ("7", 1)])
def test_olmo_whole_integer_bpe(name, number, n_tokens):
    tok = _olmo_tok(name)
    ids = tok(number, add_special_tokens=False)["input_ids"]
    assert len(ids) == n_tokens, (name, number, ids, [tok.decode([i]) for i in ids])
    assert tok.decode(ids) == number


@pytest.mark.parametrize("name", OLMO_MODELS)
def test_olmo_rival_ids_keep_multi_digit_as_single_token(name):
    tok = _olmo_tok(name)
    rivals = {"none": 40, "wrong_key": 75, "prior": 100}
    ids = score.rival_ids(tok, rivals)
    for label, value in rivals.items():
        answer_ids = ids[label]
        # Strip end-of-turn; the value itself must be one BPE token.
        value_ids = tok(str(value), add_special_tokens=False)["input_ids"]
        assert len(value_ids) == 1
        assert answer_ids[: len(value_ids)] == value_ids


def test_olmo_e0_campaigns_use_p1b_tier1_short_and_g0v2():
    assert (ROOT / "docs" / "olmo_direct.md").is_file()
    for path in CAMPAIGNS:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert cfg["prompt_id"] == "P1b"
        assert cfg["gen_config"].endswith("tier1_short.yaml")
        assert cfg["requires_freeze"] == "G0-v2"
        assert cfg["enable_thinking"] is False
        assert cfg["model"].startswith("olmo3-7b-think")
