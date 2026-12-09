"""P1b prefill: rendered text, token positions, teacher-forced scoring includes the prefill."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from rc.run import prompts

ROOT = Path(__file__).resolve().parents[1]


def test_prompt_v2_yaml_matches_runtime():
    doc = yaml.safe_load((ROOT / "prereg" / "prompt_v2.yaml").read_text(encoding="utf-8"))
    assert doc["status"] == "proposed"
    assert doc["prompt_id"] == "P1b"
    assert doc["assistant_prefill"] == prompts.PREFILL
    assert "{program}" in doc["template"]


@pytest.fixture(scope="module")
def pythia():
    pytest.importorskip("torch")
    from rc.run import model as run_model

    try:
        return run_model.load("pythia-70m-deduped", local_files_only=True)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"pythia-70m-deduped not in local cache: {exc}")


def test_p1b_pos_pre_answer_is_last_prefill_token(pythia):
    item = prompts.FAKE_ITEMS[0]
    p1 = prompts.build(pythia, item, prompt_id="P1")
    p1b = prompts.build(pythia, item, prompt_id="P1b")
    assert p1b.text.endswith(prompts.PREFILL)
    assert p1b.ids == prompts.encode(pythia.tok, p1b.text)
    # pos_pre_answer = last prompt token after the shared prefill.
    assert len(p1b.ids) > len(p1.ids)
    assert p1b.ids[: len(p1.ids)] == p1.ids
    assert pythia.tok.decode(p1b.ids[len(p1.ids) :]).strip().startswith("Answer")


def test_p1b_scoring_includes_prefill(pythia):
    from rc.run import score

    item = prompts.FAKE_ITEMS[0]
    p1 = prompts.build(pythia, item, prompt_id="P1")
    p1b = prompts.build(pythia, item, prompt_id="P1b")
    assert len(p1b.ids) > len(p1.ids)
    rivals = {k: v for k, v in item.rivals.items()}
    logp = score.score(pythia, p1b.ids, rivals)
    assert set(logp) == set(rivals)
    assert all(isinstance(v, float) for v in logp.values())
