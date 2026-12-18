"""GPU smoke for Qwen3-0.6B: load, one P1b generation, one hook.

``make test-gpu`` runs these when CUDA is available. Without CUDA they skip cleanly so the
Olmo-weight tests are not the only gpu-marked suite.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.gpu


def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")


@pytest.fixture(scope="module")
def qwen06():
    """Load Qwen3-0.6B on CUDA (local cache)."""
    _require_cuda()
    from rc.run import model as run_model

    try:
        cfg = run_model.load_cfg("qwen3-0.6b", device="cuda", dtype="float16")
        return run_model.load(cfg, local_files_only=True)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Qwen3-0.6B not loadable from local cache: {exc}")


def test_gpu_qwen06_loads(qwen06):
    """Checks: model lands on CUDA with the expected depth and width."""
    assert str(qwen06.device).startswith("cuda")
    assert qwen06.n_layers == 28
    assert qwen06.d_model == 1024


def test_gpu_qwen06_p1b_generation(qwen06):
    """Checks: one greedy generation under P1b yields token ids after the Answer: prefill."""
    from rc.run import generate, prompts

    item = prompts.FAKE_ITEMS[0]
    built = prompts.build(qwen06, item, prompt_id="P1b")
    assert built.text.endswith(prompts.PREFILL)
    gen = generate.generate(qwen06, built.ids, item.rivals, max_new_tokens=8)
    assert isinstance(gen.token_ids, list)
    assert gen.label in (*item.rivals, generate.OTHER_INTEGER, generate.FORMAT_FAILURE)


def test_gpu_qwen06_one_hook(qwen06):
    """Checks: a residual capture hook at layer 0 returns a tensor on the prompt length."""
    from rc.run import hooks, prompts

    item = prompts.FAKE_ITEMS[1]
    ids = prompts.build(qwen06, item, prompt_id="P1b").ids
    store: dict = {}
    with hooks.capture(qwen06, "resid", [0], store, positions=[len(ids) - 1]):
        import torch as T

        qwen06.model(input_ids=T.tensor([ids], device=qwen06.device))
    key = ("resid", 0)
    assert key in store
    acts = store[key]
    assert acts.shape[-1] == qwen06.d_model
