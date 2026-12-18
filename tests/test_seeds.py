"""set_all makes small random torch ops reproducible and switches on deterministic settings."""
from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")

from rc.common.seeds import set_all  # noqa: E402

ENV_KEYS = ("CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


@pytest.fixture(autouse=True)
def _restore_global_state(monkeypatch):
    for key in ENV_KEYS:
        monkeypatch.setenv(key, "unset-by-test")
    threads = torch.get_num_threads()
    yield
    torch.use_deterministic_algorithms(False)
    torch.set_num_threads(threads)


def random_op():
    a = torch.randn(16, 32)
    w = torch.nn.Linear(32, 8)
    return torch.softmax(w(a) @ torch.rand(8, 4), dim=-1)


def test_two_runs_identical():
    set_all(1234)
    first = random_op()
    set_all(1234)
    second = random_op()
    assert torch.equal(first, second)


def test_different_seeds_differ():
    set_all(1)
    first = random_op()
    set_all(2)
    assert not torch.equal(first, random_op())


def test_deterministic_settings():
    set_all(0)
    assert torch.are_deterministic_algorithms_enabled()
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    if not torch.cuda.is_available():
        assert os.environ["OMP_NUM_THREADS"] == "1" and os.environ["MKL_NUM_THREADS"] == "1"
        assert torch.get_num_threads() == 1
