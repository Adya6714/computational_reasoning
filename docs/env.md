# Environment

The environment is managed with [uv](https://docs.astral.sh/uv/). `pyproject.toml` lists dependencies without version pins; `uv.lock` is the pin. Every run manifest records the sha256 of `uv.lock` and the installed library versions.

Set up with:

```
uv sync --dev
```

## Resolved versions (uv.lock, 7 December 2026)

| Package | Version |
|---|---|
| python | 3.11.17 (pinned to 3.11 in `.python-version`) |
| torch | 2.15.0 |
| transformers | 5.26.0 |
| peft | 0.22.0 |
| pydantic | 2.14.4 |

Resolved with uv 0.13.5 on macOS (Apple silicon).

## GPU extra

`vllm` is meant to be an optional `gpu` extra (`uv sync --extra gpu`) for Linux GPU machines. It is not in `pyproject.toml` yet: on macOS uv could only find an old source release (0.2.5) that needs CUDA to build, so the lock failed. It will be added from a Linux GPU machine when it is needed.
