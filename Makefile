.PHONY: test test-heavy test-gpu lint rehearse preflight gpu-preflight

test:
	uv run pytest -q -n auto -m "not gpu and not heavy" --ignore=tests/heavy

test-heavy:
	uv run pytest -q tests/heavy -m heavy

test-gpu:
	uv run pytest -q -m gpu

lint:
	uv run ruff check rc tests && uv run mypy rc --ignore-missing-imports

rehearse:
	bash scripts/rehearse_local.sh

preflight:
	bash scripts/preflight.sh

gpu-preflight:
	bash scripts/gpu_preflight.sh
