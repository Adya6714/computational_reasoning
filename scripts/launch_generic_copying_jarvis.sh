#!/usr/bin/env bash
# Generic copying control — scaffolding launcher. DO NOT start until PI authorises.
# Budget ceiling ₹40. Reuses jl patterns; not wired to a full remote runner yet.
set -euo pipefail
echo "Generic copying GPU launcher scaffolding."
echo "Spec: research/p1/GENERIC_COPYING_SPEC.md"
echo "CPU dry-run: uv run python -m rc.exp.phase1.generic_copying_cli dry-run"
echo "Refusing automatic GPU start from this stub."
exit 2
