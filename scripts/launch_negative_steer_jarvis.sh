#!/usr/bin/env bash
# Negative-dose steering — scaffolding launcher. DO NOT start until PI authorises.
# Budget ceiling ₹40.
set -euo pipefail
echo "Negative steering GPU launcher scaffolding."
echo "Spec: research/p1/NEGATIVE_STEERING_SPEC.md"
echo "CPU dry-run: uv run python -m rc.exp.phase1.negative_steer_cli dry-run"
echo "Refusing automatic GPU start from this stub."
exit 2
