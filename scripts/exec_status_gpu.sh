#!/usr/bin/env bash
# Scoring entry point. Stage 1 downloads pinned revisions from the Hub.
exec bash "$(cd "$(dirname "$0")" && pwd)/run_exec_status_stage1.sh"
