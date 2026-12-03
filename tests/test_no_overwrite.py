"""Guard: completed runs and existing run IDs must never be overwritten."""

from __future__ import annotations

from pathlib import Path

import pytest

from rc.store.runs import append_event, create_run, mark_complete


def test_create_run_twice_raises(tmp_path: Path) -> None:
    create_run(tmp_path, "run-a")
    with pytest.raises(FileExistsError, match="run ID already exists: never overwrite a run"):
        create_run(tmp_path, "run-a")


def test_append_after_complete_raises(tmp_path: Path) -> None:
    run_dir = create_run(tmp_path, "run-b")
    append_event(run_dir, {"n": 1})
    mark_complete(run_dir)
    with pytest.raises(RuntimeError):
        append_event(run_dir, {"n": 2})


def test_completed_events_unchanged_after_failed_attempts(tmp_path: Path) -> None:
    run_dir = create_run(tmp_path, "run-c")
    append_event(run_dir, {"n": 1})
    append_event(run_dir, {"n": 2})
    mark_complete(run_dir)
    events_path = run_dir / "events.jsonl"
    before = events_path.read_bytes()

    with pytest.raises(FileExistsError):
        create_run(tmp_path, "run-c")
    with pytest.raises(RuntimeError):
        append_event(run_dir, {"n": 3})

    assert events_path.read_bytes() == before
