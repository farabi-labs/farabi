"""Tests for schema-versioned JSONL EventEmitter."""

from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path

from farabi.core.events import EventEmitter


def test_event_emitter_writes_schema_versioned_jsonl(tmp_path: Path) -> None:
    log_path = tmp_path / "runs" / "events.jsonl"
    emitter = EventEmitter(log_path)

    emitter.emit("run_started", {"graph": "baseline", "seed": 42})
    emitter.emit("step_metrics", {"step": 1, "loss": 2.5})

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2

    first = json.loads(lines[0])
    second = json.loads(lines[1])

    assert first["schema_version"] == 1
    assert first["type"] == "run_started"
    assert first["payload"] == {"graph": "baseline", "seed": 42}
    datetime.fromisoformat(first["ts"])

    assert second["schema_version"] == 1
    assert second["type"] == "step_metrics"
    assert second["payload"] == {"step": 1, "loss": 2.5}
    datetime.fromisoformat(second["ts"])


def test_event_emitter_is_thread_safe(tmp_path: Path) -> None:
    log_path = tmp_path / "concurrent.jsonl"
    emitter = EventEmitter(log_path)

    def _worker(worker_id: int) -> None:
        for i in range(25):
            emitter.emit("tick", {"worker": worker_id, "i": i})

    threads = [threading.Thread(target=_worker, args=(w,)) for w in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 100
    parsed = [json.loads(line) for line in lines]
    assert all(rec["schema_version"] == 1 and rec["type"] == "tick" for rec in parsed)


def test_event_emitter_rejects_nan_and_inf(tmp_path: Path) -> None:
    import pytest

    log_path = tmp_path / "bad.jsonl"
    emitter = EventEmitter(log_path)

    for bad_value in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            emitter.emit("step_metrics", {"step": 1, "loss": bad_value})

    assert not log_path.exists()
