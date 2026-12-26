"""One embryo's readings, as the embryo's panel reads them.

`GET /api/sessions/{sid}/embryos/{eid}/readings` is the embryo's part of the
session payload (a strip per standing question); with `?question=` it is that
question's readings in full, read when a list of them is opened: the stage's
from predictions.jsonl and its trace files, every other question's from the
run's lines of investigations.jsonl. A reading that failed is among them as a
failure. The model's own statement of confidence is never sent.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from gently.core.file_store import FileStore
from gently.harness import questions
from gently.settings import settings
from gently.ui.web import auth
from gently.ui.web.routes import sessions as sessions_routes

pytest.importorskip("tifffile")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import seed_demo_session  # noqa: E402


@pytest.fixture
def seeded(tmp_path):
    """The demo session: e01 staged (and asked one thing once), e02 a reporter."""
    store = FileStore(tmp_path)
    original = settings.storage
    object.__setattr__(settings, "storage", dataclasses.replace(original, base_path=tmp_path))
    try:
        sid = seed_demo_session.seed(store, n_embryos=2, n_timepoints=4, seed_val=7)
    finally:
        object.__setattr__(settings, "storage", original)
    server = MagicMock()
    server.agent_bridge.agent.store = store
    server.agent_bridge.agent.session_id = None
    app = FastAPI()
    app.include_router(sessions_routes.create_router(server))
    app.dependency_overrides[auth.require_control] = lambda: True
    return store, sid, TestClient(app)


def test_the_embryos_part_of_the_session_is_its_strips_and_what_was_asked_once(seeded):
    _store, sid, client = seeded
    got = client.get(f"/api/sessions/{sid}/embryos/e01/readings").json()
    assert set(got) == {"embryo_id", "stage", "questions", "investigations", "stage_ontology"}
    (stage,) = got["questions"]
    assert stage["name"] == "stage" and len(stage["readings"]) == 4
    # A strip is drawn from the answers alone: the rest waits to be opened.
    assert set(stage["readings"][0]) == {"timepoint", "answer"}
    assert [r["question"] for r in got["investigations"]] == ["ask"]

    assert client.get(f"/api/sessions/{sid}/embryos/nobody/readings").status_code == 404
    assert client.get("/api/sessions/nothing/embryos/e01/readings").status_code == 404


def test_a_questions_readings_come_in_full_with_a_failure_as_a_failure(seeded):
    store, sid, client = seeded
    store.append_investigation(
        sid,
        "e02",
        questions.reading(
            "reporter_signal",
            answer=None,
            timepoint=4,
            by="run",
            status="failed",
            stated_confidence=0.9,
            trace={"error": "the model did not answer"},
        ),
    )
    got = client.get(f"/api/sessions/{sid}/embryos/e02/readings?question=reporter_signal").json()
    readings = got["readings"]
    assert [r["timepoint"] for r in readings] == [0, 1, 2, 3, 4]
    assert readings[0]["status"] == "ok" and readings[0]["reasoning"].startswith("Signal in")
    assert readings[0]["trace"] == {"detector": "dopaminergic_signal"}
    assert readings[4]["status"] == "failed" and readings[4]["answer"] is None
    assert readings[4]["trace"]["error"] == "the model did not answer"
    assert "confidence" not in json.dumps(readings)
    # It is read for nothing else: another question has no readings of its own.
    other = client.get(f"/api/sessions/{sid}/embryos/e02/readings?question=stage").json()
    assert other["readings"] == []


def test_the_stages_readings_are_its_predictions_each_with_its_trace(seeded):
    store, sid, client = seeded
    # The seed keeps a stage reading as the run does: the row, and the trace file.
    (store._trace_dir(sid, "e01") / "t0000.json").unlink()
    # A row from before readings: its own latency and features, a confidence, no trace.
    store.store_prediction(
        run_id=1,
        session_id=sid,
        embryo_id="e01",
        timepoint=4,
        predicted_stage="comma",
        confidence=0.9,
        reasoning="An older row.",
        execution_time_ms=1500.0,
        observed_features={"cells": 12},
    )
    got = client.get(f"/api/sessions/{sid}/embryos/e01/readings?question=stage").json()
    readings = got["readings"]
    assert [r["timepoint"] for r in readings] == [0, 1, 2, 3, 4]
    assert all(r["status"] == "ok" and r["by"] == "run" and r["reasoning"] for r in readings)
    kept = readings[3]["trace"]
    assert kept["model"] == "seeded-model" and kept["cost_usd"] > 0 and kept["latency_s"] > 0
    # With no trace file, nothing is made up; an older row says what it kept of the cost.
    assert readings[0]["trace"] == {}
    assert readings[4]["trace"] == {"latency_s": 1.5}
    assert readings[4]["details"] == {"observed_features": {"cells": 12}}
    assert "confidence" not in json.dumps(readings)
    # What was asked once is not a standing question's reading.
    assert all(r["question"] == "stage" for r in readings)
