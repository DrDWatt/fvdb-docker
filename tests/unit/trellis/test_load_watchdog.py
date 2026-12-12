"""TRELLIS.2 service (:8013): a model load that never returns must not block the GPU slot forever.

2026-12-11: job 126ca281 sat at "Loading TRELLIS.2 model" from 18:39 UTC for 4+ hours and the next
reconstruction waited behind it ("Waiting for GPU"). The load now has a watchdog: the job fails with a
clear message, queued jobs fail too, /health turns 503 and the service restarts itself.
"""
import asyncio
import threading
import time

import pytest
from fastapi.testclient import TestClient

from support.wait import wait_for


def _status(client, job_id):
    return client.get(f"/jobs/{job_id}").json()


def test_hung_model_load_fails_jobs_and_marks_service_unhealthy(ts, png, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(ts, "load_pipeline", lambda: release.wait(10) and False)  # hangs like 2026-12-11
    with TestClient(ts.app) as client:
        assert client.get("/health").json()["load_timeout_minutes"] == pytest.approx(0.3 / 60)
        first = client.post("/reconstruct", files={"image": ("a.png", png, "image/png")}).json()["job_id"]
        second = client.post("/reconstruct", files={"image": ("b.png", png, "image/png")}).json()["job_id"]
        wait_for(lambda: _status(client, first)["status"] == "failed", 5)
        job = _status(client, first)
        assert "did not finish" in job["error"] and "restarts itself" in job["error"]
        # the job queued behind it is failed (not left "Waiting for GPU" forever)
        wait_for(lambda: _status(client, second)["status"] == "failed", 5)
        assert "resubmit" in _status(client, second)["error"]
        health = client.get("/health")
        assert health.status_code == 503 and health.json()["status"] == "unhealthy"
        # new work fails fast instead of queueing behind the stuck load
        third = client.post("/reconstruct", files={"image": ("c.png", png, "image/png")}).json()["job_id"]
        wait_for(lambda: _status(client, third)["status"] == "failed", 5)
        release.set()


def test_a_normal_load_is_not_affected_by_the_watchdog(ts, png, monkeypatch):
    monkeypatch.setattr(ts, "LOAD_TIMEOUT_SECONDS", 5)
    monkeypatch.setattr(ts, "load_pipeline", lambda: (time.sleep(0.2), False)[1])  # finishes in time, no pipeline
    with TestClient(ts.app) as client:
        job_id = client.post("/reconstruct", files={"image": ("a.png", png, "image/png")}).json()["job_id"]
        wait_for(lambda: _status(client, job_id)["status"] == "failed", 5)
        assert _status(client, job_id)["error"] == "TRELLIS.2 pipeline not available"
        assert client.get("/health").status_code == 200 and ts.service_wedged is None


def test_wedged_exit_is_scheduled_for_docker_restart(ts, monkeypatch):
    calls = []

    async def scenario():
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(loop, "call_later", lambda delay, fn, *a: calls.append((delay, fn, a)))
        monkeypatch.setattr(ts, "WEDGED_EXIT_DELAY_SECONDS", 15)
        ts.reconstruction_jobs["j1"] = {"job_id": "j1", "status": "loading_model"}
        ts._mark_wedged("j1", "hung")

    asyncio.run(scenario())
    assert calls and calls[0][0] == 15 and calls[0][1] is ts.os._exit and calls[0][2] == (1,)
    assert ts.reconstruction_jobs["j1"]["status"] == "failed" and ts.service_wedged == "hung"
