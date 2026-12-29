""":8086 SAM3 load watchdog: a load that never returns must not block segmentation forever.

2026-12-28: load_sam3 hung in model.cuda(); the panel showed "Segmenting with SAM3..." and the next request queued
behind the load. Now the waiting requests get an error, /health turns 503 and the service exits to be restarted.
"""
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from support.wait import wait_for


def segment(client):
    return client.post("/segment/text", json={"prompt": "plate"}).json()


def test_hung_load_fails_all_waiting_requests_and_restarts(client, ss, monkeypatch):
    release, loads, exits = threading.Event(), [], []
    monkeypatch.setattr(ss, "sam3_checkpoint", lambda: "sam3.pt")
    monkeypatch.setattr(ss, "load_sam3", lambda checkpoint: loads.append(checkpoint) or release.wait(10))
    monkeypatch.setattr(ss, "SAM3_LOAD_TIMEOUT_SECONDS", 0.5)
    monkeypatch.setattr(ss, "SAM3_WEDGED_EXIT_DELAY_SECONDS", 0.05)
    monkeypatch.setattr(ss, "_hard_exit", exits.append)
    try:
        with ThreadPoolExecutor(2) as pool:
            first, second = pool.map(lambda _: segment(client), range(2))
        for answer in (first, second):
            assert answer["status"] == "error" and "restarting itself" in answer["error"]
        assert loads == ["sam3.pt"]                     # concurrent requests share one load
        health = client.get("/health")
        assert health.status_code == 503 and "SAM3 did not finish loading" in health.json()["error"]
        wait_for(lambda: exits == [1], 5)               # Docker's restart policy brings a clean process
        assert "restarting itself" in segment(client)["error"] and len(loads) == 1  # fails fast until then
    finally:
        release.set()


def test_slow_first_download_is_not_treated_as_a_hang(client, ss, sam3, monkeypatch):
    monkeypatch.setattr(ss, "SAM3_LOAD_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(ss, "sam3_checkpoint", lambda: time.sleep(0.6) or "sam3.pt")
    monkeypatch.setattr(ss, "_hard_exit", lambda code: pytest.fail("must not restart during a download"))
    assert "No frame captured" in segment(client)["error"]  # got past the load
    assert client.get("/health").status_code == 200


def test_failed_load_is_reported_and_can_be_retried(client, ss, sam3, monkeypatch):
    results = iter([False, True])
    monkeypatch.setattr(ss, "load_sam3", lambda checkpoint: next(results))
    assert segment(client)["error"] == "SAM3 model failed to load"
    assert "No frame captured" in segment(client)["error"]
    assert ss.sam3_wedged is None


def test_weights_in_the_image_are_used_without_hugging_face(ss, tmp_path, monkeypatch):
    monkeypatch.setattr(ss, "SAM3_MODEL_DIR", tmp_path)
    (tmp_path / "sam3.pt").write_bytes(b"weights")
    assert ss.sam3_checkpoint() == str(tmp_path / "sam3.pt")
