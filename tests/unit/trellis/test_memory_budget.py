"""TRELLIS.2 service (:8013): stay inside a memory budget so a job can fail but never freeze the Spark.

2026-12-11: two TRELLIS jobs ran the GB10's unified memory out (kernel "NVRM: Out of memory" at 13:57 and
18:07) next to vLLM and the whole machine froze until a power cycle. Covered here (TRELLIS faked):
PyTorch allocator cap, the pre-generation headroom check, and the memory guard that kills the process.
"""
import sys
import time
import types

import pytest
from fastapi.testclient import TestClient

from support.wait import wait_for


class FakePipeline:
    def __init__(self, on_run=lambda: None):
        self.on_run = on_run

    def run(self, image, max_num_tokens):
        self.on_run()
        raise RuntimeError("fake pipeline: stop after the memory checks")


def test_safe_defaults_fit_next_to_vllm(ts):
    assert ts.PIPELINE_TYPE == "512" and ts.TEXTURE_SIZE == 2048
    assert ts.GPU_MEMORY_GB == 24 and ts.MEMORY_FLOOR_GB == 12 and ts.GENERATE_MIN_FREE_GB == 16


def test_pytorch_allocator_is_capped_to_the_budget(ts):
    calls = []
    cuda = types.SimpleNamespace(
        is_available=lambda: True,
        get_device_properties=lambda i: types.SimpleNamespace(total_memory=120 * 2**30),
        set_per_process_memory_fraction=lambda f, d: calls.append((f, d)))
    assert ts.apply_gpu_memory_cap(types.SimpleNamespace(cuda=cuda)) == pytest.approx(0.2)
    assert calls == [(pytest.approx(0.2), 0)]
    ts.GPU_MEMORY_GB = 0  # cap disabled
    assert ts.apply_gpu_memory_cap(types.SimpleNamespace(cuda=cuda)) is None and len(calls) == 1


def test_generation_refuses_to_start_without_headroom(ts, png, monkeypatch):
    ran = []
    monkeypatch.setattr(ts, "pipeline", FakePipeline(lambda: ran.append(1)))
    monkeypatch.setattr(ts, "load_pipeline", lambda: True)
    monkeypatch.setattr(ts, "available_memory_gb", lambda: 14.0)  # above the floor, below 16 GB headroom
    monkeypatch.setattr(ts, "_hard_exit", lambda code: pytest.fail("guard must not fire above the floor"))
    with TestClient(ts.app) as client:
        job_id = client.post("/reconstruct", files={"image": ("a.png", png, "image/png")}).json()["job_id"]
        wait_for(lambda: client.get(f"/jobs/{job_id}").json()["status"] == "failed", 5)
        assert "Not enough free memory to generate safely: 14 GB available, 16 GB required" in \
            client.get(f"/jobs/{job_id}").json()["error"]
    assert ran == []


def test_memory_guard_kills_the_process_before_unified_memory_runs_out(ts, png, monkeypatch):
    free = {"gb": 60.0}
    exits = []
    monkeypatch.setattr(ts, "available_memory_gb", lambda: free["gb"])
    monkeypatch.setattr(ts, "_hard_exit", lambda code: exits.append(code))
    monkeypatch.setattr(ts, "load_pipeline", lambda: True)

    def generation_eats_memory():
        free["gb"] = 9.0  # like 18:07: the job pushes the system toward exhaustion
        end = time.time() + 2
        while not exits and time.time() < end:  # the guard must react while the job is still running
            time.sleep(0.01)

    monkeypatch.setattr(ts, "pipeline", FakePipeline(generation_eats_memory))
    monkeypatch.setitem(sys.modules, "o_voxel", types.ModuleType("o_voxel"))  # imported by _generate
    with TestClient(ts.app) as client:
        job_id = client.post("/reconstruct", files={"image": ("a.png", png, "image/png")}).json()["job_id"]
        wait_for(lambda: exits == [137], 5)
        wait_for(lambda: "Stopped to protect the Spark: system memory fell to 9.0 GB"
                 in (client.get(f"/jobs/{job_id}").json()["error"] or ""), 5)


def test_memory_guard_stops_after_the_job(ts, monkeypatch):
    exits = []
    monkeypatch.setattr(ts, "_hard_exit", lambda code: exits.append(code))
    monkeypatch.setattr(ts, "available_memory_gb", lambda: 60.0)
    guard = ts.MemoryGuard({"job_id": "j", "current_step": "x"}).start()
    time.sleep(0.1)
    guard.stop()
    monkeypatch.setattr(ts, "available_memory_gb", lambda: 1.0)  # after the job: never fires
    time.sleep(0.1)
    assert exits == [] and not guard._thread.is_alive()
