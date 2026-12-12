"""Fixtures for the TRELLIS.2 service (:8013), run in-process with the pipeline faked (no torch / GPU).

Each test gets a freshly imported trellis_service with temporary output/cache dirs, a 0.3 s model-load
watchdog, a fast memory-guard poll, and the self-restart exit disabled.
"""
import importlib
import io
import sys

import pytest
from PIL import Image


@pytest.fixture
def ts(tmp_path, monkeypatch):
    for name in ("outputs", "cache", "model_cache"):
        (tmp_path / name).mkdir()
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("MODEL_CACHE", str(tmp_path / "model_cache"))
    monkeypatch.setenv("TRELLIS_MIN_FREE_GB", "0")
    monkeypatch.setenv("TRELLIS_LOAD_TIMEOUT_MINUTES", str(0.3 / 60))  # 0.3 s
    monkeypatch.setenv("TRELLIS_WEDGED_EXIT_DELAY_SECONDS", "-1")       # never exit the test process
    monkeypatch.setenv("TRELLIS_MEMORY_GUARD_INTERVAL", "0.02")
    sys.modules.pop("trellis_service", None)
    module = importlib.import_module("trellis_service")
    yield module
    sys.modules.pop("trellis_service", None)


@pytest.fixture
def png():
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (200, 50, 50)).save(buf, format="PNG")
    return buf.getvalue()
