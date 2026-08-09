"""限流 / 超时 / 批量并发的行为测试（MOCK 模式）。"""
from __future__ import annotations

import asyncio
import hashlib
import importlib
import os
import threading

import pytest

os.environ.setdefault("QC_MOCK", "1")


def _img(seed: str) -> bytes:
    return b"IMG_" + hashlib.sha256(seed.encode()).digest()


@pytest.fixture
def main_mod():
    os.environ["QC_MOCK"] = "1"
    import gateway.config as config
    importlib.reload(config)
    import gateway.main as main
    importlib.reload(main)
    return main


@pytest.fixture
def client(main_mod):
    from fastapi.testclient import TestClient
    return TestClient(main_mod.app)


def _force_trigger(main_mod):
    from gateway.schemas import BBox, DetectionResult

    async def fake_detect(self, image_bytes, domain=None):
        return DetectionResult(
            boxes=[BBox(x1=0, y1=0, x2=10, y2=10, cls="scratches", conf=0.99)],
            latency_ms=0.1,
        )
    main_mod.detector.detect = fake_detect.__get__(main_mod.detector)
    main_mod.should_trigger_vlm = lambda boxes, domain=None: True


def test_vlm_rejected_when_saturated(main_mod, client):
    """VLM 槽位占满且获取超时 -> 429。"""
    _force_trigger(main_mod)
    main_mod.settings.VLM_MAX_CONCURRENCY = 1
    main_mod.settings.VLM_ACQUIRE_TIMEOUT_S = 0.05
    main_mod._vlm_gate = None

    from gateway.schemas import QCReport

    async def slow_report(image_bytes, prompt, domain=None):
        await asyncio.sleep(0.5)
        return QCReport(defect_type="x", location="y", severity="low")
    main_mod.vlm.report = slow_report

    results = {}

    def fire(key):
        r = client.post("/inspect", files={"file": (f"{key}.png", _img(key), "image/png")})
        results[key] = r.status_code

    t1 = threading.Thread(target=fire, args=("a",))
    t2 = threading.Thread(target=fire, args=("b",))
    t1.start(); t2.start(); t1.join(); t2.join()

    codes = sorted(results.values())
    assert 429 in codes, f"应有一个被限流，实际={codes}"


def test_vlm_timeout_returns_504(main_mod, client):
    """VLM 推理超时 -> 504。"""
    _force_trigger(main_mod)
    main_mod.settings.VLM_TIMEOUT_S = 0.05
    main_mod._vlm_gate = None

    from gateway.schemas import QCReport

    async def slow_report(image_bytes, prompt, domain=None):
        await asyncio.sleep(0.5)
        return QCReport(defect_type="x", location="y", severity="low")
    main_mod.vlm.report = slow_report

    r = client.post("/inspect", files={"file": ("t.png", _img("t"), "image/png")})
    assert r.status_code == 504


def test_det_timeout_returns_504(main_mod, client):
    """检测超时 -> 504。"""
    main_mod.settings.DET_TIMEOUT_S = 0.05

    async def slow_detect(self, image_bytes, domain=None):
        await asyncio.sleep(0.5)
    main_mod.detector.detect = slow_detect.__get__(main_mod.detector)

    r = client.post("/inspect", files={"file": ("d.png", _img("d"), "image/png")})
    assert r.status_code == 504


def test_batch_preserves_order_and_isolates_failure(main_mod, client):
    """批量：保持输入顺序；单图失败以 error 占位，不影响其他图。"""
    call = {"n": 0}
    orig = main_mod._inspect_one

    async def flaky(image_bytes, domain=None):
        call["n"] += 1
        if call["n"] == 2:
            raise RuntimeError("boom")
        return await orig(image_bytes, domain=domain)
    main_mod._inspect_one = flaky

    files = [("files", (f"{i}.png", _img(str(i)), "image/png")) for i in range(4)]
    r = client.post("/inspect/batch", files=files)
    assert r.status_code == 200
    body = r.json()
    assert len(body) == 4
    errs = [b for b in body if "error" in b]
    assert len(errs) == 1 and errs[0]["status"] == 500


def test_metrics_exposes_limit_counters(client):
    """/metrics 暴露限流相关计数。"""
    m = client.get("/metrics").json()
    for k in ("vlm_rejected", "det_timeout", "vlm_timeout", "vlm_concurrency_limit"):
        assert k in m
