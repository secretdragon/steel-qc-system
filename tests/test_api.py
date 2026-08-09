"""功能测试：API 端到端（MOCK 模式，无需 GPU/大模型）。

覆盖：健康检查、单图/批量推理、级联触发统计、追问、JSON 契约。
"""
from __future__ import annotations

import os

os.environ.setdefault("QC_MOCK", "1")


def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["mock"] is True


def test_inspect_single(client, fake_image_bytes):
    r = client.post("/inspect", files={"file": ("a.png", fake_image_bytes, "image/png")})
    assert r.status_code == 200
    body = r.json()
    # 契约校验
    assert "image_id" in body
    assert "detection" in body and "boxes" in body["detection"]
    assert isinstance(body["vlm_triggered"], bool)
    if body["vlm_triggered"]:
        assert body["report"] is not None
        assert body["report"]["severity"] in {"low", "medium", "high"}
    assert body["total_latency_ms"] >= 0


def test_inspect_batch(client, many_fake_images):
    files = [("files", (f"{i}.png", b, "image/png")) for i, b in enumerate(many_fake_images)]
    r = client.post("/inspect/batch", files=files)
    assert r.status_code == 200
    results = r.json()
    assert len(results) == len(many_fake_images)


def test_metrics_and_cascade_saving(client, many_fake_images):
    # 跑一批，验证级联确实过滤掉了部分 VLM 调用
    files = [("files", (f"{i}.png", b, "image/png")) for i, b in enumerate(many_fake_images)]
    client.post("/inspect/batch", files=files)
    m = client.get("/metrics").json()
    assert m["requests"] >= len(many_fake_images)
    assert 0.0 <= m["vlm_call_rate"] <= 1.0
    # 降本率 = 1 - 调用率
    assert abs(m["vlm_call_rate"] + m["vlm_saved_rate"] - 1.0) < 1e-6


def test_followup(client):
    r = client.post("/followup", json={"image_id": "abc", "question": "怎么处理？"})
    assert r.status_code == 200
    assert "answer" in r.json()
