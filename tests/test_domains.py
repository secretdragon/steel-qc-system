"""业务域切换功能测试（MOCK 模式）。"""
from __future__ import annotations

import os

os.environ.setdefault("QC_MOCK", "1")

import pytest

from domains import get_domain, list_domains
from gateway.config import settings


def test_list_domains():
    assert "steel" in list_domains()
    assert "road" in list_domains()


def test_get_domain_invalid():
    with pytest.raises(ValueError, match="未知业务域"):
        get_domain("ship")


def test_healthz_lists_domains(client):
    r = client.get("/healthz")
    body = r.json()
    assert "domains" in body
    assert "road" in body["domains"]
    assert body["default_domain"] == settings.DEFAULT_DOMAIN


def test_inspect_steel_default(client, fake_image_bytes):
    r = client.post(
        "/inspect",
        files={"file": ("a.png", fake_image_bytes, "image/png")},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["domain"] == settings.DEFAULT_DOMAIN
    assert body["detection"]["boxes"][0]["cls"] in get_domain("steel").classes


def test_inspect_road_domain(client, fake_image_bytes):
    r = client.post(
        "/inspect",
        params={"domain": "road"},
        files={"file": ("a.png", fake_image_bytes, "image/png")},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["domain"] == "road"
    assert body["detection"]["boxes"][0]["cls"] in get_domain("road").classes
    if body["vlm_triggered"]:
        assert body["report"]["defect_type"] in {
            t[0] for t in get_domain("road").defect_kb.values()
        }


def test_inspect_bad_domain(client, fake_image_bytes):
    r = client.post(
        "/inspect",
        params={"domain": "invalid"},
        files={"file": ("a.png", fake_image_bytes, "image/png")},
    )
    assert r.status_code == 400


def test_cascade_prompt_road():
    from gateway.cascade import build_prompt
    from gateway.schemas import BBox

    box = BBox(x1=0, y1=0, x2=50, y2=50,
               cls="longitudinal_crack", conf=0.9)
    prompt = build_prompt([box], box, domain="road")
    assert "道路" in prompt
    assert "longitudinal_crack" in prompt
