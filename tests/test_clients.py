"""功能测试：客户端 MOCK 行为与 JSON 解析容错。"""
from __future__ import annotations

import asyncio
import os

os.environ.setdefault("QC_MOCK", "1")

import pytest

from gateway.clients import DetectorClient, VLMClient, parse_report_json
from gateway.schemas import QCReport


def test_detector_mock_deterministic():
    det = DetectorClient()
    img = b"same-bytes"
    r1 = asyncio.run(det.detect(img))
    r2 = asyncio.run(det.detect(img))
    assert r1.boxes[0].cls == r2.boxes[0].cls
    assert 0.0 <= r1.boxes[0].conf <= 1.0


def test_vlm_mock_returns_valid_report():
    vlm = VLMClient()
    rep = asyncio.run(vlm.report(b"img", "prompt"))
    assert isinstance(rep, QCReport)
    assert rep.severity in {"low", "medium", "high"}


def test_parse_report_json_with_surrounding_text():
    text = '解析结果如下：{"defect_type":"scratches","location":"中部","severity":"high"} 完毕'
    rep = parse_report_json(text)
    assert rep.defect_type == "scratches"
    assert rep.severity == "high"


def test_parse_report_json_invalid_raises():
    with pytest.raises(ValueError):
        parse_report_json("没有任何 JSON 内容")
