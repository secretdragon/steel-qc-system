"""功能测试：级联触发逻辑。

验证“提速+降本”的核心规则是否正确：
- 高置信度缺陷 -> 触发 VLM
- 低置信度 -> 不触发
- 类别白名单过滤
- ROI 选最高置信度
"""
from __future__ import annotations

import os

os.environ.setdefault("QC_MOCK", "1")

from gateway.cascade import build_prompt, select_roi, should_trigger_vlm
from gateway.config import settings
from gateway.schemas import BBox


def _box(cls="scratches", conf=0.9):
    return BBox(x1=0, y1=0, x2=50, y2=50, cls=cls, conf=conf)


def test_trigger_high_conf():
    assert should_trigger_vlm([_box(conf=0.9)]) is True


def test_no_trigger_low_conf():
    low = settings.CONF_THRESHOLD - 0.05
    assert should_trigger_vlm([_box(conf=max(low, 0.0))]) is False


def test_no_trigger_empty():
    assert should_trigger_vlm([]) is False


def test_class_whitelist(monkeypatch):
    monkeypatch.setattr(settings, "VLM_TRIGGER_CLASSES", ["scratches"])
    assert should_trigger_vlm([_box(cls="patches", conf=0.99)]) is False
    assert should_trigger_vlm([_box(cls="scratches", conf=0.99)]) is True


def test_select_roi_picks_max_conf():
    boxes = [_box(conf=0.4), _box(cls="patches", conf=0.95), _box(conf=0.6)]
    roi = select_roi(boxes)
    assert roi is not None and roi.conf == 0.95


def test_build_prompt_contains_json_contract():
    prompt = build_prompt([_box(conf=0.9)], _box(conf=0.9))
    assert "defect_type" in prompt and "severity" in prompt
    assert "JSON" in prompt
