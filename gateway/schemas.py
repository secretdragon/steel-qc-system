"""API 数据契约（Pydantic）。功能测试据此校验。"""
from __future__ import annotations

from pydantic import BaseModel, Field


class BBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    cls: str
    conf: float = Field(ge=0.0, le=1.0)


class DetectionResult(BaseModel):
    boxes: list[BBox] = []
    latency_ms: float = 0.0


class QCReport(BaseModel):
    """Qwen3-VL 输出的结构化质检报告。"""
    defect_type: str
    location: str
    severity: str          # low / medium / high
    cause: str = ""
    suggestion: str = ""


class InspectResponse(BaseModel):
    image_id: str
    domain: str = "steel"
    detection: DetectionResult
    vlm_triggered: bool
    report: QCReport | None = None
    total_latency_ms: float = 0.0


class FollowupRequest(BaseModel):
    image_id: str
    question: str
