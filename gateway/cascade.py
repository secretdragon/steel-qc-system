"""级联触发逻辑：决定一张图的检测结果是否值得上送 VLM。

这是“提速+降本”的核心：感知层高速过滤，只有命中条件的才调用昂贵的 VLM。
支持按业务域（steel / road）切换专家话术与触发规则。
"""
from __future__ import annotations

from domains.registry import DomainConfig, get_domain

from .config import settings
from .schemas import BBox


def _trigger_classes(cfg: DomainConfig) -> list[str]:
    """全局 VLM_TRIGGER_CLASSES 优先；未配置则用当前域全部类别。"""
    if settings.VLM_TRIGGER_CLASSES:
        return settings.VLM_TRIGGER_CLASSES
    return list(cfg.classes)


def should_trigger_vlm(boxes: list[BBox], domain: str | None = None) -> bool:
    """命中规则：存在置信度 >= 阈值 且类别在关注列表内的缺陷框。"""
    cfg = get_domain(domain or settings.DEFAULT_DOMAIN)
    allowed = set(_trigger_classes(cfg))
    for b in boxes:
        if b.conf < settings.CONF_THRESHOLD:
            continue
        if b.cls not in allowed:
            continue
        return True
    return False


def select_roi(boxes: list[BBox], domain: str | None = None) -> BBox | None:
    """选最高置信度的缺陷框作为送 VLM 的 ROI 上下文。"""
    cfg = get_domain(domain or settings.DEFAULT_DOMAIN)
    allowed = set(_trigger_classes(cfg))
    cand = [b for b in boxes if b.conf >= settings.CONF_THRESHOLD and b.cls in allowed]
    return max(cand, key=lambda b: b.conf) if cand else None


def build_prompt(boxes: list[BBox], roi: BBox | None,
                 domain: str | None = None) -> str:
    """把检测结果拼成上下文，引导 VLM 聚焦并强制 JSON 输出。"""
    cfg = get_domain(domain or settings.DEFAULT_DOMAIN)
    det_summary = "; ".join(
        f"{b.cls}(conf={b.conf:.2f}, box=[{b.x1:.0f},{b.y1:.0f},{b.x2:.0f},{b.y2:.0f}])"
        for b in boxes
    ) or "无明显病害"
    focus = f"重点分析：{roi.cls}" if roi else ""
    return (
        f"你是{cfg.expert_role}。以下是检测器给出的候选：\n"
        f"{det_summary}\n{focus}\n"
        "请结合图像输出 JSON，字段："
        '{"defect_type","location","severity"(low/medium/high),"cause","suggestion"}。'
        "只输出 JSON，不要多余文字。"
    )
