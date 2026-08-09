"""感知层 / 认知层客户端。

MOCK 模式下用确定性桩返回，使整个项目在无 Triton/vLLM/GPU 时也能跑通
功能测试与端到端流程，便于 CI 与本地验证。
支持 domain 参数在钢材 / 道路缝隙场景间切换。
"""
from __future__ import annotations

import hashlib
import json
import time

from domains.registry import DomainConfig, get_domain

from .config import settings
from .schemas import BBox, DetectionResult, QCReport

# 本地 TRT 按域缓存 engine（钢材 nc=6 / 道路 nc=4 输出维不同）
_trt_detectors: dict[str, object] = {}
_local_vlm = None


def _resolve_domain(domain: str | None) -> DomainConfig:
    return get_domain(domain or settings.DEFAULT_DOMAIN)


def _get_trt_detector(cfg: DomainConfig):
    key = cfg.key
    if key not in _trt_detectors:
        from .local_detector import TRTDetector
        _trt_detectors[key] = TRTDetector(
            cfg.local_engine_resolved(), imgsz=settings.DET_INPUT_SIZE)
    return _trt_detectors[key]


def _get_local_vlm():
    global _local_vlm
    if _local_vlm is None:
        from .local_vlm import LocalQwenVL
        _local_vlm = LocalQwenVL(
            settings.LOCAL_VLM_MODEL, settings.LOCAL_VLM_ADAPTER)
    return _local_vlm


# ----------------- 感知层（检测） -----------------
class DetectorClient:
    async def detect(self, image_bytes: bytes,
                     domain: str | None = None) -> DetectionResult:
        if settings.MOCK:
            return self._mock(image_bytes, domain)
        if settings.LOCAL:
            return await self._local(image_bytes, domain)
        return await self._triton(image_bytes, domain)

    def _mock(self, image_bytes: bytes, domain: str | None) -> DetectionResult:
        cfg = _resolve_domain(domain)
        h = int(hashlib.sha256(image_bytes).hexdigest(), 16)
        cls = cfg.classes[h % len(cfg.classes)]
        conf = 0.30 + (h % 70) / 100.0  # 0.30~0.99
        box = BBox(x1=10, y1=10, x2=200, y2=200, cls=cls, conf=round(conf, 2))
        return DetectionResult(boxes=[box], latency_ms=1.0)

    async def _local(self, image_bytes: bytes,
                     domain: str | None) -> DetectionResult:
        import asyncio
        import time as _time

        import cv2
        import numpy as np

        from .detection_postproc import decode, letterbox

        cfg = _resolve_domain(domain)

        def _run() -> DetectionResult:
            arr = np.frombuffer(image_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("无法解码图像字节")
            oh, ow = img.shape[:2]
            chw, ratio, pad = letterbox(img, settings.DET_INPUT_SIZE)
            t0 = _time.perf_counter()
            raw = _get_trt_detector(cfg).infer(chw)
            latency = (_time.perf_counter() - t0) * 1000.0
            classes = list(cfg.classes)
            dets = decode(raw, ratio, pad, (oh, ow), classes,
                          conf_thr=settings.CONF_THRESHOLD, iou_thr=0.45)
            boxes = [BBox(**d) for d in dets]
            return DetectionResult(boxes=boxes, latency_ms=round(latency, 2))

        return await asyncio.to_thread(_run)

    async def _triton(self, image_bytes: bytes,
                      domain: str | None) -> DetectionResult:
        import time as _time

        import numpy as np
        import tritonclient.http as httpclient

        from .detection_postproc import decode, letterbox

        cfg = _resolve_domain(domain)

        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        import cv2
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("无法解码图像字节")
        oh, ow = img.shape[:2]

        chw, ratio, pad = letterbox(img, settings.DET_INPUT_SIZE)
        inp = chw[None]

        url = settings.TRITON_URL.replace("http://", "").replace("https://", "")
        model_name = cfg.det_model_resolved()
        t0 = _time.perf_counter()
        client = httpclient.InferenceServerClient(url=url)
        infer_in = httpclient.InferInput("images", inp.shape, "FP32")
        infer_in.set_data_from_numpy(inp)
        infer_out = httpclient.InferRequestedOutput("output0")
        resp = client.infer(model_name=model_name,
                            inputs=[infer_in], outputs=[infer_out])
        raw = resp.as_numpy("output0")
        latency = (_time.perf_counter() - t0) * 1000.0

        classes = list(cfg.classes)
        dets = decode(raw, ratio, pad, (oh, ow), classes,
                      conf_thr=settings.CONF_THRESHOLD, iou_thr=0.45)
        boxes = [BBox(**d) for d in dets]
        return DetectionResult(boxes=boxes, latency_ms=round(latency, 2))


# ----------------- 认知层（VLM） -----------------
class VLMClient:
    async def report(self, image_bytes: bytes, prompt: str,
                     domain: str | None = None) -> QCReport:
        if settings.MOCK:
            return self._mock(image_bytes, domain)
        if settings.LOCAL:
            return await self._local(image_bytes, prompt)
        return await self._vllm(image_bytes, prompt)

    async def _local(self, image_bytes: bytes, prompt: str) -> QCReport:
        import asyncio

        def _run() -> QCReport:
            text = _get_local_vlm().report(image_bytes, prompt)
            return parse_report_json(text)

        return await asyncio.to_thread(_run)

    def _mock(self, image_bytes: bytes, domain: str | None) -> QCReport:
        cfg = _resolve_domain(domain)
        h = int(hashlib.sha256(image_bytes).hexdigest(), 16)
        cls = cfg.classes[h % len(cfg.classes)]
        kb = cfg.defect_kb.get(cls)
        defect_type = kb[0] if kb else cls
        cause = kb[2] if kb else "待复核（mock）"
        suggestion = kb[3] if kb else "现场复检（mock）"
        sev = ["low", "medium", "high"][h % 3]
        return QCReport(
            defect_type=defect_type,
            location="图像中部区域",
            severity=sev,
            cause=cause,
            suggestion=suggestion,
        )

    async def _vllm(self, image_bytes: bytes, prompt: str) -> QCReport:
        import base64

        from openai import AsyncOpenAI

        b64 = base64.b64encode(image_bytes).decode()
        client = AsyncOpenAI(base_url=settings.VLM_URL, api_key="EMPTY")
        resp = await client.chat.completions.create(
            model=settings.VLM_LORA or settings.VLM_MODEL,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }],
            temperature=0.0,
            max_tokens=512,
        )
        text = resp.choices[0].message.content or ""
        return parse_report_json(text)

    async def followup(self, image_id: str, question: str) -> str:
        if settings.MOCK:
            return f"针对 {image_id} 的问题「{question}」：建议复检并按等级处理（mock）。"
        if settings.LOCAL:
            return await self._local_followup(image_id, question)
        from openai import AsyncOpenAI

        client = AsyncOpenAI(base_url=settings.VLM_URL, api_key="EMPTY")
        resp = await client.chat.completions.create(
            model=settings.VLM_LORA or settings.VLM_MODEL,
            messages=[{
                "role": "user",
                "content": f"针对质检图 {image_id} 的追问：{question}",
            }],
            temperature=0.2,
            max_tokens=512,
        )
        return resp.choices[0].message.content or ""

    async def _local_followup(self, image_id: str, question: str) -> str:
        import asyncio
        return await asyncio.to_thread(
            _get_local_vlm().followup, image_id, question)


def parse_report_json(text: str) -> QCReport:
    """容错解析 VLM 文本为 QCReport（功能测试用）。"""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no json object found")
    data = json.loads(text[start : end + 1])
    return QCReport(**data)
