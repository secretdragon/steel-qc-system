"""FastAPI 网关：/healthz /inspect /inspect/batch /followup /metrics。

级联编排：检测 → 触发判断 → 命中才调 VLM。
统计 VLM 调用率，量化级联降本收益。
"""
from __future__ import annotations

import asyncio
import logging
import secrets
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from domains import get_domain, list_domains

from .cascade import build_prompt, select_roi, should_trigger_vlm
from .clients import DetectorClient, VLMClient
from .config import settings
from .schemas import FollowupRequest, InspectResponse, QCReport

logger = logging.getLogger("gateway")

# VLM 并发闸门：限制同时打到 vLLM 的请求数，保护 GPU 不被压垮。
# 惰性初始化（首次使用时绑定到当前事件循环），兼容未走 lifespan 的 TestClient。
_vlm_gate: asyncio.Semaphore | None = None


def _get_vlm_gate() -> asyncio.Semaphore:
    global _vlm_gate
    if _vlm_gate is None:
        _vlm_gate = asyncio.Semaphore(settings.VLM_MAX_CONCURRENCY)
    return _vlm_gate


@asynccontextmanager
async def lifespan(app: FastAPI):
    _get_vlm_gate()  # 预热闸门
    if not settings.API_KEY:
        logger.warning(
            "QC_API_KEY 未配置：业务端点当前无鉴权。对外暴露前务必设置 QC_API_KEY。"
        )
    logger.info(
        "限流配置：VLM 并发=%d, 获取超时=%.1fs, VLM 超时=%.1fs, 检测超时=%.1fs",
        settings.VLM_MAX_CONCURRENCY, settings.VLM_ACQUIRE_TIMEOUT_S,
        settings.VLM_TIMEOUT_S, settings.DET_TIMEOUT_S,
    )
    yield


app = FastAPI(title="Steel QC Multimodal Cascade", version="1.0", lifespan=lifespan)

detector = DetectorClient()
vlm = VLMClient()

# 简易进程内指标（生产可换 Prometheus）
_metrics = {
    "requests": 0,
    "vlm_calls": 0,
    "vlm_rejected": 0,   # 因并发闸门满被拒（429）
    "det_timeout": 0,    # 检测超时（504）
    "vlm_timeout": 0,    # VLM 超时（504）
}


async def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """API Key 鉴权依赖：配置 QC_API_KEY 后，业务端点需带 X-API-Key 头。

    未配置 key（开发/内网）时直接放行；配置后用 compare_digest 防时序侧信道。
    """
    if not settings.API_KEY:
        return
    if x_api_key is None or not secrets.compare_digest(x_api_key, settings.API_KEY):
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")


@app.get("/healthz")
async def healthz():
    """健康检查：不鉴权，供探针/负载均衡使用。"""
    return {
        "status": "ok",
        "mock": settings.MOCK,
        "vlm_model": settings.VLM_MODEL,
        "default_domain": settings.DEFAULT_DOMAIN,
        "domains": list_domains(),
    }


@app.get("/metrics")
async def metrics():
    req = _metrics["requests"]
    calls = _metrics["vlm_calls"]
    rate = (calls / req) if req else 0.0
    return {
        "requests": req,
        "vlm_calls": calls,
        "vlm_call_rate": round(rate, 4),
        "vlm_saved_rate": round(1 - rate, 4),  # 级联降本：被过滤掉的比例
        "vlm_rejected": _metrics["vlm_rejected"],  # 限流拒绝数（429）
        "det_timeout": _metrics["det_timeout"],    # 检测超时数（504）
        "vlm_timeout": _metrics["vlm_timeout"],     # VLM 超时数（504）
        "vlm_concurrency_limit": settings.VLM_MAX_CONCURRENCY,
    }


async def _run_vlm_guarded(image_bytes: bytes, prompt: str,
                         domain: str | None = None) -> QCReport:
    """带并发闸门 + 超时的 VLM 调用。

    - 槽位满且等待超时 -> 429（保护 GPU，快速失败而非排长队）。
    - 推理本身超时 -> 504。
    """
    assert (gate := _get_vlm_gate()) is not None
    try:
        await asyncio.wait_for(gate.acquire(),
                               timeout=settings.VLM_ACQUIRE_TIMEOUT_S)
    except asyncio.TimeoutError:
        _metrics["vlm_rejected"] += 1
        raise HTTPException(
            status_code=429,
            detail="VLM 并发已满，请稍后重试",
            headers={"Retry-After": "1"},
        )
    try:
        return await asyncio.wait_for(vlm.report(image_bytes, prompt, domain=domain),
                                      timeout=settings.VLM_TIMEOUT_S)
    except asyncio.TimeoutError:
        _metrics["vlm_timeout"] += 1
        raise HTTPException(status_code=504, detail="VLM 推理超时")
    finally:
        gate.release()


async def _inspect_one(image_bytes: bytes, domain: str | None = None) -> InspectResponse:
    t0 = time.perf_counter()
    image_id = str(uuid.uuid4())
    dom = domain or settings.DEFAULT_DOMAIN
    try:
        get_domain(dom)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    try:
        det = await asyncio.wait_for(detector.detect(image_bytes, domain=dom),
                                     timeout=settings.DET_TIMEOUT_S)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except asyncio.TimeoutError:
        _metrics["det_timeout"] += 1
        raise HTTPException(status_code=504, detail="检测推理超时")
    _metrics["requests"] += 1

    triggered = should_trigger_vlm(det.boxes, domain=dom)
    report = None
    if triggered:
        roi = select_roi(det.boxes, domain=dom)
        prompt = build_prompt(det.boxes, roi, domain=dom)
        report = await _run_vlm_guarded(image_bytes, prompt, domain=dom)
        _metrics["vlm_calls"] += 1

    return InspectResponse(
        image_id=image_id,
        domain=dom,
        detection=det,
        vlm_triggered=triggered,
        report=report,
        total_latency_ms=round((time.perf_counter() - t0) * 1000, 2),
    )


@app.post("/inspect", response_model=InspectResponse,
          dependencies=[Depends(require_api_key)])
async def inspect(file: UploadFile = File(...), domain: str | None = None):
    """单图质检。domain=steel（默认）| road（道路缝隙）。"""
    data = await file.read()
    return await _inspect_one(data, domain=domain)


@app.post("/inspect/batch", dependencies=[Depends(require_api_key)])
async def inspect_batch(files: list[UploadFile] = File(...),
                        domain: str | None = None):
    """批量推理：有界并发处理，单图失败不拖垮整批。

    并发上限 BATCH_MAX_CONCURRENCY 限制单请求对后端的冲击；VLM 仍受全局
    并发闸门约束。返回顺序与输入一致，失败项以 {error,status} 占位。
    """
    payloads = [await f.read() for f in files]
    sem = asyncio.Semaphore(settings.BATCH_MAX_CONCURRENCY)

    async def _guarded(idx: int, data: bytes):
        async with sem:
            try:
                res = await _inspect_one(data, domain=domain)
                return idx, res.model_dump()
            except HTTPException as e:
                return idx, {"error": e.detail, "status": e.status_code}
            except Exception as e:  # noqa: BLE001  单图异常隔离，不影响整批
                logger.exception("batch item %d failed", idx)
                return idx, {"error": str(e), "status": 500}

    pairs = await asyncio.gather(
        *(_guarded(i, d) for i, d in enumerate(payloads))
    )
    # 还原输入顺序
    ordered = [r for _, r in sorted(pairs, key=lambda x: x[0])]
    return JSONResponse(ordered)


@app.post("/followup", dependencies=[Depends(require_api_key)])
async def followup(req: FollowupRequest):
    """对某张图的质检结果做自然语言追问（多轮）。

    MOCK 模式下返回确定性桩；真实模式接 vLLM 多轮对话。
    """
    answer = await vlm.followup(req.image_id, req.question)
    return {
        "image_id": req.image_id,
        "question": req.question,
        "answer": answer,
    }
