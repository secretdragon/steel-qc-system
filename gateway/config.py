"""集中配置：环境变量驱动，便于容器化与本地切换。"""
from __future__ import annotations

import os

from domains import DEFAULT_DOMAIN as _REGISTRY_DEFAULT, get_domain

_INIT_DOMAIN = os.getenv("QC_DEFAULT_DOMAIN", _REGISTRY_DEFAULT)


def _bool(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).lower() in {"1", "true", "yes", "on"}


class Settings:
    # MOCK 模式：用桩替代 Triton/vLLM，使项目在无 GPU/无大模型时也能跑通测试
    MOCK: bool = _bool("QC_MOCK", "0")

    # LOCAL 模式（路线 A）：无 Docker/Triton/vLLM 的环境下，检测层走本地
    # TensorRT engine 直推、认知层走本地 transformers 直推。优先级低于 MOCK。
    LOCAL: bool = _bool("QC_LOCAL", "0")
    # 本地 TRT engine 路径（与 build_engine.py 输出一致）
    LOCAL_ENGINE: str = os.getenv(
        "QC_LOCAL_ENGINE", "model_repository/yolo_trt/1/model.plan")
    # 本地 Qwen3-VL 权重目录 + LoRA 适配器目录
    LOCAL_VLM_MODEL: str = os.getenv(
        "QC_LOCAL_VLM_MODEL",
        "/root/autodl-tmp/models/modelscope/Qwen/Qwen3-VL-8B-Instruct")
    LOCAL_VLM_ADAPTER: str = os.getenv(
        "QC_LOCAL_VLM_ADAPTER", "adapters/dpo-final")

    # API 鉴权：配置 QC_API_KEY 后，除 /healthz 外所有端点需带 X-API-Key 头。
    # 留空=不鉴权（仅限本地/内网验证；对外暴露前必须配置，见 main.py 启动告警）。
    API_KEY: str = os.getenv("QC_API_KEY", "")

    # 感知层（Triton）
    TRITON_URL: str = os.getenv("TRITON_URL", "http://detector:8000")
    DET_MODEL: str = os.getenv("DET_MODEL", "yolo_trt")
    DET_INPUT_SIZE: int = int(os.getenv("DET_INPUT_SIZE", "640"))

    # 认知层（vLLM, OpenAI 兼容）
    VLM_URL: str = os.getenv("VLM_URL", "http://vlm:8000/v1")
    VLM_MODEL: str = os.getenv("VLM_MODEL", "Qwen3-VL-8B-Instruct")
    VLM_LORA: str = os.getenv("VLM_LORA", "qc")  # vLLM --lora-modules 名称

    # 级联触发阈值
    CONF_THRESHOLD: float = float(os.getenv("CONF_THRESHOLD", "0.35"))
    # 仅这些类别上送 VLM（空=全部命中类别都送）
    VLM_TRIGGER_CLASSES: list[str] = [
        c for c in os.getenv("VLM_TRIGGER_CLASSES", "").split(",") if c
    ]

    # 攒批
    MAX_BATCH: int = int(os.getenv("MAX_BATCH", "8"))
    BATCH_WAIT_MS: int = int(os.getenv("BATCH_WAIT_MS", "10"))

    # ---- 限流 / 超时 / 熔断（保护昂贵的 VLM GPU 资源）----
    # VLM 最大并发推理数：超出则排队等待，等不到返回 429（而非压垮 GPU）
    VLM_MAX_CONCURRENCY: int = int(os.getenv("VLM_MAX_CONCURRENCY", "4"))
    # 等待 VLM 槽位的最长时间（秒），超时返回 429
    VLM_ACQUIRE_TIMEOUT_S: float = float(os.getenv("VLM_ACQUIRE_TIMEOUT_S", "2.0"))
    # 单次 VLM 推理超时（秒），超时返回 504
    VLM_TIMEOUT_S: float = float(os.getenv("VLM_TIMEOUT_S", "30.0"))
    # 单次检测推理超时（秒），超时返回 504
    DET_TIMEOUT_S: float = float(os.getenv("DET_TIMEOUT_S", "5.0"))
    # 批量端点内并发处理上限（限制单请求对后端的冲击）
    BATCH_MAX_CONCURRENCY: int = int(os.getenv("BATCH_MAX_CONCURRENCY", "8"))

    # Redis
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://redis:6379/0")

    # 默认业务域：steel（钢材）| road（道路缝隙）
    DEFAULT_DOMAIN: str = _INIT_DOMAIN

    # 兼容旧代码：默认域的类别列表
    CLASSES: list[str] = list(get_domain(_INIT_DOMAIN).classes)


settings = Settings()
