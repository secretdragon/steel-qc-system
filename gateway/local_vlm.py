"""本地 transformers 直推后端（路线 A：无 vLLM 时的认知层）。

为什么需要：本环境起不了 vLLM 容器，但本机有 transformers/peft/accelerate +
已下载的 Qwen3-VL-8B + 训练好的 LoRA(dpo-final)。故用 transformers 直接加载
base + LoRA 推理，复现 vLLM OpenAI 路径的判级/报告能力。

注意：这是单进程串行推理（无 continuous batching），吞吐远低于 vLLM，
仅用于本机端到端真机验证，非生产部署形态。
"""
from __future__ import annotations

import threading

_PROMPT_HINT = (
    "请只输出一个 JSON 对象，字段："
    '{"defect_type","location","severity"(low/medium/high),"cause","suggestion"}。'
)


class LocalQwenVL:
    """惰性加载的 Qwen3-VL + LoRA 单例。首次推理时才加载（约 17G 权重）。"""

    def __init__(self, model_dir: str, adapter_dir: str | None = None,
                 dtype: str = "bfloat16", max_new_tokens: int = 512):
        self.model_dir = model_dir
        self.adapter_dir = adapter_dir
        self.dtype_str = dtype
        self.max_new_tokens = max_new_tokens
        self._lock = threading.Lock()
        self._loaded = False
        self.model = None
        self.processor = None

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor

            dtype = getattr(torch, self.dtype_str, torch.bfloat16)
            model = AutoModelForImageTextToText.from_pretrained(
                self.model_dir, torch_dtype=dtype, device_map="cuda")
            if self.adapter_dir:
                from peft import PeftModel
                model = PeftModel.from_pretrained(model, self.adapter_dir)
            model.eval()
            self.model = model
            self.processor = AutoProcessor.from_pretrained(self.model_dir)
            self._loaded = True

    def _generate(self, messages: list[dict]) -> str:
        import torch

        self._ensure_loaded()
        with self._lock:
            inputs = self.processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt",
            ).to(self.model.device)
            with torch.no_grad():
                out = self.model.generate(
                    **inputs, max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                )
            trimmed = out[:, inputs["input_ids"].shape[1]:]
            text = self.processor.batch_decode(
                trimmed, skip_special_tokens=True)[0]
            return text

    def report(self, image_bytes: bytes, prompt: str) -> str:
        """图像 + prompt -> 文本（含 JSON）。由 clients 侧解析为 QCReport。"""
        from io import BytesIO
        from PIL import Image

        img = Image.open(BytesIO(image_bytes)).convert("RGB")
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": f"{prompt}\n{_PROMPT_HINT}"},
            ],
        }]
        return self._generate(messages)

    def followup(self, image_id: str, question: str) -> str:
        messages = [{
            "role": "user",
            "content": [{"type": "text",
                         "text": f"针对质检图 {image_id} 的追问：{question}"}],
        }]
        return self._generate(messages)
